"""Resolve independently selected robot, follower and policy before scene creation."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math

from omegaconf import OmegaConf

from env.robot_manager.actuation import validate_actuation
from env.trajectory_executor.path_followers import follower_type, resolve_follower_config
from env.trajectory_executor.policies import create_policy, describe_policy
from env.trajectory_executor.policies.contract import PolicyDescription
from env.trajectory_executor.scene_inputs import SceneInput, resolve_scene_inputs
from env.trajectory_executor.timing import PHYSICS_DT, physics_steps_per_control
from env.trajectory_executor.trajectory_executor import resolve_executor_limits


@dataclass
class ExecutionSetup:
    config: object
    description: PolicyDescription
    initialization_steps: int
    scene_inputs: dict[str, SceneInput]

    def create_policy(self, robot_info, *, scene_inputs=None):
        info = dict(robot_info, control_dt=self.description.control_dt)
        for label, required in (("joint_names", self.description.joint_names),
                                ("body_names", self.description.body_names)):
            missing = set(required) - set(info.get(label, ()))
            if missing:
                raise ValueError(f"Robot is missing policy {label}: {sorted(missing)}")
        missing_inputs = set(self.description.scene_inputs) - set(scene_inputs or {})
        if missing_inputs:
            raise ValueError(f"Missing policy scene inputs: {sorted(missing_inputs)}")
        policy = create_policy(self.config.locomotion_policy, info, scene_inputs=scene_inputs)
        try:
            if not math.isclose(policy.control_dt, self.description.control_dt):
                raise ValueError("Policy runtime period differs from its deployment description")
            if getattr(policy, "command_space", "velocity") != self.description.command_space:
                raise ValueError("Policy runtime command space differs from its deployment description")
        except Exception:
            policy.close()
            raise
        return policy


def resolve_execution(config):
    # The caller's configuration is also used for recording and other episodes.
    # Keep selected configs intact; derived values belong to this assembly only.
    result = deepcopy(config)
    for name in ("robot", "follower", "locomotion_policy", "trajectory_executor"):
        if result.get(name) is None:
            raise ValueError(f"Trajectory execution requires an independent {name} configuration")
    if result.sim.scene.num_envs != 1 or len(result.robot.robots) != 1:
        raise ValueError("Trajectory execution requires one configured robot and environment")
    robot = result.robot.robots[0]
    if "locomotion_policy" in robot or "trajectory_executor" in result.robot:
        raise ValueError("Select locomotion_policy and follower independently of robot configuration")
    if "name" not in result.follower:
        raise ValueError("Follower configuration must explicitly select its name")
    misplaced = set(result.follower) & {"initialization_steps", "root_height", "control_budget", "wall_budget"}
    if misplaced:
        raise ValueError(f"Follower does not own these configuration fields: {sorted(misplaced)}")
    description = describe_policy(result.locomotion_policy)
    if robot.robot_name not in description.robots:
        raise ValueError(f"Policy {result.locomotion_policy.name!r} does not support robot {robot.robot_name!r}")
    if len(set(description.joint_names)) != len(description.joint_names) or not description.joint_names:
        raise ValueError("Policy must declare unique required joint names")
    scene_inputs = resolve_scene_inputs(description.scene_inputs)
    result.sim.dt = PHYSICS_DT
    result.sim.decimation = physics_steps_per_control(description.control_dt)
    steps = result.locomotion_policy.get("initialization_steps", 0)
    if type(steps) is not int or steps < 0:
        raise ValueError("Policy initialization_steps must be a nonnegative integer")
    parameters = description.robot_parameters
    parameters = validate_actuation(parameters, description.joint_names)
    local = validate_actuation(result.locomotion_policy.get("actuation"), description.joint_names)
    for field, values in local.items():
        parameters.setdefault(field, {}).update(values)
    robot.actuation = parameters
    # Explicit local start-pose choices also take precedence over policy.reset().
    # Preserve policy-specific reference initialization when no local pose is set.
    robot.initial_joint_pos_overrides = local.get("joint_pos", {})
    height = result.locomotion_policy.get("root_height")
    if height is not None:
        if type(height) not in (float, int) or not math.isfinite(height) or height <= 0:
            raise ValueError("Policy root_height must be finite and positive")
        robot.default_root_pos[2] = height
    result.follower = OmegaConf.create(resolve_follower_config(result.follower, description))
    # Validate timing, gains and command ranges without weights or simulation.
    follower_type(result.follower)(result.follower, description.control_dt)
    result.trajectory_executor = resolve_executor_limits(result.trajectory_executor)
    common = result.trajectory_executor
    unknown = set(common) - {"seconds_per_meter", "wall_time_multiplier", "fall_detection", "pointnav_small_action_limit"}
    if unknown:
        raise ValueError(f"Unknown trajectory_executor configuration fields: {sorted(unknown)}")
    if "fall_detection" in common:
        thresholds = common.fall_detection
        if (not isinstance(thresholds, Mapping) or set(thresholds) - {"height_enter_m", "up_enter"}
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in thresholds.values()) or thresholds.get("up_enter", 1) > 1):
            raise ValueError("Invalid trajectory_executor fall_detection thresholds")
    limit = common["pointnav_small_action_limit"]
    if type(limit) is not int or limit < 1:
        raise ValueError("pointnav_small_action_limit must be a positive integer")
    return ExecutionSetup(result, description, steps, scene_inputs)
