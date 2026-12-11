"""CAT generalist inference adapted from the released play_cat.py observation/action loop.

Preserves incremental leg targets, gait state and one-step goal-update latency.
Robot body poses and collision fields come from the benchmark environment.

Adapted from GalaxyGeneralRobotics/Click-and-Traverse (Apache-2.0),
866ba392f1c1e84b92ad75fa66550f26e8af8e48, cat_ppo/envs/g1/play_cat.py.
Local changes: benchmark state/actuator interfaces and live collision fields.
"""

import math

import numpy as np

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from env.trajectory_executor.commands import PointGoal
from env.trajectory_executor.policies.cat.config import body_sites, load_deployment, native_module
from env.trajectory_executor.policies.cat.field import SceneField, rotation
from utils.path import resolve_local_file


class CatPolicy:
    command_space = "point_goal"

    def __init__(self, config, robot_info, scene_sampler):
        import onnxruntime as ort

        self.config = config
        self.deployment = load_deployment(config)
        self.control_dt = float(self.deployment["ctrl_dt"])
        if not math.isclose(robot_info["control_dt"], self.control_dt):
            raise ValueError("CAT robot control period must match the native deployment")
        self.joint_names = list(JOINT_NAMES)
        if set(self.joint_names) - set(robot_info["joint_names"]):
            raise ValueError("CAT requires all 29 G1 body joints")
        self.constants = native_module(config, "constants")
        if self.constants.ACTION_JOINT_NAMES != self.joint_names[:12]:
            raise ValueError("Unsupported CAT action order")
        self.obs_ids = [self.joint_names.index(name) for name in self.constants.OBS_JOINT_NAMES]
        self.default = np.asarray(self.constants.DEFAULT_QPOS, dtype=float)
        self.sites = body_sites(config)
        self.body_names = tuple(dict.fromkeys(name for name, _ in self.sites))
        self.scene_sampler = scene_sampler
        self.floor_z = float(robot_info.get("floor_z", 0.0))
        self.field_dt = float(config.get("field_update_dt", 0.2))
        ratio = self.field_dt / self.control_dt
        if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio, round(ratio)):
            raise ValueError("CAT field update period must contain whole policy steps")
        self.field_steps = round(ratio)
        self.model_path = resolve_local_file(config.get("model", "checkpoints/cat/policy.onnx"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
        if len(self.model.get_inputs()) != 1 or self.model.get_inputs()[0].shape[-1] != 162:
            raise ValueError("CAT model must have one 162-value observation input")
        self.input_name = self.model.get_inputs()[0].name
        self.reset(None)

    def reset(self, state):
        self.field = SceneField(self.config, self.scene_sampler, self.floor_z)
        self.goal = None
        self.next_field_step = 0
        self.steps = 0
        self.phase = np.array([0.0, np.pi])
        self.move_flag = self.had_velocity = False
        self.stop_step = 100
        self._motion_goal = None
        self._motion_ready = False
        self._motion_moving = False
        self.last_action = np.zeros(12)
        self.targets = self.default.copy()
        return dict(joint_names=self.joint_names, positions=self.targets.tolist(), velocities=[0.0] * 29)

    def _phase(self, command):
        has_velocity = np.linalg.norm(command) > 0.2
        if self.had_velocity and not has_velocity:
            self.stop_step = self.steps - 1 + 50
        self.move_flag = not (not has_velocity and self.steps - 1 > self.stop_step)
        phase = (self.phase + 2 * np.pi * self.control_dt * 1.5 + np.pi) % (2 * np.pi) - np.pi
        if not self.move_flag:
            phase[:] = 0.0
        if has_velocity and not self.had_velocity:
            phase = np.array([0.0, np.pi])
        self.phase = phase
        self.had_velocity = has_velocity
        return self.move_flag

    def observation(self, state):
        positions = []
        for name, offset in self.sites:
            body = state["bodies"][name]
            positions.append(np.asarray(body["xyz"]) + rotation(body["quaternion_wxyz"]) @ offset)
        fields, command = self.field.observation(
            np.asarray(positions), state["quaternion_wxyz"], self._phase if self.steps else None
        )
        indices = [state["joint_names"].index(name) for name in self.joint_names]
        q = np.asarray(state["joint_positions"])[indices]
        dq = np.asarray(state["joint_velocities"])[indices]
        gravity = rotation(state["quaternion_wxyz"]).T @ np.array([0.0, 0.0, -1.0])
        observation = np.concatenate((
            state["angular_velocity_body"], gravity, (q - self.default)[self.obs_ids], dq[self.obs_ids],
            self.last_action, self.targets[:12], [float(self.move_flag)], command, [0.07],
            np.cos(self.phase), np.sin(self.phase), fields,
        )).astype(np.float32)
        if observation.shape != (162,) or not np.isfinite(observation).all():
            raise ValueError("Invalid CAT observation")
        return observation

    def command(self, goal, state):
        if not isinstance(goal, PointGoal):
            raise TypeError("CAT requires a world-frame PointGoal command")
        if self.goal is None:
            self.field.update(goal, state)
            self.goal = goal
            self.next_field_step = self.steps + self.field_steps
        observation = self.observation(state)
        action = np.asarray(self.model.run(None, {self.input_name: observation[None]})[0][0])
        if action.shape != (12,) or not np.isfinite(action).all():
            raise RuntimeError("Invalid CAT policy action")
        self.targets[:12] = np.clip(self.targets[:12] + action * self.deployment["action_scale"],
                                   self.constants.SOFT_LOWERS[:12], self.constants.SOFT_UPPERS[:12])
        self.last_action = action.copy()
        # The action/phase above consumed the PREVIOUS field. Capture that
        # identity before accepting a new goal below; an old standing flag must
        # never complete a goal whose field has not reached inference yet.
        self._motion_goal = self.goal
        self._motion_ready = self.steps > 0
        self._motion_moving = bool(self.move_flag)
        # As in the released player, the observation for this action was prepared
        # with the previous field. New goals affect the next policy observation.
        changed = goal.active != self.goal.active or (goal.active and goal.xy != self.goal.xy)
        if changed or self.steps >= self.next_field_step:
            self.field.update(goal, state)
            self.goal = goal
            self.next_field_step = self.steps + self.field_steps
        self.steps += 1
        return dict(joint_names=self.joint_names, positions=self.targets.tolist())

    def goal_motion_complete(self, goal):
        """Native standing after inference consumed this active point goal.

        This is execution state, not geometric arrival or task success. Preserve
        the native command deadband and gait delay, including an already-idle
        robot; no requirement to first observe a moving phase is added.
        """
        return (goal.active and self._motion_ready and self.goal == goal
                and self._motion_goal == goal and not self._motion_moving)

    @property
    def diagnostics(self):
        return dict(policy="cat", policy_steps=self.steps, field_updates=self.field.updates,
                    goal_xy=list(self.goal.xy) if self.goal else None, **self.scene_sampler.diagnostics)

    def close(self):
        self.model = None
        self.field = None
