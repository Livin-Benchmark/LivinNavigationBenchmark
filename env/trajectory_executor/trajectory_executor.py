"""Environment-owned trajectory execution, independent of navigation inference."""

import math
from numbers import Real
import time

import numpy as np

from utils.pipeline_utils import DEFAULT_EXECUTOR, load_component_config
from env.trajectory_executor.collision_stuck import CollisionStuck
from env.trajectory_executor.commands import PointGoal, RootPoseWindow
from env.trajectory_executor.path_followers import follower_type, resolve_follower_config
from env.trajectory_executor.references.toppra import planar_yaw_rate
from env.trajectory_executor.references.geometry import world_poses
from env.trajectory_executor.timing import PHYSICS_DT, physics_steps_per_control, resolve_segment_timeout


def validate_control_budget(control_budget):
    if type(control_budget) is not int or control_budget < 0:
        raise ValueError("Control budget must be a nonnegative integer (zero disables the step limit)")


def validate_wall_budget(wall_budget):
    if isinstance(wall_budget, bool) or not isinstance(wall_budget, Real) or not math.isfinite(wall_budget) or wall_budget <= 0:
        raise ValueError("Wall budget must be finite and positive")


def validate_budgets(control_budget, wall_budget):
    validate_control_budget(control_budget)
    validate_wall_budget(wall_budget)


def resolve_executor_limits(config):
    """Fill omitted limits for direct Python callers from the published executor YAML."""
    if "pointnav_small_action_limit" in config:
        return config
    defaults = load_component_config("trajectory_executor", DEFAULT_EXECUTOR)
    return {**config, "pointnav_small_action_limit": defaults["pointnav_small_action_limit"]}


class TrajectoryExecutor:
    def __init__(self, robot_manager, policy, step, *, control_dt, config=None, follower_config=None,
                 initialization_steps=0, body_names=()):
        self.robot_manager = robot_manager
        self.policy = policy
        self.step_simulation = step
        self.config = resolve_executor_limits(dict(config or {}))
        self._raw_follower_config = {} if follower_config is None else follower_config
        self.follower_config = resolve_follower_config(self._raw_follower_config, policy)
        if type(initialization_steps) is not int or initialization_steps < 0:
            raise ValueError("Policy initialization_steps must be a nonnegative integer")
        self.initialization_steps = initialization_steps
        self.body_names = tuple(body_names)
        self.control_dt = float(control_dt)
        self.physics_dt = PHYSICS_DT
        self.substeps = physics_steps_per_control(self.control_dt)
        self.position_tolerance = self._positive("position_tolerance", 0.1)
        self.yaw_tolerance = self._positive("yaw_tolerance", math.radians(10))
        self.linear_tolerance = self._positive("linear_velocity_tolerance", 0.1)
        self.angular_tolerance = self._positive("angular_velocity_tolerance", 0.1)
        self.step_count = self.control_steps = self.physical_steps = 0
        self.started = None
        self.result = None
        self.reference = None
        self.stop_requested = False
        self.collision_stuck = None
        self._last_state = None
        self.record = lambda event: None
        self.terminal_events = lambda state: []
        self.clock = time.monotonic
        self.closed = False
        self.follower = follower_type(self.follower_config)(self.follower_config, self.control_dt)
        if (getattr(self.follower, "native_goal_completion", False)
                and not callable(getattr(policy, "goal_motion_complete", None))):
            raise ValueError("Native goal completion requires policy.goal_motion_complete")

    def _positive(self, name, default):
        value = float(self.follower_config.get(name, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        return value

    def state(self):
        state = self.robot_manager.read_locomotion_state()
        if self.body_names:
            state["bodies"] = self.robot_manager.read_body_poses(self.body_names)
        state.update(
            control_steps=self.step_count,
            physics_steps=self.step_count * self.substeps,
            time=self.step_count * self.control_dt,
        )
        diagnostics = getattr(self.policy, "diagnostics", {})
        state.update(diagnostics)
        self._last_state = state
        return state

    def reset(self):
        if self.closed:
            raise RuntimeError("Cannot reset a closed trajectory executor")
        self.started = None
        self.result = None
        self.stop_requested = False
        self.collision_stuck = None
        self.reference = None
        if hasattr(self.robot_manager, "floor_z") and hasattr(self.policy, "floor_z"):
            floor_z = float(self.robot_manager.floor_z)
            if math.isfinite(floor_z):
                self.policy.floor_z = floor_z
        config = resolve_follower_config(self._raw_follower_config, self.policy)
        if config != self.follower_config:
            self.follower = follower_type(config)(config, self.control_dt)
            self.follower_config = config
        self.step_count = self.control_steps = self.physical_steps = 0
        initial = self.policy.reset(self.state())
        if initial is not None:
            self.robot_manager.reset_locomotion_state(initial)
        self.follower.reset(self.state())
        for _ in range(self.initialization_steps):
            self._step(self.follower.idle(self.state()))

    def start_episode(
        self, *, wall_budget, terminal_events=None, record=None, control_budget=None, clock=time.monotonic,
        obstacle_contacts=None, segment_timeout_speeds=None
    ):
        control_budget = self.config.get("control_budget", 0) if control_budget is None else control_budget
        validate_budgets(control_budget, wall_budget)
        if self.started is not None:
            raise RuntimeError("Reset before starting another episode")
        self.segment_timeout_speeds = resolve_segment_timeout(segment_timeout_speeds)
        self.terminal_events = terminal_events or (lambda state: [])
        self.record = record or (lambda event: None)
        self.control_budget, self.wall_budget = control_budget, wall_budget
        self.collision_stuck = CollisionStuck(self.control_dt, obstacle_contacts) if obstacle_contacts else None
        self.clock = clock
        self.started = clock()
        self.record(dict(event="episode_start", state=self.state(), control_steps=0, physics_steps=0))

    def _check(self, state, *, stop_complete=False, segment_complete=False, collision=None, error=None, extra=None, terminal_reason=None):
        events = [] if error is not None else list(self.terminal_events(state))
        if error is not None:
            events.append("runtime_error")
        if (self.control_budget and self.control_steps >= self.control_budget) or self.clock() - self.started >= self.wall_budget:
            events.append("budget_exhausted")
        if terminal_reason is not None:
            events.append(terminal_reason)
        if stop_complete:
            events.append("stop_complete")
        if segment_complete:
            events.append("segment_complete")
        if collision:
            events.append(collision["event"])
        priority = ("runtime_error", "fall", "budget_exhausted", "fall_recovery_timeout", "pointnav_arrival",
                    "pointnav_small_action_limit", "stop_complete",
                    "collision_stuck", "collision_reobserve", "segment_complete")
        unknown = set(events) - set(priority)
        if unknown:
            raise ValueError(f"Unknown navigation terminal events: {unknown}")
        for reason in priority:
            if reason in events:
                event = dict(
                    event=reason,
                    events=events,
                    state=state,
                    control_steps=self.control_steps,
                    physics_steps=self.physical_steps,
                )
                if extra is not None:
                    event.update(extra)
                if error is not None:
                    event["error"] = f"{type(error).__name__}: {error}"
                if collision and reason == collision["event"]:
                    event.update(collision, time=self.control_steps * self.control_dt,
                                 terminal=reason == "collision_stuck")
                    self.collision_stuck.record_trigger(event)
                    self.reference = None
                self.record(event)
                if reason not in ("segment_complete", "collision_reobserve"):
                    self.result = event
                return event
        return None

    def end_episode(self, reason):
        """Record an external terminal request, preserving safety and budget priority."""
        if self.closed or self.started is None:
            raise RuntimeError("Cannot end an inactive trajectory executor")
        if reason == "segment_complete":
            raise ValueError("A segment completion is not an episode termination")
        if self.result is None:
            return self._check(self.state(), terminal_reason=reason)
        return self.result

    def is_episode_end(self):
        if self.started is None:
            return False
        if self.result is None:
            self._check(self.state())
        return self.result is not None

    def _step(self, command, state=None):
        if state is None:
            state = self.state()
        targets = self.policy.command(command, state)
        self.robot_manager.apply_locomotion_command(targets)
        # BaseEnv.sim_step already advances all decimation substeps.
        self.step_simulation()
        self.step_count += 1
        if self.started is not None:
            self.control_steps += 1
            self.physical_steps += self.substeps
        state = self.state()
        if self.started is not None:
            self.record(
                dict(
                    event="state",
                    state=state,
                    command=command.record() if isinstance(command, (PointGoal, RootPoseWindow)) else list(map(float, command)),
                    follower_diagnostics=dict(getattr(self.follower, 'diagnostics', {})),
                    control_steps=self.control_steps,
                    physics_steps=self.physical_steps,
                )
            )
        return state

    def _stationary(self, state):
        yaw_rate = planar_yaw_rate(state)
        return (
            math.hypot(*state["velocity"][:2]) < self.linear_tolerance
            and yaw_rate is not None and abs(yaw_rate) < self.angular_tolerance
        )

    def take_action(self, action, *, observation_origin=None, action_limits=None):
        if self.closed:
            raise RuntimeError("Cannot execute with a closed trajectory executor")
        if self.started is None:
            raise RuntimeError("Call start_episode(wall_budget=...) before taking an action")
        try:
            if self.is_episode_end():
                return self.result
            if (
                not isinstance(action, dict)
                or set(action) != {"trajectory", "stop"}
                or type(action["stop"]) is not bool
            ):
                raise ValueError("Expected trajectory and boolean stop")
            if action["stop"]:
                if not isinstance(action["trajectory"], (list, tuple)) or len(action["trajectory"]) != 0:
                    raise ValueError("STOP must not carry a trajectory")
                self.stop_requested = True
                self.reference = None
                state = self.state()
                self.record(dict(event="stop_requested", state=state))
                # STOP fixes the terminal snapshot without another policy/physics update.
                return self._check(state, stop_complete=True)
            else:
                return self._execute_trajectory(action["trajectory"], observation_origin, action_limits)
        except Exception as exc:
            self._check(self._last_state, error=exc)
            raise
        return self.result

    def _segment_step_limit(self, trajectory):
        if self.segment_timeout_speeds is None:
            return None
        linear_speed, angular_speed = self.segment_timeout_speeds
        # The first leg starts at the observation pose. world_poses unwraps yaw.
        delta = np.diff(world_poses(trajectory, (0., 0., 0.)), axis=0)
        leg_seconds = np.linalg.norm(delta[:, :2], axis=1) / linear_speed
        if self.follower.uses_yaw:
            # Translation and rotation can happen together on each leg.
            leg_seconds = np.maximum(leg_seconds, np.abs(delta[:, 2]) / angular_speed)
        return max(1, math.ceil(2 * leg_seconds.sum() / self.control_dt))

    def _execute_trajectory(self, trajectory, observation_origin, action_limits=None):
        if observation_origin is None:
            raise ValueError("Non-STOP actions require the observation-time base pose")
        state = self.state()
        path_event = self.follower.set_path(trajectory, observation_origin, state)
        self.reference = self.follower.reference
        step_limit = self._segment_step_limit(trajectory)
        if step_limit is not None:
            path_event["segment_step_limit"] = step_limit
        self.record(path_event)
        start_step = self.control_steps
        from .action_limits import ActionLimits, ActionProgress
        if action_limits is not None and not isinstance(action_limits, ActionLimits):
            raise ValueError('action_limits must be ActionLimits')
        progress = ActionProgress(action_limits, state, start_step) if action_limits is not None else None
        yaw_tolerance = (action_limits.yaw_tolerance_rad if action_limits is not None
                         and action_limits.yaw_tolerance_rad is not None else self.yaw_tolerance)
        def feedback(current):
            dx, dy = np.asarray(current['xyz'][:2]) - np.asarray(observation_origin[:2])
            c, s = math.cos(observation_origin[2]), math.sin(observation_origin[2])
            return dict(action_control_steps=self.control_steps-start_step,
                        displacement_m=math.dist(current['xyz'][:2], progress.origin[0]),
                        action_end_base_yaw=math.atan2(math.sin(current['yaw']-observation_origin[2]),
                                                      math.cos(current['yaw']-observation_origin[2])),
                        action_end_base_xy=[float(c*dx+s*dy), float(-s*dx+c*dy)])
        collision = None
        target = self.follower.target
        observe = getattr(self.follower, "observe", None)
        while self.result is None:
            if observe is not None:
                observe(state)
            elapsed_steps = self.control_steps - start_step
            elapsed = elapsed_steps * self.control_dt
            yaw_error = math.atan2(math.sin(target[2] - state["yaw"]), math.cos(target[2] - state["yaw"]))
            complete = (
                self.follower.ready(elapsed)
                and math.hypot(*(target[:2] - np.asarray(state["xyz"][:2]))) <= self.position_tolerance
                and (not self.follower.uses_yaw or abs(yaw_error) <= yaw_tolerance)
                and (not self.follower.requires_stationary or self._stationary(state))
            )
            if getattr(self.follower, "native_goal_completion", False):
                goal = self.follower.terminal_goal
                complete = goal is not None and self.policy.goal_motion_complete(goal)
            event = self._check(state, segment_complete=complete, collision=collision,
                                extra=feedback(state) if progress is not None else None)
            if event:
                return event
            reason = progress.check(state, self.control_steps) if progress is not None else None
            if reason:
                event = dict(event=reason, state=state, control_steps=self.control_steps,
                             physics_steps=self.physical_steps,
                             terminal=False, **feedback(state))
                self.record(event)
                self.reference = None
                return event
            if step_limit is not None and elapsed_steps >= step_limit:
                event = dict(event="segment_timeout", segment_step_limit=step_limit, elapsed_steps=elapsed_steps,
                             control_steps=self.control_steps, physics_steps=self.physical_steps, state=state)
                self.reference = None
                self.record(event)
                return event
            command = self.follower.advance(state, elapsed)
            after = self._step(command, state=state)
            if self.collision_stuck is not None:
                collision = self.collision_stuck.observe(state["xyz"][:2], after["xyz"][:2], command)
            state = after
        return self.result

    def close(self):
        if not self.closed:
            self.closed = True
            self.policy.close()
