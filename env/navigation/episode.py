"""Policy-facing navigation episode backed by the simulator."""
import math
import time

from .stages import StageProgress


class NavigationEpisode:
    """Supply the documented deploy environment contract with benchmark hooks."""

    def __init__(self, env, obs_manager, recorder, wall_breakdown, *, state_fields=(), seed=0,
                 task_fields=(), task_dir=None):
        self.env = env
        self.seed = 0 if seed is None else int(seed)
        self.task_fields = tuple(task_fields)
        if set(self.task_fields) - {'pointgoal'}:
            raise ValueError('Unsupported task observation')
        if self.task_fields and env.task_data.get('task_type') != 'pointnav':
            raise ValueError('pointgoal input is only available for PointNav tasks')
        self.state_fields = tuple(state_fields)
        if set(self.state_fields) - {"odometry"}:
            raise ValueError("Unsupported state observation")
        initial = env.trajectory_executor.state() if "odometry" in self.state_fields else None
        self.odometry_origin = (*initial["xyz"][:2], initial["yaw"]) if initial else None
        self.obs_manager = obs_manager
        self.recorder = recorder
        self.wall_breakdown = wall_breakdown
        self.decisions = 0
        self.origin = None
        self.observation_time = None
        self.progress = None
        task = getattr(env, "task_data", None)
        self.pointnav_action_guard = None
        if isinstance(task, dict) and task.get('task_type') == 'pointnav':
            from utils.pointnav import SmallActionGuard
            self.pointnav_action_guard = SmallActionGuard(env.trajectory_executor)
        if isinstance(task, dict) and len(task.get("navigation_stages", [])) > 1:
            self.progress = StageProgress(task, task_dir=task_dir)
            self.stage_origin_time = self.env.sim.sim.current_time
            self._set_stage_context()

    def _set_stage_context(self):
        monitor = getattr(self.env, 'contact_monitor', None)
        if monitor is not None:
            monitor.set_stage_context(**self.progress.context)
        self.recorder.stage_context = self.progress.context

    def is_episode_end(self):
        return self.env.is_episode_end()

    def get_obs(self):
        self.origin = self.env.trajectory_executor.state()
        self.observation_time = self.env.sim.sim.current_time
        started = time.monotonic()
        try:
            obs = self.obs_manager.capture(self.origin)
        finally:
            self.wall_breakdown["observation_seconds"] += time.monotonic() - started
        self.check_observation_time()
        if self.progress is not None:
            obs["instruction"] = self.progress.instruction
        if 'pointgoal' in self.task_fields:
            from utils.pointnav import relative_goal
            obs['task'] = dict(type='pointnav', pointgoal=relative_goal(self.env.task_data, self.origin))
        if self.odometry_origin is not None:
            x0, y0, yaw0 = self.odometry_origin
            dx, dy = self.origin["xyz"][0] - x0, self.origin["xyz"][1] - y0
            c, s = math.cos(yaw0), math.sin(yaw0)
            obs.setdefault("state", {})["odometry"] = {
                "xy": [c * dx + s * dy, -s * dx + c * dy],
                "yaw": (self.origin["yaw"] - yaw0 + math.pi) % (2 * math.pi) - math.pi,
            }
        return obs

    def _local_collision(self):
        self.check_observation_time()
        if self.origin is None:
            raise RuntimeError("Collision queries require a current observation")
        if not hasattr(self, "_collision_provider"):
            from isaaclab.sim import find_matching_prim_paths
            from omni.physx import get_physx_scene_query_interface
            from env.scene_manager.local_collision import LocalCollisionGeometry
            entity = self.env.robot_manager.robot_key[0]
            self._collision_provider = LocalCollisionGeometry(
                find_matching_prim_paths(entity.cfg.prim_path), get_physx_scene_query_interface())
        return self._collision_provider

    def get_local_collision_grid(self, settings):
        if settings.map_radius_m != 3.0:
            raise ValueError("Local collision geometry is restricted to a 3 m radius")
        started = time.monotonic()
        try:
            return self._local_collision().sample(self.origin, self.env.robot_manager.floor_z, settings)
        finally:
            key = "local_geometry_seconds"
            self.wall_breakdown[key] = self.wall_breakdown.get(key, 0.) + time.monotonic()-started

    def raycast_local_collision(self, origin, direction, radius):
        if radius != 3.0:
            raise ValueError("Local collision raycasts are restricted to a 3 m radius")
        return self._local_collision().raycast(self.origin, self.env.robot_manager.floor_z,
                                               origin, direction, radius)

    def check_observation_time(self):
        if self.observation_time is not None and self.env.sim.sim.current_time != self.observation_time:
            raise RuntimeError("Observation/model wait advanced physics")

    def take_action(self, action, *, action_limits=None):
        self.check_observation_time()
        if self.is_episode_end():
            return
        if self.origin is None:
            raise RuntimeError("Navigation actions require an observation-time origin")
        if self.progress is not None or self.pointnav_action_guard is not None:
            from LivinPolicyLab.utils.navigation import navigation_result
            if not isinstance(action, dict) or set(action) != {"trajectory", "stop"}:
                raise ValueError("Navigation response requires exactly trajectory and stop")
            action = navigation_result(action["trajectory"], stop=action["stop"])
        if self.progress is not None and action["stop"]:
            monitor = getattr(self.env, "contact_monitor", None)
            more = self.progress.stop(self.env.trajectory_executor.state(),
                                      time=self.env.sim.sim.current_time - self.stage_origin_time,
                                      contact_statistics=monitor.summary() if monitor is not None else None,
                                      fall_statistics=self.env.navigation_fall_monitor.summary()
                                      if getattr(self.env, 'navigation_fall_monitor', None) is not None else None)
            if more:
                self._set_stage_context()
                self.decisions += 1
                self.origin = self.observation_time = None
                return {"event": "stage_complete", "stage_index": self.progress.index}
        started = time.monotonic()
        try:
            rejection = self.pointnav_action_guard.inspect(action) if self.pointnav_action_guard else None
            if rejection is not None:
                if self.pointnav_action_guard.consecutive >= self.pointnav_action_guard.limit:
                    result = self.env.trajectory_executor.end_episode('pointnav_small_action_limit')
                else:
                    result = rejection
            else:
                kwargs = dict(observation_origin=(*self.origin["xyz"][:2], self.origin["yaw"]))
                if action_limits is not None:
                    kwargs['action_limits'] = action_limits
                result = self.env.take_action(action, **kwargs)
        finally:
            self.wall_breakdown["action_execution_seconds"] += time.monotonic() - started
        self.decisions += 1
        self.origin = self.observation_time = None
        return result
