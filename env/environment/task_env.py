from pathlib import Path
from typing import Any, List

from env.camera_manager.camera_manager import CameraManager
from env.environment.base_env import BaseEnv
from env.robot_manager.control_manager import ControlSeq
from env.robot_manager.robot_manager import RobotManager
from env.scene_manager.scene_manager import SceneManager


class TaskEnv(BaseEnv):
    def setup_sim_cfg(self, config):
        super().setup_sim_cfg(config)
        if self.execution_setup and any(provider.scene_queries for provider in self.execution_setup.scene_inputs.values()):
            self.sim_cfg.sim.enable_scene_query_support = True

    def __init__(self, config, app, *, task_data, scene_path, lighting_path, **kwargs):
        self.task_data = task_data
        self.task_scene_path = Path(scene_path)
        self.lighting_path = lighting_path
        self._task_state_initialized = False
        self.trajectory_executor = None
        self.execution_setup = None
        if config.get("trajectory_executor") is not None:
            from env.trajectory_executor.config import resolve_execution

            self.execution_setup = resolve_execution(config)
            config = self.execution_setup.config
        self.trajectory_executor_config = config.get("trajectory_executor")
        self.sim_config = config.sim
        self.num_envs = self.sim_config.scene.num_envs
        self.env_spacing = self.sim_config.scene.env_spacing
        self.device = self.sim_config.get("device", "cpu")
        self.dt = self.sim_config.dt

        # RobotManager must be created before BaseEnv.__init__ because it
        # provides the InteractiveSceneCfg used to launch the simulation.
        self.robot_config = config.robot
        self.robot_manager = RobotManager(
            num_envs=self.num_envs,
            env_spacing=self.env_spacing,
            config=self.robot_config,
            dt=self.dt,
            device=self.device,
        )
        self._set_task_start()
        scene_cfg = self.robot_manager.build_scene_cfg(
            num_envs=self.num_envs, env_spacing=self.env_spacing
        )
        super().__init__(self.sim_config, app=app, scene_cfg=scene_cfg, **kwargs)
        self.scene_manager = SceneManager(self.num_envs, self.device)

        self.robot_manager._load_camera_cfg(config.camera)
        self.capture_config = config.camera
        self.camera_config = config.camera
        self.camera_manager = CameraManager(
            self.num_envs,
            self.camera_config,
            self.device,
            seeds_per_env=self.env_seeds,
        )
        from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager

        self.capture_manager = TiledCaptureManager(
            self.num_envs,
            self.capture_config,
            self.camera_manager,
            self.device,
        )

    def _set_task_start(self):
        self.robot_manager.set_task_start(self.task_data)

    def _setup_scene(self, sim):
        self.robot_manager.initialize(sim)
        super()._setup_scene(sim)

    def _post_setup_scene(self, sim):
        self.scene_manager.load_base_scene(self.task_scene_path, lighting_path=self.lighting_path)
        self.scene_manager.apply_task_overrides({0: self.task_data.get("object_overrides", [])})
        super()._post_setup_scene(sim)
        self.camera_manager.initialize(sim)
        self.capture_manager.initialize(sim)
        self.camera_manager.post_init()

    def _initialize_task_scene(self):
        if not self._task_state_initialized:
            self.initialize_task([0])
            # Capture pre-warmup scene poses with zero velocities so Task 0 warmup
            # cannot contaminate subsequent episodes after reset.
            self.scene_manager.capture_initial_state(zero_velocities=True)
            self._task_state_initialized = True
        else:
            self.scene_manager.restore_initial_state([0])

    def initialize_task(self, env_ids):
        """Task subclasses may set additional initial state after JSON overrides."""

    def update_seed(self, seed: Any | None = None):
        super().update_seed(seed)
        if hasattr(self, "robot_manager") and self.robot_manager is not None:
            self.robot_manager.update_env_seeds(self.env_seeds)
        if hasattr(self, "camera_manager") and self.camera_manager is not None:
            self.camera_manager.update_env_seeds(self.env_seeds)

    def reset(self, seed: Any | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed, options=options)
        self._initialize_task_scene()
        self.robot_manager.reset()
        if self.trajectory_executor_config is not None:
            self._reset_trajectory_executor()
        else:
            for _ in range(self.sim_config.get("initialization_steps", 300)):
                self.sim_step(render=False)
        self.camera_manager.reset()
        self.capture_manager.reset()

    def step(self, meta_control_list: List[ControlSeq]):
        self.robot_manager.control_robot(meta_control_list=meta_control_list)

    def _reset_trajectory_executor(self):
        if self.trajectory_executor is None:
            from env.trajectory_executor.trajectory_executor import TrajectoryExecutor

            setup = self.execution_setup
            control_dt = setup.description.control_dt
            if abs(self.dt * self.sim_config.decimation - control_dt) > 1e-9:
                raise ValueError("Simulation dt * decimation must match the policy control_dt")
            inputs = {name: provider.create(self.robot_manager) for name, provider in setup.scene_inputs.items()}
            policy = setup.create_policy(self.robot_manager.locomotion_info(), scene_inputs=inputs)
            try:
                self.trajectory_executor = TrajectoryExecutor(
                    self.robot_manager, policy, lambda: self.sim_step(render=False),
                    control_dt=control_dt, config=self.trajectory_executor_config,
                    follower_config=setup.config.follower, initialization_steps=setup.initialization_steps,
                    body_names=setup.description.body_names,
                )
            except Exception:
                policy.close()
                raise
        self.trajectory_executor.reset()

    def start_navigation_episode(self, **kwargs):
        if self.trajectory_executor is None:
            raise RuntimeError("Reset a configured trajectory_executor before starting navigation")
        self.trajectory_executor.start_episode(**kwargs)

    def take_action(self, result, *, observation_origin=None, action_limits=None):
        if self.trajectory_executor is None:
            raise RuntimeError("Navigation actions require a configured trajectory_executor")
        if observation_origin is None and isinstance(result, dict) and result.get("stop") is False:
            # Synchronous observation and inference leave physics paused, so the
            # current base pose is still the observation-time trajectory origin.
            state = self.robot_manager.read_locomotion_state()
            observation_origin = (*state["xyz"][:2], state["yaw"])
        return self.trajectory_executor.take_action(result, observation_origin=observation_origin,
                                                   action_limits=action_limits)

    def is_episode_end(self):
        return self.trajectory_executor is not None and self.trajectory_executor.is_episode_end()

    def _close_scene_hooks(self):
        """Subclasses may release scene-bound resources (e.g. contact monitor) before stage teardown."""

    def close(self):
        error = None
        callbacks = [self._close_scene_hooks, self.capture_manager.destroy, self._stop_timeline, self.camera_manager.destroy,
                     self.robot_manager.close, lambda: self.scene_manager.close(discard_stage=True), super().close]
        if self.trajectory_executor is not None:
            callbacks.insert(0, self.trajectory_executor.close)
        for callback in callbacks:
            try:
                callback()
            except Exception as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error
