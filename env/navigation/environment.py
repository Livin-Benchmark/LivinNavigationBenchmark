"""Navigation environment and model-observation setup.

Importing this module must not load Isaac Sim before SimulationApp starts.
"""

from env.camera_manager.capture.render_sync import zero_delay_kit_args
from utils.pipeline_utils import (
    load_component_config,
    DEFAULT_EXECUTOR, DEFAULT_FOLLOWER, DEFAULT_LOCOMOTION_POLICY, DEFAULT_NAV_CAMERA,
)


def disable_unused_physics_sensors(manager):
    """Navigation uses articulation state and PhysX reports, not Isaac sensor prims.

    The optional native sensor plugin crashed in its contact callback in this
    workload. Unload that unused consumer before creating the physics scene;
    leave omni.physx and our ContactReportAPI subscription enabled.
    """
    name = 'isaacsim.sensors.physics'
    if manager.is_extension_enabled(name):
        manager.set_extension_enabled_immediate(name, False)
    if manager.is_extension_enabled(name):
        raise RuntimeError('Unable to disable unused Isaac physics sensor extension')
    return [name]


def simulation_app_kit_args():
    """Return Kit CLI arguments for single-GPU headless simulation.

    Navigation runs with multi_gpu=False, so multi-GPU IOMMU/P2P bandwidth
    probing at startup only stalls initialization on multi-GPU hosts.
    """
    return [
        *zero_delay_kit_args().split(),
        "--/validate/iommu/enabled=false",
        "--/validate/p2p/enabled=false",
    ]


def build_config(*, cameras=("front",), camera_config=DEFAULT_NAV_CAMERA, camera_fields=(), observations=None,
                 follower=DEFAULT_FOLLOWER, locomotion_policy=DEFAULT_LOCOMOTION_POLICY,
                 seed=0):
    from .cameras import select_cameras
    cameras = select_cameras(cameras, camera_config, camera_fields, observations=observations)
    return assemble_config(cameras, follower, locomotion_policy, seed)


def assemble_config(cameras, follower, locomotion_policy, seed):
    from omegaconf import OmegaConf
    from env.trajectory_executor.timing import PHYSICS_DT

    robot_config = load_component_config("robot", "g1")
    return OmegaConf.create(
        {
            "sim": {
                "device": "cpu",
                "use_fabric": True,
                "physx_gpu_override": 0,
                "seed": seed,
                "dt": PHYSICS_DT,
                "initialization_steps": 0,
                "wait_for_textures": False,
                "render_interval": 10,
                "render": {"enable_ambient_occlusion": True},
                "scene": {"num_envs": 1, "env_spacing": 7.0},
            },
            "robot": robot_config,
            "camera": cameras,
            "follower": load_component_config("follower", follower),
            "locomotion_policy": load_component_config("locomotion_policy", locomotion_policy),
            "trajectory_executor": load_component_config("trajectory_executor", DEFAULT_EXECUTOR),
        }
    )


def create_environment(config, app, *, task_data, scene_path, lighting_path, conditions, video_enabled, scene_queries,
                       spawn_config=None):
    from .spawn import position_config, select_pose

    from env.environment.task_env import TaskEnv
    from env.scene_manager.episode_lighting import EpisodeLighting

    if spawn_config is None:
        spawn_config = position_config(conditions["config"])

    class NavigationTaskEnv(TaskEnv):
        def __init__(self, *args, **kwargs):
            self.episode_conditions = conditions
            self.episode_lighting = None
            self._prior_settings = {}
            super().__init__(*args, **kwargs)

        def _set_task_start(self):
            self.robot_manager.set_task_start(dict(self.task_data, start_yaw_degrees=self.episode_conditions["resolved_yaw_degrees"]))

        def _release_episode_lighting(self):
            if self.episode_lighting is not None:
                self.episode_lighting.close()
                self.episode_lighting = None
            if getattr(self, "_prior_settings", None):
                import carb.settings
                settings = carb.settings.get_settings()
                for key, value in self._prior_settings.items():
                    if value is None:
                        settings.destroy_item(key)
                    else:
                        settings.set(key, value)
                self._prior_settings.clear()

        def setup_sim_cfg(self, config):
            super().setup_sim_cfg(config)
            randomizes_position = spawn_config["radius_m"] > 0
            self.sim_cfg.sim.enable_scene_query_support = (video_enabled or scene_queries or randomizes_position
                                                           or self.sim_cfg.sim.enable_scene_query_support)

        def _identify_contact_scene(self):
            if not self.task_data.get('scene'):
                architecture = self.stage.GetPrimAtPath(self.scene_manager.root_path + '/Architecture')
                native_id = architecture.GetCustomDataByKey('nativeSurfaceSceneId') if architecture else None
                self.task_data = dict(self.task_data, scene=native_id or self.task_scene_path.parent.name)

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            from env.contact_manager.physx import create_contact_monitor
            self._identify_contact_scene()
            self.contact_monitor = create_contact_monitor(self)
            sim.contact_monitor = self.contact_monitor
            self._apply_episode_lighting()

        def _apply_episode_lighting(self):
            conditions = self.episode_conditions
            import carb.settings
            settings = carb.settings.get_settings()
            render_settings = conditions["config"]["render_settings"]
            for key, value in render_settings.items():
                if key not in self._prior_settings:
                    self._prior_settings[key] = settings.get(key)
                settings.set(key, value)
            keys = set(render_settings) | {
                "/rtx/rendermode", "/rtx/post/tonemap/op", "/rtx/post/tonemap/filmIso",
                "/rtx/post/tonemap/exposureTime", "/rtx/post/tonemap/fNumber", "/rtx/post/tonemap/whitepoint"}
            applied = {key: settings.get(key) for key in sorted(keys)}
            # Carbonite arrays are converted to JSON-compatible values.
            applied = {key: list(value) if value is not None and not isinstance(value, (bool, int, float, str))
                       else value for key, value in applied.items()}
            if conditions.get("render_settings_applied") is not None and conditions["render_settings_applied"] != applied:
                raise ValueError("Replay rendering settings differ from the archived episode")
            conditions["render_settings_applied"] = applied
            if self.episode_lighting is None:
                cfg = conditions["config"]
                self.episode_lighting = EpisodeLighting(
                    self.scene_manager.stage, self.scene_manager.root_path, paths=cfg["light_paths"],
                    intensity_scope=cfg.get("light_intensity_scope", "all_active"))
            conditions["lighting"] = self.episode_lighting.apply(
                conditions["light_intensity_scale"], replay=conditions.get("lighting"),
                temperature_kelvin=conditions.get("white_light_temperature_kelvin"))

        def reset(self, seed=None, options=None):
            if seed is not None and seed != self.episode_conditions["identity"]["seed"]:
                raise ValueError("Recreate navigation episode conditions before changing reset seed")
            monitor = getattr(self, "contact_monitor", None)
            if monitor is not None:
                self._apply_episode_lighting()
                self._identify_contact_scene()
                monitor.record = lambda event: None
                view = getattr(monitor, 'tensor_view', None)
                backend = getattr(monitor, 'tensor_sim', None)
                monitor.reset()
                if view is not None:
                    monitor.tensor_sim, monitor.tensor_view = backend, view
            return super().reset(seed=seed, options=options)

        def _reset_trajectory_executor(self):
            conditions = self.episode_conditions
            if spawn_config['radius_m'] > 0:
                from env.scene_manager.spawn_geometry import make_spawn_checker
                checker = make_spawn_checker(self, spawn_config)
                selected = select_pose(self.task_data, conditions, checker, config=spawn_config)
                conditions['position'] = selected
                entity = self.robot_manager._locomotion_robot()
                root = entity.data.root_state_w.clone()
                root[0, 0], root[0, 1] = selected['resolved_xy']
                if 'resolved_yaw_degrees' in selected:
                    import math
                    yaw = math.radians(selected['resolved_yaw_degrees'])
                    root[0, 3:7] = root.new_tensor([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])
                    entity.data.default_root_state[0, 3:7] = root[0, 3:7]
                entity.data.default_root_state[0, :2] = root[0, :2] - self.robot_manager.scene.env_origins[0, :2]
                entity.write_root_state_to_sim(root)
                entity.reset()
                self.sim.sim.forward()
                self.robot_manager.scene.update(self.dt)
            # The controller sees the chosen start on its very first reset.
            super()._reset_trajectory_executor()

        def _close_scene_hooks(self):
            self._release_episode_lighting()
            monitor = getattr(self, "contact_monitor", None)
            self.contact_monitor = None
            if monitor is not None:
                if self.sim is not None:
                    self.sim.unwrapped.contact_monitor = None
                monitor.close()

    return NavigationTaskEnv(config, app, task_data=task_data,
                             scene_path=scene_path, lighting_path=lighting_path)
