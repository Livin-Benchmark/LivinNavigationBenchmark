from collections.abc import Sequence
from copy import deepcopy
from typing import List, Tuple

from isaacsim.core.prims import SingleGeometryPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.sensors.camera import Camera
import numpy as np
from numpy import ndarray
from omegaconf import DictConfig, OmegaConf
import torch

from env.environment.isaac.navigation_env import LivinNavigationEnv
from utils.path import ROOT_DIR
from env.seeding import seed_everywhere
from utils.pipeline_utils import load_component_config
from utils.rotations import (
    euler_angles_to_quat,
)


class CameraManager:
    """
    This manager is responsible for managing all cameras in the environment.
    It handles camera creation, configuration, and management of camera-related operations.
    """

    def __init__(
        self,
        num_envs: int,
        camera_config: DictConfig,
        device: torch.device,
        seeds_per_env: Sequence[int] | None = None,
    ):
        """
        Initialize the CameraManager with the number of environments, camera configuration and device.
        We also handle camera_predefined_action here.
        """
        self.num_envs = num_envs
        self.num_cams = 1
        self.camera_config = camera_config
        self.presets = load_component_config("camera", camera_config["preset_catalog"])
        self.init_config = camera_config
        self.device = device
        self.sim: LivinNavigationEnv = None
        self.cameras: List[List[Camera]] = []  # List of cameras for all environments
        self.cameras_xform_path: List[List[str]] = []  # List of camera xforms path
        self.cameras_xform: List[List[SingleGeometryPrim]] = []  # List of camera xforms
        self.camera_names: List[List[str]] = []  # List of camera names
        self.action_noise: List[
            List[Tuple[ndarray]]
        ] = []  # Describes noise in coordinates and orientation when a camera moves, read from config
        self.camera_poses: List[List[ndarray]] = []
        self._seeds_per_env: List[int] | None = None
        self.update_env_seeds(seeds_per_env)

    def update_env_seeds(self, seeds: Sequence[int] | None):
        """Update per-environment seed list used for camera randomness."""
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list

    def _set_env_seed(self, env_id: int):
        if self._seeds_per_env is None:
            return
        if env_id < 0 or env_id >= len(self._seeds_per_env):
            raise IndexError(f"Requested env_id {env_id} exceeds configured seeds (len={len(self._seeds_per_env)}).")
        seed_everywhere(self._seeds_per_env[env_id])

    def _camera_handles_valid(self) -> bool:
        """Check whether cached camera prim handles are still valid on the stage."""
        if not self.cameras_xform or len(self.cameras_xform) != self.num_envs:
            return False
        for env_xforms in self.cameras_xform:
            for camera_xform in env_xforms:
                try:
                    prim = camera_xform.prim
                    if prim is None or not prim.IsValid():
                        return False
                except Exception:
                    return False
        return True

    def _remove_camera_prims(self):
        """Remove existing camera prims when rebuilding after a hard scene reset."""
        stage = get_current_stage()
        for env_paths in self.cameras_xform_path:
            for prim_path in env_paths:
                if is_prim_path_valid(prim_path):
                    try:
                        stage.RemovePrim(prim_path)
                    except Exception:
                        pass

    def destroy(self):
        self._remove_camera_prims()
        self.physics_sim_view = self.sim = None
        self.cameras = []
        self.cameras_xform_path = []
        self.cameras_xform = []
        self.camera_names = []
        self.action_noise = []
        self.camera_poses = []

    def _rebuild_cameras(self):
        """Recreate cameras and xforms when previous handles expired."""
        self._remove_camera_prims()
        self.cameras = []
        self.cameras_xform_path = []
        self.cameras_xform = []
        self.camera_names = []
        self.action_noise = []
        self.camera_poses = []
        self.create_cameras()

    def initialize(self, sim: LivinNavigationEnv):
        """
        Initialize the camera manager.
        This method should be called before the simulation context is created.

        """
        self.create_cameras()
        self.sim = sim
        if self._seeds_per_env:
            seed_everywhere(self._seeds_per_env[0])

    def post_init(self):
        """
        This method should be called after the simulation context is created.
        """
        self.physics_sim_view = SimulationManager.get_physics_sim_view()
        for env_id in range(self.num_envs):
            for camera_xform in self.cameras_xform[env_id]:
                camera_xform.initialize(self.physics_sim_view)

    def create_cameras(self):
        """
        Create cameras based on the configuration. We create camera prims here and set camera parameters here.
        We do not set camera pose here, which is handled by init_camera_pose.
        We do not init camera here(create render product), which is handled by init_cameras.
        This method should be called at the first reset of the environment.
        """
        # This could involve creating camera instances and setting their properties
        for env_id in range(self.num_envs):
            env_name = f"/World/envs/env_{env_id}"
            self.cameras.append([])
            self.cameras_xform_path.append([])
            self.cameras_xform.append([])
            self.action_noise.append([])
            self.camera_names.append([])
            cam_id = 0
            config = deepcopy(OmegaConf.to_container(self.init_config, resolve=True))
            config.pop("preset_catalog", None)
            if "output_dir" in config:
                config.pop("output_dir")
            if "disable_render_product" in config:
                config.pop("disable_render_product")
            if "render_frame_num" in config:
                config.pop("render_frame_num")
            config.pop("render_per_env", None)
            if "enable_tiled" in config:
                config.pop("enable_tiled")
            if "colorize_depth" in config:
                self.colorize_depth = config.pop("colorize_depth")
            default_frequency = config.pop("default_frequency", self.presets.defaults.frequency)
            if "annotator" in config:
                config.pop("annotator")
            config.pop("depth", None)  # Navigation output defaults, not a camera prim.
            random_config = config.pop("random", {})
            self.random_config = OmegaConf.create(random_config)

            self.camera_config = OmegaConf.create(config)
            for camera_name, camera_config in self.camera_config.items():
                self.camera_names[env_id].append(camera_name)
                if camera_config.camera.get("mount_link") is not None:
                    cur_camera_xform_path = find_unique_string_name(
                        env_name + "/" + camera_config.camera.mount_link + "/" + f"Camera_{cam_id}",
                        is_unique_fn=lambda x: not is_prim_path_valid(x),
                    )
                else:
                    cur_camera_xform_path = find_unique_string_name(
                        env_name + f"/Camera_{cam_id}",
                        is_unique_fn=lambda x: not is_prim_path_valid(x),
                    )
                self.cameras_xform_path[env_id].append(cur_camera_xform_path)

                random_cfg = None
                if camera_name in random_config:
                    random_cfg = random_config[camera_name]
                else:
                    random_cfg = random_config.get("common", None)
                if hasattr(random_cfg, "action_noise"):
                    action_noise_pos = (
                        torch.tensor(random_cfg.action_noise.pos.min),
                        torch.tensor(random_cfg.action_noise.pos.max),
                    )
                    action_noise_ori = (
                        torch.tensor(random_cfg.action_noise.ori.min),
                        torch.tensor(random_cfg.action_noise.ori.max),
                    )
                    self.action_noise[env_id].append((action_noise_pos, action_noise_ori))
                else:
                    self.action_noise[env_id].append(
                        (
                            (torch.zeros(3), torch.zeros(3)),
                            (torch.zeros(3), torch.zeros(3)),
                        )
                    )

                model = self.presets.models.get(camera_config.camera.type)
                if model is None:
                    raise ValueError(f"{camera_name}: unknown camera type {camera_config.camera.type!r}")
                mesh = self.presets.meshes.get(camera_config.camera.mesh)
                if mesh is None:
                    raise ValueError(f"{camera_name}: unknown camera mesh {camera_config.camera.mesh!r}")
                if mesh.get("asset_path") is not None:
                    add_reference_to_stage(
                        usd_path=str(ROOT_DIR / "Assets" / mesh["asset_path"]),
                        prim_path=cur_camera_xform_path,
                    )
                else:
                    get_current_stage().DefinePrim(cur_camera_xform_path, "Xform")
                cur_camera_xform = SingleGeometryPrim(
                    prim_path=cur_camera_xform_path,
                    name=find_unique_string_name(
                        camera_name,
                        is_unique_fn=lambda x: not is_prim_path_valid(x),
                    ),
                    collision=mesh.collision,
                )
                self.cameras_xform[env_id].append(cur_camera_xform)
                cur_camera_path = cur_camera_xform_path + f"/{camera_name}"
                cur_camera_resolution = tuple(model["resolution"])
                cur_camera = Camera(
                    prim_path=cur_camera_path,
                    resolution=cur_camera_resolution,
                    frequency=default_frequency,
                )
                cur_camera.set_lens_distortion_model(
                    model.get("lens_distortion_model", self.presets.defaults.lens_distortion_model)
                )
                cur_camera.set_local_pose(
                    tuple(mesh["position"]),
                    tuple(mesh["orientation"]),
                    camera_config.camera.get("camera_axes", mesh.camera_axes),
                )
                if model.get("focal_length") is not None:
                    cur_camera.set_focal_length(model["focal_length"])
                if model.get("horizontal_aperture") is not None:
                    cur_camera.set_horizontal_aperture(model["horizontal_aperture"], False)
                if model.get("vertical_aperture") is not None:
                    cur_camera.set_vertical_aperture(model["vertical_aperture"], False)
                if model.get("clipping_range") is not None:
                    cur_camera.set_clipping_range(
                        near_distance=model["clipping_range"][0],
                        far_distance=model["clipping_range"][1],
                    )
                self.cameras[env_id].append(cur_camera)

                cam_id += 1
            self.num_cams = cam_id
        return

    def init_camera_pose(self, env_ids: Sequence[int] = None, use_randomization: bool = True):
        """
        Initialize camera poses based on the configuration.
        We do camera pose domain randomization here (if use_randomization=True).
        This method should be called at the beginning of the environment.

        Args:
            env_ids: Environment IDs to initialize. If None, initialize all.
            use_randomization: If True, apply domain randomization. If False, use exact base position from config.
                               Set to False during reset to ensure camera returns to fixed initial position.
        """
        # Implementation for initializing camera poses
        if env_ids is None:
            env_id_iter = range(self.num_envs)
        else:
            env_id_iter = [int(env_id) for env_id in env_ids]

        if not self.camera_poses or len(self.camera_poses) != self.num_envs:
            self.camera_poses = [[] for _ in range(self.num_envs)]

        for env_id in env_id_iter:
            self._set_env_seed(env_id)
            self.camera_poses[env_id] = []
            cam_id = 0
            for camera_name, camera_config in self.camera_config.items():
                if camera_name in self.random_config:
                    random_cfg = self.random_config[camera_name]
                else:
                    random_cfg = self.random_config.get("common", None)

                cur_camera_xform = self.cameras_xform[env_id][cam_id]
                random_pos = torch.zeros(3)
                random_ori = torch.zeros(3)
                # Only apply randomization if explicitly enabled (for initial setup)
                # During reset, use_randomization=False to ensure exact base position
                if use_randomization and random_cfg is not None and random_cfg.get("enabled", False):
                    if hasattr(random_cfg, "pos") and random_cfg.pos is not None:
                        random_pos_min = torch.tensor(random_cfg.pos.min)
                        random_pos_max = torch.tensor(random_cfg.pos.max)
                        random_pos = torch.from_numpy(np.random.uniform(random_pos_min, random_pos_max))
                    if hasattr(random_cfg, "ori") and random_cfg.ori is not None:
                        random_ori_min = torch.tensor(random_cfg.ori.min)
                        random_ori_max = torch.tensor(random_cfg.ori.max)
                        random_ori = torch.from_numpy(np.random.uniform(random_ori_min, random_ori_max))

                ori = camera_config.camera.get("ori")
                orientation = torch.tensor(self.presets.defaults.mount_orientation if ori is None else ori)
                if orientation.shape[0] == 3:
                    orientation = euler_angles_to_quat(orientation + random_ori, degrees=True)
                pos = camera_config.camera.get("pos")
                position = torch.tensor(self.presets.defaults.mount_position if pos is None else pos)
                final_position = position + random_pos
                cur_camera_xform.set_local_pose(
                    final_position,
                    orientation,
                )
                self.camera_poses[env_id].append(cur_camera_xform.get_local_pose())
                cam_id += 1

        return

    def reset(self):
        """
        Reset the camera manager for specific environments.
        This method should only be called when resetting the environment.
        """
        # If the scene was hard-reset, previous prim handles may be invalid
        if not self._camera_handles_valid():
            self._rebuild_cameras()

        # Implementation for resetting camera configurations
        self.post_init()
        env_id_list = list(range(self.num_envs))
        self.init_camera_pose(env_ids=env_id_list)
        self.sim.sim_step()
