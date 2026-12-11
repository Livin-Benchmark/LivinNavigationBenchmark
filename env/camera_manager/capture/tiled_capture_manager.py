"""
Tiled capture manager: initializes tiled render products and annotators for eval.
"""

from contextlib import contextmanager
import copy
from typing import List

from isaacsim.sensors.camera import Camera
from omegaconf import DictConfig, OmegaConf
import torch

from env.camera_manager.camera_manager import CameraManager
from env.camera_manager.capture.camera_view import CameraView
from env.environment.isaac.navigation_env import LivinNavigationEnv


MAX_TILES_PER_PRODUCT = 8


class TiledCaptureManager:
    """
    Manages tiled camera capture: initializes cameras, render products, and annotators, and handles video recording.
    """

    def __init__(
        self,
        num_envs: int,
        config: DictConfig,
        camera_manager: CameraManager,
        device: torch.device,
    ):
        self.sim: LivinNavigationEnv = None
        self.config = config
        self.camera_manager = camera_manager
        self.num_envs = num_envs
        self.render_per_env = config.get("render_per_env", False)
        if not isinstance(self.render_per_env, bool):
            raise ValueError("render_per_env must be a boolean")
        self._env_products = {}
        self._startup_products_active = True
        self.device = device
        self.tiled_render_products: list = []  # all the render products
        self.annotator_type: List[List[str]] = []
        self.cameras: List[List[Camera]] = camera_manager.cameras
        self.camera_names: List[List[str]] = camera_manager.camera_names
        self.tiled_cameras: List[CameraView] = []
        self.camera_prim_paths: List[List[str]] = []
        # Shared views and buffers are indexed by resolution group, not camera ID.
        self._camera_tiles: dict = {}
        self._capture_signature = None
        self._output_buffers: dict = {}

    def initialize(self, sim: LivinNavigationEnv):
        """
        Initialize the capture manager.
        This method should be called before the simulation context is created.
        """
        if len(self.cameras) == 0:
            self.cameras = self.camera_manager.cameras
            self.camera_names = self.camera_manager.camera_names
        self.num_cams = len(self.cameras[0])
        self.sim = sim

    def init_cameras(self):
        """
        Initialize cameras based on the configuration.
        1. Initialize the cameras
        2. Get all render_product control
        3. Attach Annotator
        """
        from isaacsim.core.utils.stage import get_current_stage
        self.cameras = self.camera_manager.cameras
        self.camera_names = self.camera_manager.camera_names
        paths = [[camera.prim_path for camera in row] for row in self.cameras]
        annotator_config = OmegaConf.to_container(self.config.annotator, resolve=True) or {}
        signature = (
            paths,
            [[tuple(camera.get_resolution()) for camera in row] for row in self.cameras],
            self.camera_names,
            annotator_config,
        )
        stage = get_current_stage()
        if (signature == self._capture_signature
                and all(stage.GetPrimAtPath(product.path).IsValid() for product in self.tiled_render_products)):
            return
        self._release_capture()
        self.camera_prim_paths = paths
        self.num_cams = len(self.cameras[0])
        self.annotator_type = [[] for _ in range(self.num_cams)]

        import warp as wp

        from env.camera_manager.capture.camera_view import ANNOTATOR_SPEC

        # RTX capture and tile extraction require CUDA even when physics runs on CPU.
        capture_device = str(self.device) if torch.device(self.device).type == "cuda" else "cuda"
        groups = {}
        for cam_id, camera_name in enumerate(self.camera_names[0]):
            capture_config = annotator_config.get(camera_name, annotator_config.get('common', {}))
            if not capture_config.get('enabled', False):
                continue
            types = list(dict.fromkeys(
                setting['type'] for key, setting in capture_config.items() if key != 'enabled'))
            self.annotator_type[cam_id] = types
            if not types:
                continue
            for env_id, row in enumerate(self.cameras):
                resolution = tuple(row[cam_id].get_resolution())
                owner = env_id if self.render_per_env else None
                key = (owner, resolution, tuple(sorted(types)))
                groups.setdefault(key, []).append((cam_id, env_id, paths[env_id][cam_id]))

        chunks = (
            (key, members[start:start + MAX_TILES_PER_PRODUCT])
            for key, members in groups.items()
            for start in range(0, len(members), MAX_TILES_PER_PRODUCT)
        )
        for group_id, ((owner, resolution, types), members) in enumerate(chunks):
            view = CameraView([path for _, _, path in members], name=f'capture_group_{group_id}',
                              camera_resolution=resolution, output_annotators=types)
            self.tiled_cameras.append(view)
            self.tiled_render_products.append(view._render_product)
            if self.render_per_env:
                texture = view._render_product.hydra_texture
                self._env_products.setdefault(owner, []).append(texture)
            tile_indices = {path: index for index, path in enumerate(view.prim_paths)}
            for cam_id, env_id, path in members:
                self._camera_tiles[cam_id, env_id] = (group_id, tile_indices[path])
            self._output_buffers[group_id] = {
                name: wp.zeros((len(members), resolution[1], resolution[0], ANNOTATOR_SPEC[name]['channels']),
                               dtype=ANNOTATOR_SPEC[name]['dtype'], device=capture_device)
                for name in types}
        self._capture_signature = copy.deepcopy(signature)

    @contextmanager
    def render_request(self, env_ids=None):
        """Enable requested RTX products for the duration of a synchronous capture."""
        ids = range(self.num_envs) if env_ids is None else set(env_ids)
        # Leave native products enabled through headless reset/texture loading.
        # From the first explicit capture onward they sleep between requests.
        if self._startup_products_active:
            for textures in self._env_products.values():
                for texture in textures:
                    texture.set_updates_enabled(False)
            self._startup_products_active = False
        active = []
        try:
            for env_id in ids:
                if not 0 <= env_id < self.num_envs:
                    raise IndexError(f"Unknown capture environment {env_id}")
                for texture in self._env_products.get(env_id, ()):
                    texture.set_updates_enabled(True)
                    active.append(texture)
            yield
        finally:
            for texture in active:
                texture.set_updates_enabled(False)

    def step(self, env_ids: List[int] = None, cam_ids: List[int] = None) -> List[List[List[any]]]:
        """
        Step the annotator. When env_id and cam_id is given, use the given. Otherwise apply to all cameras.
        Args:
            env_ids: List[int] - list of environment IDs to process
            cam_ids: List[int] - list of camera IDs to process
        Returns:
            List[List[List[Any]]] : returns the required data from annotators for required env_ids and cam_ids
            Format: data[cam_id][annotator_name] = [env_0_data, env_1_data, ...]
            where each env_i_data is {data: numpy_array, info: dict}
        """

        if env_ids is None:
            env_ids = list(range(self.num_envs))
        if cam_ids is None:
            cam_ids = list(range(len(self.cameras[0])))

        data = []
        # Keep this cache local: a subsequent capture must read the new frame.
        captured = {}
        for cam_id in cam_ids:
            cam_data = {}
            for annotator_name in self.annotator_type[cam_id]:
                env_list = []
                for env_id in env_ids:
                    group_id, tile_id = self._camera_tiles[cam_id, env_id]
                    key = (group_id, annotator_name)
                    if key not in captured:
                        out, info = self.tiled_cameras[group_id].get_data(
                            annotator_name, out=self._output_buffers[group_id][annotator_name])
                        self._output_buffers[group_id][annotator_name] = out
                        captured[key] = (out.numpy(), info)
                    out_np, info = captured[key]
                    env_list.append({"data": out_np[tile_id], "info": info})
                cam_data[annotator_name] = env_list
            data.append(cam_data)
        return data

    def reset(
        self,
    ):
        """
        Soft Reset do not need to reset the replicator writer and camera.
        Only Hard Reset need which means if we reset simulation backend we need to initialize camera again
        Since Render product change, we also need to attch a new writer maybe
        """
        self.init_cameras()

    def _release_capture(self):
        for view in self.tiled_cameras:
            if view is not None:
                view._clean_up_tiled_sensor()
        self.tiled_cameras.clear()
        self.tiled_render_products.clear()
        self.annotator_type.clear()
        self._output_buffers.clear()
        self.camera_prim_paths.clear()
        self._env_products.clear()
        self._startup_products_active = True
        self._camera_tiles.clear()
        self._capture_signature = None

    def destroy(self):
        self._release_capture()
        # Camera handles belong to CameraManager, do not clear its shared lists.
        self.cameras = []
        self.camera_names = []
        self.sim = None
