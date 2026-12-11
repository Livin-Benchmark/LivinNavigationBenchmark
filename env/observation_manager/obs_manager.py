"""Policy observations for a single G1 navigation episode."""

import numpy as np

from env.camera_manager.capture.render_sync import wait_for_latest_cameras
from env.navigation.depth import DepthSettings
from env.robot_manager.poses import quaternion_matrix


class NavigationObservations:
    def __init__(self, env):
        self.env = env
        self.names = env.camera_manager.camera_names[0]
        self.cameras = env.camera_manager.cameras[0]
        self.fields = {name: env.camera_config[name]["fields"] for name in self.names}
        self.depth_settings = {}
        for name, camera in zip(self.names, self.cameras, strict=True):
            if "depth" in self.fields[name]:
                settings = DepthSettings(**env.camera_config[name]["depth"])
                settings.validate_clipping_range(camera.get_clipping_range())
                self.depth_settings[name] = settings
        self.mounts = CameraMounts(env) if any("camera_to_base" in fields for fields in self.fields.values()) else None

    def capture(self, origin):
        poses = self.mounts.world_poses() if self.mounts else None
        wait_for_latest_cameras(self.env, env_ids=[0])
        samples = self.env.capture_manager.step(env_ids=[0])
        vision = {}
        for index, (name, camera, sample) in enumerate(zip(self.names, self.cameras, samples, strict=True)):
            fields = self.fields[name]
            width, height = camera.get_resolution()
            view = {}
            vision[name] = view
            if "color" in fields:
                rgb = sample["rgb"][0]["data"][:, :, :3]
                if rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
                    raise ValueError(f"{name} observation must be uint8 {height}x{width} RGB")
                view["color"] = rgb
            if "depth" in fields:
                depth = sample["distance_to_image_plane"][0]["data"]
                if depth.shape == (height, width, 1):
                    depth = depth[:, :, 0]
                if depth.shape != (height, width):
                    raise ValueError(f"{name} depth must be {height}x{width}")
                view["depth"] = self.depth_settings[name].apply(depth.astype(np.float32, copy=False))
            if "intrinsic_matrix" in fields:
                view["intrinsic_matrix"] = camera_intrinsics(camera)
            if "camera_to_base" in fields:
                view["camera_to_base"] = camera_to_base(poses[index], origin, self.env.robot_manager.floor_z)
        task = self.env.task_data
        instruction = task.get("instruction", "") if task.get("task_type") == "pointnav" else task["instruction"]
        return dict(vision=vision, state={}, action={}, data_format_version="v1.0",
                    additional_info={"frequency": 0}, instruction=instruction)


class CameraMounts:
    """World poses of mounted cameras from live PhysX link poses.

    Under Fabric the USD poses of links and cameras stay at their spawn values,
    and reading a prim through Fabric can overwrite its rendered pose with them.
    The link-to-camera transform is static, so it is taken from USD once.
    """

    def __init__(self, env):
        import omni.usd
        from pxr import UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        self.robot_manager = env.robot_manager
        self.mounts = []
        for camera in env.camera_manager.cameras[0]:
            prim = stage.GetPrimAtPath(camera.prim_path)
            link = prim.GetParent()
            while link.IsValid() and not link.HasAPI(UsdPhysics.RigidBodyAPI):
                link = link.GetParent()
            if not link.IsValid():
                raise ValueError(f"Camera {camera.prim_path} is not mounted on a rigid body")
            # Gf matrices act on row vectors; transpose to column convention.
            link_from_camera = np.array(cache.ComputeRelativeTransform(prim, link)[0]).T
            rotation = link_from_camera[:3, :3] / np.linalg.norm(link_from_camera[:3, :3], axis=0)
            # USD cameras look along -z with +y up; OpenCV looks along +z with +y down.
            link_from_camera[:3, :3] = rotation @ np.diag([1.0, -1.0, -1.0])
            self.mounts.append((link.GetName(), link_from_camera))

    def world_poses(self):
        links = self.robot_manager.read_body_poses(sorted({name for name, _ in self.mounts}))
        poses = []
        for name, link_from_camera in self.mounts:
            world_from_link = np.eye(4)
            world_from_link[:3, :3] = quaternion_matrix(links[name]["quaternion_wxyz"])
            world_from_link[:3, 3] = links[name]["xyz"]
            poses.append(world_from_link @ link_from_camera)
        return poses


def camera_intrinsics(camera):
    """Pinhole K for square pixels, with pixel centers at integer coordinates (OpenCV)."""

    width, height = camera.get_resolution()
    focal = width * camera.get_focal_length() / camera.get_horizontal_aperture()
    return np.array([[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]])


def camera_to_base(world_from_camera, origin, floor_z):
    """Map OpenCV camera coordinates (x right, y down, z forward) to the base frame.

    `world_from_camera` is the camera's 4x4 world pose in OpenCV axes. The base
    frame is the action frame of the observation: x forward along the robot yaw,
    y left, z up, origin on the floor below the robot root.
    """

    cos, sin = np.cos(origin["yaw"]), np.sin(origin["yaw"])
    base_from_world = np.eye(4)
    base_from_world[:3, :3] = [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]]
    base_from_world[:3, 3] = -base_from_world[:3, :3] @ [origin["xyz"][0], origin["xyz"][1], floor_z]
    return base_from_world @ world_from_camera
