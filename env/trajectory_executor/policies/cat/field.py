"""Native CAT fast-marching fields over live environment collision voxels.

Observation layout and command projection follow upstream cat_ppo/envs/g1/play_cat.py.
The environment supplies occupancy and actual body poses; this module owns no simulator.

Adapted from GalaxyGeneralRobotics/Click-and-Traverse (Apache-2.0),
866ba392f1c1e84b92ad75fa66550f26e8af8e48. Local changes: live scene
occupancy, moving grid, and sampling without the upstream MuJoCo environment.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from env.trajectory_executor.policies.cat.config import ground_filter_height, native_module


def rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Invalid CAT body orientation")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


class SceneField:
    def __init__(self, config, sampler, floor_z):
        if sampler is None:
            raise ValueError("CAT requires a live scene collision sampler")
        self.sampler = sampler
        self.native = native_module(config, "pf")
        self.cfg = self.native.PFConfig()
        # Keep sampling the floor for an exact live occupancy query, then apply
        # the native policy's ground rejection without changing physical contacts.
        self.cfg.origin_w = self.cfg.origin_w.copy()
        self.cfg.origin_w[2] = floor_z - self.cfg.voxel
        _, self.grid = self.native.make_grid(self.cfg)
        self.floor_z = floor_z
        self.ground_filter_height = ground_filter_height(config)
        self.updates = 0
        self.origin = self.sdf = self.bf = self.gf = None

    def update(self, goal, state):
        center = np.floor(np.asarray(state["xyz"][:2]) / self.cfg.voxel) * self.cfg.voxel
        self.origin = self.cfg.origin_w + np.r_[center, 0.0]
        shape = (self.cfg.Nx, self.cfg.Ny, self.cfg.Nz)
        mask = self.sampler.sample(self.origin, shape, self.cfg.voxel)
        if mask.shape != shape or mask.dtype != bool:
            raise RuntimeError("CAT collision sampler returned an invalid occupancy grid")
        mask = mask.copy()
        heights = self.origin[2] + (np.arange(shape[2]) + 0.5) * self.cfg.voxel
        # Upstream deploy/scripts/exp_dis_pf/filter_ground.py removes points
        # below the support plane + 0.10 m before constructing its obstacle map.
        mask[:, :, heights < self.floor_z + self.ground_filter_height] = False
        if mask.all():
            raise RuntimeError("CAT scene field must contain free-space voxels")
        if not mask.any():
            # Match octomap_bridge.py's empty-map fallback. Its two distant
            # top-corner seeds keep the upstream fast-marching helpers defined;
            # nearby robot observations truncate their distance and omit normals.
            # These are field-only numerical seeds, never physical obstacles.
            mask[0, 0, -1] = mask[0, -1, -1] = True
        self.sdf = self.native.make_sdf(mask, self.cfg.voxel)[..., None]
        self.bf = self.native.grad3(self.sdf[..., 0], self.cfg.voxel)
        if goal.active:
            local_goal = np.r_[np.asarray(goal.xy) - center, self.floor_z + 0.75]
            seed = sum((axis - coordinate) ** 2 for axis, coordinate in zip(self.grid, local_goal)) <= self.cfg.goal_seed_r ** 2
            if not np.any(seed & ~mask):
                raise ValueError("CAT local goal is outside the field or entirely inside collision geometry")
            _, self.gf = self.native.make_guidance_field_progressive(
                self.cfg, self.grid, mask, local_goal, self.bf, self.sdf[..., 0]
            )
        else:
            self.gf = np.zeros((*shape, 3), dtype=np.float32)
        if not all(np.isfinite(a).all() for a in (self.sdf, self.bf, self.gf)):
            raise RuntimeError("Nonfinite CAT scene field")
        self.updates += 1

    def sample(self, field, positions):
        # Preserve the released player's grid-index convention and corner order.
        index = (np.asarray(positions) - self.origin) / self.cfg.voxel
        index = np.clip(index, 0, np.asarray(field.shape[:3]) - 2)
        base = np.floor(index).astype(int)
        fraction = index - base
        offsets = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
        corners = base[:, None] + offsets
        values = field[corners[..., 0], corners[..., 1], corners[..., 2]]
        wx, wy, wz = [np.stack((1 - f, f), axis=1) for f in fraction.T]
        weights = (wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]).reshape(-1, 8)
        return np.einsum("ne,nec->nc", weights, values)

    def observation(self, positions, quaternion, phase_update=None):
        guidance = self.sample(self.gf, positions)
        barrier = self.sample(self.bf, positions)
        distance = self.sample(self.sdf, positions)
        # Reuse the upstream command projection, which has the same semantics
        # as the player's compute_cmd_from_rtf, without constructing a MuJoCo env.
        selected = [0, 3, 4, 5, 6]  # head, feet and hands
        command = self.native.PotentialField.compute_cmd_from_rtf(
            None, guidance[1], guidance[selected], barrier[selected]
        )
        if phase_update is not None:
            moving = phase_update(command)
            guidance = guidance * float(moving) / (np.linalg.norm(guidance, axis=-1, keepdims=True) + 1e-6)
            barrier = barrier / (np.linalg.norm(barrier, axis=-1, keepdims=True) + 1e-6)
        navi = self.native.base2navi_transform(rotation(quaternion))
        guidance, barrier, command = guidance @ navi, barrier @ navi, command @ navi
        command[2] = 0.0
        barrier = barrier * (distance < 0.5)
        distance = np.clip(distance, -1.0, 0.5)
        chunks = []
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 7), (7, 9), (9, 11)):
            chunks.extend((guidance[lo:hi].ravel(), barrier[lo:hi].ravel(), distance[lo:hi].ravel()))
        return np.concatenate(chunks), command
