"""Conservative spawn checks against live PhysX geometry; never steps physics."""
import itertools
import math

import numpy as np


SPAWN_METHOD = "physx_envelope_floor_mat_support_v2"


def robot_envelope(robot_manager, stage, floor_z, yaw, clearance):
    """Bound collision shapes using live link poses, not stale Fabric USD poses."""
    from isaaclab.sim import find_matching_prim_paths
    from pxr import Usd, UsdGeom, UsdPhysics
    from env.robot_manager.poses import quaternion_matrix

    entity = robot_manager._locomotion_robot()
    roots = find_matching_prim_paths(entity.cfg.prim_path)
    poses = robot_manager.read_body_poses(entity.body_names)
    base = np.asarray(robot_manager.read_locomotion_state()['xyz'])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                         [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.]])
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'],
                             useExtentsHint=False, ignoreVisibility=True)
    points = []
    for root in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            link = prim
            while link.IsValid() and not link.HasAPI(UsdPhysics.RigidBodyAPI):
                link = link.GetParent()
            if not link.IsValid() or link.GetName() not in poses:
                raise ValueError(f'Cannot bind robot collider to live body: {prim.GetPath()}')
            bounds = cache.ComputeRelativeBound(prim, link).ComputeAlignedRange()
            if bounds.IsEmpty():
                raise ValueError(f'Empty robot collision bounds: {prim.GetPath()}')
            corners = np.array(list(itertools.product(*zip(bounds.GetMin(), bounds.GetMax()))))
            pose = poses[link.GetName()]
            world = corners @ quaternion_matrix(pose['quaternion_wxyz']).T + pose['xyz']
            # XY relative to root; Z relative to the task's support floor.
            local = (world - [base[0], base[1], floor_z]) @ rotation
            points.extend(local.tolist())
    if not points:
        raise ValueError('No robot collision geometry for spawn validation')
    points = np.asarray(points)
    low, high = points.min(0), points.max(0)
    low[:2] -= clearance
    high += clearance
    return dict(low=low.tolist(), high=high.tolist(), yaw_radians=float(yaw)), roots


class SpawnGeometry:
    def with_yaw(self, yaw_degrees):
        """Rotate the conservative body envelope; retain support/clearance rules."""
        from copy import deepcopy
        envelope = deepcopy(self.description['envelope'])
        envelope['yaw_radians'] = math.radians(yaw_degrees)
        return SpawnGeometry(envelope, self.excluded, self.floor,
                             dict(floor_tolerance_m=self.tolerance,
                                  support_spacing_m=self.spacing), query=self.query,
                             mat_colliders=self.mat_colliders)

    def __init__(self, envelope, excluded_paths, floor_z, config, *, query=None,
                 mat_colliders=frozenset()):
        if query is None:
            from omni.physx import get_physx_scene_query_interface
            query = get_physx_scene_query_interface()
        self.query = query
        self.mat_colliders = mat_colliders
        self.excluded = tuple(str(p).rstrip('/') for p in excluded_paths)
        self.floor = float(floor_z)
        self.tolerance = config['floor_tolerance_m']
        self.spacing = config['support_spacing_m']
        self.low, self.high = np.array(envelope['low']), np.array(envelope['high'])
        yaw = envelope['yaw_radians']
        self.rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        self.quaternion = (0., 0., math.sin(yaw / 2), math.cos(yaw / 2))
        # Normal floor contact is permitted. Obstacles above this thin ground
        # band are rejected; the band itself is checked by support ray samples.
        self.low[2] = self.tolerance + 1e-4
        if self.high[2] <= self.low[2] or np.any(self.high[:2] <= self.low[:2]):
            raise ValueError('Invalid spawn envelope')
        self.description = dict(method=SPAWN_METHOD, envelope=envelope,
                                floor_z=self.floor, floor_tolerance_m=self.tolerance,
                                support_spacing_m=self.spacing)

    def _ignore_hit(self, hit):
        if str(hit.collision) in self.mat_colliders:
            return True
        return any(str(path) == root or str(path).startswith(root + '/')
                   for path in (hit.rigid_body, hit.collision) for root in self.excluded)

    def check(self, origin, xy):
        origin, xy = np.asarray(origin, dtype=float), np.asarray(xy, dtype=float)
        local_delta = (xy - origin) @ self.rotation
        half = (self.high - self.low) / 2
        half[:2] += np.abs(local_delta) / 2
        center = (self.high + self.low) / 2
        center[:2] = center[:2] @ self.rotation.T + (origin + xy) / 2
        center[2] += self.floor
        obstacle = []

        def overlap(hit):
            if not self._ignore_hit(hit):
                obstacle.append(str(hit.collision))
                return False
            return True

        # This enclosing oriented box covers the entire translated body sweep,
        # so even a wall thinner than the support grid cannot be skipped.
        self.query.overlap_box(tuple(half), tuple(center), self.quaternion, overlap, False)
        if obstacle:
            return dict(kind='body_or_connector_collision', path=obstacle[0])
        axes = [np.linspace(self.low[i], self.high[i],
                            max(2, math.ceil((self.high[i] - self.low[i]) / self.spacing) + 1)) for i in (0, 1)]
        steps = max(1, math.ceil(float(np.linalg.norm(xy - origin)) / self.spacing))
        for alpha in np.linspace(0, 1, steps + 1):
            base = origin + alpha * (xy - origin)
            for offset in itertools.product(*axes):
                point = np.asarray(offset) @ self.rotation.T + base
                hits = []

                def ray(hit):
                    if not self._ignore_hit(hit):
                        hits.append((float(hit.distance), float(hit.normal[2]), str(hit.collision)))
                    return True

                # A walkable mat must have valid support underneath. Test the nearest
                # remaining hit so a mat cannot hide a step, slope or gap.
                self.query.raycast_all((float(point[0]), float(point[1]), self.floor + .15),
                                       (0., 0., -1.), .3, ray)
                if not hits:
                    return dict(kind='unsupported', xy=point.tolist())
                distance, normal, path = min(hits)
                if abs(.15 - distance) > self.tolerance or normal < math.cos(math.radians(5)):
                    return dict(kind='uneven_support', xy=point.tolist(), path=path)
        return None


def make_spawn_checker(env, config):
    from env.contact_manager.ground import walkable_floor_mat_colliders

    floor_z = env.task_data['floor_z']
    state = env.robot_manager.read_locomotion_state()
    envelope, roots = robot_envelope(env.robot_manager, env.stage, floor_z, state['yaw'], config['clearance_m'])
    scene = env.scene_manager
    mats = frozenset(walkable_floor_mat_colliders(env.stage, scene.objects, scene.object_categories, floor_z))
    return SpawnGeometry(envelope, roots, floor_z, config, mat_colliders=mats)
