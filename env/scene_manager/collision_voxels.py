"""Sample current PhysX collision geometry without advancing the simulation."""

import math
import time

import numpy as np


class CollisionVoxels:
    def __init__(self, excluded_paths, overlap=None):
        if overlap is None:
            from omni.physx import get_physx_scene_query_interface

            overlap = get_physx_scene_query_interface().overlap_box
        self.overlap = overlap
        self.excluded_paths = tuple(str(p).rstrip("/") for p in excluded_paths)
        if not self.excluded_paths:
            raise ValueError("Collision sampling requires the robot asset paths to exclude")
        self.diagnostics = {}

    def sample(self, origin, shape, voxel):
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Voxel origin must be finite XYZ")
        if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("Voxel grid dimensions must be positive integers")
        if not math.isfinite(voxel) or voxel <= 0:
            raise ValueError("Voxel size must be positive and finite")
        occupied = np.zeros(shape, dtype=bool)
        queries = 0
        started = time.monotonic()

        def intersects(low, high):
            nonlocal queries
            found = False

            def report(hit):
                nonlocal found
                paths = (str(hit.rigid_body), str(hit.collision))
                if any(path == root or path.startswith(root + "/") for path in paths for root in self.excluded_paths):
                    return True
                found = True
                return False

            # Break exact face ties toward the lower voxel, so a floor at a
            # grid boundary occupies the layer below it. Translate all boxes
            # equally: shrinking them would miss thin surfaces at shared faces.
            center = origin + (low + high) * (0.5 * voxel) + voxel * 1e-4
            half = (high - low) * (0.5 * voxel)
            queries += 1
            self.overlap(tuple(half), tuple(center), (0.0, 0.0, 0.0, 1.0), report, False)
            return found

        # Reject empty blocks first. Only blocks touching collision geometry are
        # subdivided, down to the configured voxel size; no AABB occupancy fill.
        pending = [(np.zeros(3, dtype=int), np.asarray(shape))]
        while pending:
            low, high = pending.pop()
            if not intersects(low, high):
                continue
            extent = high - low
            axis = int(np.argmax(extent))
            if extent[axis] == 1:
                occupied[tuple(low)] = True
                continue
            middle = (low[axis] + high[axis]) // 2
            left_high, right_low = high.copy(), low.copy()
            left_high[axis] = right_low[axis] = middle
            pending.extend(((low, left_high), (right_low, high)))
        self.diagnostics = dict(voxel_queries=queries, occupied_voxels=int(occupied.sum()),
                                scene_sample_seconds=time.monotonic() - started)
        return occupied
