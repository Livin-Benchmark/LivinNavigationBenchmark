"""Rasterize the colliders of the on-disk initial episode stage for SPL and PPL."""
import ctypes
import json
import subprocess
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull, QhullError

CELL = 0.02
RADIUS = 0.15

_grids = OrderedDict()


@lru_cache(maxsize=1)
def _native_fill():
    source = Path(__file__).with_name("raster.cpp")
    with TemporaryDirectory(prefix="livin-raster-") as scratch:
        library = Path(scratch) / "raster.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True, capture_output=True,
        )
        fn = ctypes.CDLL(str(library)).rasterize
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int, ctypes.c_int, *([ctypes.c_double] * 5),
    ]
    fn.restype = None
    return fn


def _fill(triangles, support, blocked, origin, cell, floor, height):
    values = np.ascontiguousarray(triangles, dtype=np.float64)
    _native_fill()(
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(values),
        support.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        blocked.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        support.shape[1], support.shape[0], *origin, cell, floor, height,
    )


def _mesh_faces(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    starts = np.cumsum(counts) - counts
    triangles = []
    for j in range(1, max(counts, default=0) - 1):
        i = starts[counts > j + 1]
        triangles.append(np.column_stack((indices[i], indices[i + j], indices[i + j + 1])))
    return np.concatenate(triangles) if triangles else np.empty((0, 3), int)


def _box(lo, hi):
    vertices = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return vertices, ConvexHull(vertices).simplices


def _local_geometry(prim):
    from pxr import UsdGeom, UsdPhysics

    kind = prim.GetTypeName()
    if kind == "Cube":
        half = np.full(3, UsdGeom.Cube(prim).GetSizeAttr().Get() / 2)
        return _box(-half, half)
    if kind == "Mesh":
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        mode = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none"
        if mode == "boundingCube":
            return _box(vertices.min(0), vertices.max(0))
        if mode == "convexHull":
            try:
                return vertices, ConvexHull(vertices).simplices
            except QhullError:
                centered = vertices - vertices.mean(0)
                _, singular, axes = np.linalg.svd(centered, full_matrices=False)
                if len(singular) < 2 or singular[1] <= max(singular[0], 1.) * 1e-12:
                    raise ValueError(f"Degenerate collision hull: {prim.GetPath()}")
                if len(singular) > 2 and singular[2] > max(singular[0], 1.) * 1e-10:
                    raise ValueError(f"Invalid collision hull: {prim.GetPath()}")
                ring = ConvexHull(centered @ axes[:2].T).vertices
                return vertices, np.column_stack((np.full(len(ring) - 2, ring[0]), ring[1:-1], ring[2:]))
        if mode in ("none", "convexDecomposition", "sdf"):
            return vertices, _mesh_faces(mesh)
        raise ValueError(f"Unsupported mesh collision approximation {mode}: {prim.GetPath()}")
    if kind in ("Sphere", "Cylinder", "Cone", "Capsule"):
        import trimesh
        radius = prim.GetAttribute("radius").Get()
        if kind == "Sphere":
            model = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        else:
            height = prim.GetAttribute("height").Get()
            if kind == "Capsule":
                model = trimesh.creation.capsule(height=height, radius=radius, count=[16, 16])
            elif kind == "Cylinder":
                model = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
            else:
                model = trimesh.creation.cone(radius=radius, height=height, sections=32)
            model.apply_translation(-model.bounds.mean(0))
            axis = prim.GetAttribute("axis").Get()
            if axis in ("X", "Y"):
                model.apply_transform(trimesh.transformations.rotation_matrix(
                    np.pi / 2 if axis == "X" else -np.pi / 2, [0, 1, 0] if axis == "X" else [1, 0, 0]))
        return np.asarray(model.vertices), np.asarray(model.faces)
    raise ValueError(f"Unsupported USD collider {kind}: {prim.GetPath()}")


def _stamp(path):
    stat = path.stat()
    return path, stat.st_ino, stat.st_size, stat.st_mtime_ns


def build_grid(task, task_dir, *, scene_path=None):
    """Rasterize the initial USD stage, composing its authored layout when needed."""

    folder = Path(task_dir)
    if scene_path is not None:
        return _rasterize_stage(task, scene_path)

    if task.get("task_type") == "pointnav":
        return _rasterize_stage(task, folder / task["scene_path"])
    layout = folder / task["layout_file"]

    from env.scene_manager.task_scene import compose_scene, navigation_scene_path

    sid = task.get("scene") or task.get("scene_id")
    base = str(navigation_scene_path(sid))
    with TemporaryDirectory() as scratch:
        initial = compose_scene(base, json.loads(layout.read_bytes()), Path(scratch) / "initial", expected_scene_id=sid)
        return _rasterize_stage(task, initial)


def _rasterize_stage(task, scene_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    from env.scene_manager.scene_objects import check_scene_composition

    path = Path(scene_path).resolve(strict=True)
    stage = Usd.Stage.Open(str(path))
    check_scene_composition(stage.GetPseudoRoot(), path)
    # Use the same grid alignment as the published planner, even when a door moves.
    edges = stage.GetDefaultPrim().GetAttribute("navigation:gridBoundsXY").Get()
    edges = np.asarray(edges, dtype=float)
    if edges.shape != (4,) or not np.isfinite(edges).all() or np.any(edges[:2] >= edges[2:]):
        raise ValueError(f"Invalid navigation grid bounds in {path}")
    params = task.get("authoring_parameters", {})
    floor = float(task.get("floor_z", params.get("floor_z_m", 0)))
    margin = float(params.get("benchmark_parameters", {}).get("safety_margin", params.get("safety_margin", 0)))
    layers = sorted(Path(l.realPath) for l in stage.GetUsedLayers() if l.realPath)
    rel = stage.GetDefaultPrim().GetRelationship("navigation:stepOverColliders")
    step_over = frozenset(rel.GetTargets()) if rel else frozenset()
    key = (path, floor, margin, step_over, tuple(edges), tuple(map(_stamp, layers)))
    if key in _grids:
        _grids.move_to_end(key)
        return _grids[key]

    origin = edges[:2] - 2 * CELL
    shape = tuple(np.ceil((edges[2:] + 2 * CELL - origin) / CELL).astype(int)[::-1])
    support = np.zeros(shape, bool)
    blocked = np.zeros(shape, bool)
    ignored = np.zeros(shape, bool)
    xf = UsdGeom.XformCache()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        vertices, faces = _local_geometry(prim)
        mat = np.asarray(xf.GetLocalToWorldTransform(prim))
        vertices = vertices @ mat[:3, :3] + mat[3, :3]
        _fill(vertices[faces], support, ignored if prim.GetPath() in step_over else blocked, origin, CELL, floor, 1.4)
    free = support & ~blocked
    clearance = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * CELL
    result = free & (clearance >= RADIUS + margin), free, origin, CELL
    _grids[key] = result
    if len(_grids) > 8:
        _grids.popitem(last=False)
    return result
