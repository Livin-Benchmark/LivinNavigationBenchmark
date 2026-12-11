"""Resolve walkable colliders in their composed namespace."""

WALKABLE_FLOOR_MAT_CATEGORIES = frozenset({"rug", "mat"})
FLOOR_MAT_MIN_Z_RANGE = (-0.08, 0.05)
FLOOR_MAT_MAX_Z_RANGE = (-0.08, 0.08)


def _is_static_collider(prim):
    from pxr import UsdPhysics

    while prim:
        body = UsdPhysics.RigidBodyAPI(prim)
        if body and body.GetRigidBodyEnabledAttr().Get():
            return False
        prim = prim.GetParent()
    return True


def native_floor_colliders(stage, *, root_path="/World", expected_scene_id=None, floor_z: float = 0.0):
    from pxr import Usd, UsdGeom, UsdPhysics

    architecture = stage.GetPrimAtPath(root_path.rstrip("/") + "/Architecture")
    native_id = architecture.GetCustomDataByKey("nativeSurfaceSceneId") if architecture else None
    if not architecture or (native_id is None and not architecture.HasAPI(Usd.CollectionAPI, "Floors")):
        raise ValueError("Scene lacks native Floor/Collision architecture")
    if expected_scene_id is not None and native_id is not None and native_id != expected_scene_id:
        raise ValueError("Native architecture scene identity mismatch")

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    paths = []
    for owner in architecture.GetFilteredChildren(Usd.TraverseInstanceProxies()):
        branch = stage.GetPrimAtPath(owner.GetPath().AppendPath("Bodies/base/Floor/Collision"))
        if not branch or not branch.IsActive():
            continue
        for prim in Usd.PrimRange(branch, Usd.TraverseInstanceProxies()):
            collider = UsdPhysics.CollisionAPI(prim)
            if not collider or not collider.GetCollisionEnabledAttr().Get() or not _is_static_collider(prim):
                continue
            max_z = cache.ComputeWorldBound(prim).ComputeAlignedRange().GetMax()[2]
            if floor_z - 0.08 <= max_z <= floor_z + 0.12:
                paths.append(str(prim.GetPath()))
    if not paths:
        raise ValueError("No enabled native floor colliders")
    return sorted(paths)



def walkable_floor_mat_colliders(stage, objects, object_categories, floor_z: float = 0.0):
    candidates = [
        owner
        for oid, owner in objects.items()
        if (object_categories.get(oid) or "").lower() in WALKABLE_FLOOR_MAT_CATEGORIES
    ]
    if not candidates:
        return []
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    paths = set()
    for owner in candidates:
        if not isinstance(owner, Usd.Prim):
            owner = stage.GetPrimAtPath(owner)
        if not owner or not owner.IsActive():
            continue
        for prim in Usd.PrimRange(owner, Usd.TraverseInstanceProxies()):
            collider = UsdPhysics.CollisionAPI(prim)
            if not prim.IsActive() or not collider or not collider.GetCollisionEnabledAttr().Get():
                continue
            if not _is_static_collider(prim):
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if (floor_z + FLOOR_MAT_MIN_Z_RANGE[0] <= bounds.GetMin()[2] <= floor_z + FLOOR_MAT_MIN_Z_RANGE[1]
                    and floor_z + FLOOR_MAT_MAX_Z_RANGE[0] <= bounds.GetMax()[2] <= floor_z + FLOOR_MAT_MAX_Z_RANGE[1]):
                paths.add(str(prim.GetPath()))
    return sorted(paths)


def scene_ground_entry(scene_path, scene_id, floor_z: float = 0.0):
    from pxr import Usd

    mask = Usd.StagePopulationMask(["/World/Architecture"])
    stage = Usd.Stage.OpenMasked(str(scene_path), mask)
    paths = native_floor_colliders(stage, root_path="/World", expected_scene_id=scene_id, floor_z=floor_z)
    return dict(
        scene_asset=dict(id=scene_id, version="current_authoring_v1"),
        ground_colliders=paths,
        validation="native_floor_geometry",
    )
