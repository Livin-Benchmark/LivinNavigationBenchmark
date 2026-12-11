"""Bake current layout joint coordinates into a new USD layer; never alter sources."""

import json
import math
import os
from pathlib import Path

DEFAULT_SCENE_ROOT = Path(__file__).resolve().parents[2] / "Assets/scenes/navigation"


def _world(stage, path):
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError("Missing prim: " + path)
    return UsdGeom.XformCache().GetLocalToWorldTransform(prim)


def _set_world(stage, path, matrix):
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(matrix * parent.GetInverse())


def _frame(position, rotation):
    from pxr import Gf

    result = Gf.Matrix4d(1)
    result.SetRotate(Gf.Quatd(rotation))
    result.SetTranslateOnly(Gf.Vec3d(position))
    return result


def set_joint(stage, record, value, attachments):
    from pxr import Gf, UsdPhysics

    if not math.isfinite(value) or not record["limits"][0] - 1e-5 <= value <= record["limits"][1] + 1e-5:
        raise ValueError(f"Joint outside current limits: {record['id']}={value}")
    prim = stage.GetPrimAtPath(record["path"])
    joint = UsdPhysics.Joint(prim)
    f0 = _frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
    f1 = _frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
    axis = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[
        prim.GetAttribute("physics:axis").Get()
    ]
    motion = Gf.Matrix4d(1)
    if record["kind"] == "revolute":
        motion.SetRotate(Gf.Rotation(axis, value))
    elif record["kind"] == "prismatic":
        motion.SetTranslate(axis * value)
    else:
        raise ValueError("Unsupported joint kind")
    old = _world(stage, record["body1"])
    desired = f1.GetInverse() * motion * f0 * _world(stage, record["body0"])
    # Fixed attachment trees follow their moved body, including nested decorations.
    pending, moved = [record["body1"]], {record["body1"]}
    while pending:
        parent = pending.pop()
        for row in attachments:
            if row["body0"] == parent and row["body1"] not in moved:
                moved.add(row["body1"])
                pending.append(row["body1"])
    transforms = {path: _world(stage, path) for path in moved}
    for path, transform in transforms.items():
        _set_world(stage, path, transform * old.GetInverse() * desired)
    drive_name = "angular" if record["kind"] == "revolute" else "linear"
    drive = UsdPhysics.DriveAPI(prim, drive_name)
    if drive:
        drive.CreateTargetPositionAttr(value)
    state_position = prim.GetAttribute(f"state:{drive_name}:physics:position")
    if state_position:
        state_position.Set(value)
    state_velocity = prim.GetAttribute(f"state:{drive_name}:physics:velocity")
    if state_velocity:
        state_velocity.Set(0.0)
    # Independent post-write constraint-frame check, covering both joint types.
    actual = f1 * _world(stage, record["body1"]) * (f0 * _world(stage, record["body0"])).GetInverse()
    error = max(abs(actual[i][j] - motion[i][j]) for i in range(4) for j in range(4))
    if error > 1e-5:
        raise ValueError(f"Joint pose verification failed: {record['id']}: {error}")
    return dict(id=record["id"], path=record["path"], position=value, kind=record["kind"], frame_error=error)


def validate_layout_fields(layout):
    for field in ("task_object_edits", "object_pose_overrides", "joint_overrides", "final_removed_bodies"):
        if layout.get(field):
            raise ValueError("Unsupported nonempty layout field: " + field)
    if any(any(v) for v in layout.get("saved_object_translations", {}).values()):
        raise ValueError("Saved translations require explicit runtime mapping")


def _fixed_attachments(stage):
    from pxr import UsdPhysics

    attachments = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if parent and child and joint.GetJointEnabledAttr().Get() is not False:
                attachments.append(dict(body0=str(parent[0]), body1=str(child[0])))
    return attachments


def _joint_record(stage, root, oid, name):
    from pxr import Sdf, UsdPhysics

    path = Sdf.Path(root).AppendChild("Joints").AppendChild(name)
    prim = stage.GetPrimAtPath(path)
    if prim and prim.IsA(UsdPhysics.RevoluteJoint):
        kind, joint = "revolute", UsdPhysics.RevoluteJoint(prim)
    elif prim and prim.IsA(UsdPhysics.PrismaticJoint):
        kind, joint = "prismatic", UsdPhysics.PrismaticJoint(prim)
    else:
        raise ValueError(f"Missing movable joint: {path}")
    parent, leaf = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
    if len(parent) != 1 or len(leaf) != 1:
        raise ValueError(f"Expected two bound rigid bodies for {path}")
    return dict(id=f"{oid}__{name}", path=str(path), kind=kind,
                limits=[joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()],
                body0=str(parent[0]), body1=str(leaf[0]))


def step_over_paths(overrides, stage, roots):
    """Resolve the named planning parts to their collider paths."""
    from pxr import Sdf

    result = {}
    for row in overrides:
        for name in row.get("step_over_parts", []):
            oid = row["id"]
            if not isinstance(name, str) or not Sdf.Path.IsValidIdentifier(name):
                raise ValueError(f"Invalid step-over part name for {oid}: {name!r}")
            root = stage.GetPrimAtPath(roots[oid])
            rel = root.GetRelationship(f"navigation:parts:{name}")
            targets = rel.GetTargets() if rel else []
            if not targets:
                raise ValueError(f"Missing step-over part {name!r} on {oid}")
            result.setdefault(oid, set()).update(map(str, targets))
    return result


def compose_scene(source, layout, directory, *, expected_scene_id=None):
    validate_layout_fields(layout)
    return _compose_scene(source, layout, directory, expected_scene_id=expected_scene_id)


def _compose_scene(source, layout, directory, *, expected_scene_id):
    from pxr import Usd, UsdGeom, UsdPhysics

    source, directory = Path(source).resolve(), Path(directory).resolve()
    from env.scene_manager.scene_objects import scene_objects
    source_stage = Usd.Stage.Open(str(source))
    if (
        not source_stage
        or not math.isclose(UsdGeom.GetStageMetersPerUnit(source_stage), 1.0)
        or UsdGeom.GetStageUpAxis(source_stage) != "Z"
    ):
        raise ValueError("Current runtime requires meter units and Z-up source scenes")
    directory.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(directory / "scene.usda"))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source, directory)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    # Stage metadata is not inherited from sublayers; validate source then author it.
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    source_stats = {
        Path(layer.realPath): (Path(layer.realPath).stat().st_size, Path(layer.realPath).stat().st_mtime_ns)
        for layer in stage.GetUsedLayers()
        if layer.realPath and Path(layer.realPath) != directory / "scene.usda"
    }
    applied = []
    annotations = []
    overrides = layout.get("object_overrides", [])
    attachments = _fixed_attachments(stage) if any(o.get("joints") for o in overrides) else []
    roots = {name: str(prim.GetPath()) for name, prim in scene_objects(stage.GetDefaultPrim()).items()}
    step_over = step_over_paths(overrides, stage, roots)
    for override in overrides:
        if set(override) - {"id", "translation_xyz_m", "yaw_degrees", "joints", "step_over_parts"}:
            raise ValueError("Unsupported layout override fields")
        if any(override.get("translation_xyz_m", [])) or override.get("yaw_degrees", 0):
            raise ValueError("Object transforms require explicit runtime mapping")
        for name, value in override.get("joints", {}).items():
            record = _joint_record(stage, roots[override["id"]], override["id"], name)
            applied.append(set_joint(stage, record, value, attachments))
        if override.get("step_over_parts"):
            annotations.append(
                dict(
                    id=override["id"],
                    parts=override.get("step_over_parts", []),
                    collider_paths=sorted(step_over[override["id"]]),
                    meaning="planning_step_over_annotation; physical_collisions_preserved",
                )
            )
    from env.contact_manager.ground import native_floor_colliders

    for oid, paths in step_over.items():
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.GetPath().HasPrefix(roots[oid]):
                raise ValueError(f"Invalid step-over collider: {path}")
    if step_over:
        paths = sorted({p for paths in step_over.values() for p in paths})
        stage.GetDefaultPrim().CreateRelationship("navigation:stepOverColliders").SetTargets(paths)
    native_floor_colliders(stage, expected_scene_id=expected_scene_id)
    stage.GetRootLayer().Save()
    report = dict(
        source_scene=str(source),
        joints_applied=applied,
        planning_annotations=annotations,
        source_layers_checked=len(source_stats),
        physics_verified=False,
    )
    if any((p.stat().st_size, p.stat().st_mtime_ns) != state for p, state in source_stats.items()):
        raise RuntimeError("Source layers changed during conversion")
    (directory / "composition.json").write_text(json.dumps(report, indent=2) + "\n")
    return directory / "scene.usda"


def asset_file(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a scene or lighting file: {path}")
    return path


def navigation_scene_path(scene_id):
    if not isinstance(scene_id, str) or not scene_id or Path(scene_id).name != scene_id or scene_id in (".", ".."):
        raise ValueError("Invalid scene ID")
    root = Path(os.environ.get("LIVIN_SCENE_ROOT", DEFAULT_SCENE_ROOT))
    return asset_file(root / scene_id / "scene.usdc")


def episode_scene_assets(task, selection):
    """Resolve lighting beside the source scene before applying the task layout."""
    scene = asset_file(task["scene_path"]) if "scene_path" in task else navigation_scene_path(task["scene"])
    lighting = scene.parent / "lighting.usda"
    assets = dict(scene_path=str(scene), lighting_path=str(lighting) if lighting.is_file() else None)
    layout_file = selection.get("layout_file")
    if layout_file is None:
        return assets, None
    layout = json.loads(Path(layout_file).read_bytes())
    validate_layout_fields(layout)
    return assets, layout


def apply_episode_layout(assets, layout, output, *, scene_id=None):
    """Compose the task layout beside the episode result."""
    if layout is None:
        return
    base_scene = assets["scene_path"]
    composed = _compose_scene(base_scene, layout, output / "task_scene", expected_scene_id=scene_id)
    assets.update(scene_path=str(composed), base_scene_path=base_scene, task_layout_applied=True)
