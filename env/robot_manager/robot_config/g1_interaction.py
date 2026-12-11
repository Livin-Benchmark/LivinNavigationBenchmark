"""Opt-in G1 with articulated dexterous hands for interaction trials."""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from utils.path import ROOT_DIR


CONVERSION_VERSION = "g1-interaction-usd-v1"


def _publish_cache(staging, cache):
    if not cache.exists():
        staging.rename(cache)
        return
    # Linux RENAME_EXCHANGE swaps nonempty directories without hiding the live asset.
    renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    at_fdcwd, rename_exchange = -100, 2
    if renameat2(at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(cache), rename_exchange) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(cache))


def prepare_asset(urdf):
    """Cache a USD using the running Isaac Sim's own URDF importer API.

    Navigation already loads preconverted USD. Use the same loading path here,
    avoiding an IsaacLab converter call that requires a newer importer binding.
    """
    cache = ROOT_DIR / "Assets/robots/g1/interaction_v2"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with (cache.parent / "interaction_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asset = cache / "g1_interaction.usd"
        manifest = {"urdf_sha256": hashlib.sha256(Path(urdf).read_bytes()).hexdigest(),
                    "conversion_version": CONVERSION_VERSION}
        try:
            cached = json.loads((cache / "manifest.json").read_bytes())
        except (FileNotFoundError, ValueError):
            cached = None
        if asset.is_file() and cached == manifest:
            return asset
        with tempfile.TemporaryDirectory(prefix="g1-interaction-", dir=cache.parent) as temporary:
            staging = Path(temporary)
            _convert_asset(urdf, staging / asset.name)
            (staging / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            _publish_cache(staging, cache)
        return asset


def _convert_asset(urdf, converted):
    import omni.kit.app
    import omni.kit.commands
    from pxr import Usd, UsdPhysics

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.asset.importer.urdf", True)
    ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
    if not ok:
        raise RuntimeError("Cannot create native Isaac Sim URDF import configuration")
    config.set_merge_fixed_joints(True)
    config.set_replace_cylinders_with_capsules(True)
    config.set_import_inertia_tensor(True)
    config.set_fix_base(False)
    config.set_self_collision(True)
    config.set_density(0.0)
    config.set_distance_scale(1.0)
    config.set_default_drive_type(1)
    config.set_default_drive_strength(0.0)
    config.set_default_position_drive_damping(0.0)
    config.set_make_default_prim(True)
    config.set_create_physics_scene(False)
    ok, _ = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(urdf),
                                     import_config=config, dest_path=str(converted))
    if not ok or not converted.is_file():
        raise RuntimeError("Native Isaac Sim G1 URDF conversion failed")
    stage = Usd.Stage.Open(str(converted))
    joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 43 or not stage.GetDefaultPrim():
        raise RuntimeError(f"Expected a 43-joint G1 asset; found {len(joints)} joints")
    # Match IsaacLab's force-drive semantics. The native importer defaults
    # to acceleration drives, incompatible with the WBC torque gains.
    for joint in joints:
        drive = UsdPhysics.DriveAPI.Apply(joint, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
    stage.GetRootLayer().Save()


def get_robot_config():
    from isaaclab.actuators import ImplicitActuatorCfg
    import isaaclab.sim as sim_utils
    from .g1 import G1_CYLINDER_MODEL_12_DEX_CFG

    cfg = G1_CYLINDER_MODEL_12_DEX_CFG.copy()
    urdf = ROOT_DIR / "third_party/groot_wbc/decoupled_wbc/control/robot_model/model_data/g1/g1_29dof_with_hand.urdf"
    if not urdf.is_file():
        raise FileNotFoundError(f"Install GR00T-WBC assets first: {urdf}")
    cfg.spawn = sim_utils.UsdFileCfg(
        usd_path=str(prepare_asset(urdf)),
        activate_contact_sensors=cfg.spawn.activate_contact_sensors,
        rigid_props=cfg.spawn.rigid_props,
        articulation_props=cfg.spawn.articulation_props,
    )
    cfg.actuators["hands"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_hand_.*_joint"], stiffness=5.0, damping=0.2,
        effort_limit_sim=1.0, velocity_limit_sim=5.0,
    )
    return cfg
