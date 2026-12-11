"""Deployment configuration from the unmodified GR00T Decoupled WBC source."""

from collections.abc import Mapping
from pathlib import Path
import sys

import numpy as np
import yaml

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from utils.path import resolve_local_file, resolve_path

POLICY_CONFIG = "decoupled_wbc/sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml"
ROBOT_CONFIG = "decoupled_wbc/control/main/teleop/configs/g1_29dof_gear_wbc.yaml"


def source_path(config):
    source = resolve_path(config.get("source", "third_party/groot_wbc"))
    if not (source / "decoupled_wbc").is_dir():
        raise FileNotFoundError(f"Missing GR00T Decoupled WBC source: {source}")
    return source


def import_source(config):
    source = source_path(config)
    loaded = sys.modules.get("decoupled_wbc")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Another GR00T source is already loaded in this process")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def load_mapping(config, key, relative):
    path = resolve_local_file(config.get(key, str(source_path(config) / relative)))
    with path.open(encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, Mapping):
        raise ValueError(f"{path}: expected a deployment mapping")
    return result


def load_policy_config(config):
    deployment = load_mapping(config, "policy_config", POLICY_CONFIG)
    dt, decimation = deployment.get("simulation_dt"), deployment.get("control_decimation")
    if (
        type(dt) not in (int, float)
        or not np.isfinite(dt)
        or dt <= 0
        or type(decimation) is not int
        or decimation <= 0
    ):
        raise ValueError("Invalid native GR00T control timing")
    if deployment.get("num_actions") != 15 or deployment.get("num_obs") != 86 * deployment.get("obs_history_len", 0):
        raise ValueError("Expected GR00T 15-action policy with 86-value observation frames")
    return deployment


def robot_parameters(config, deployment=None):
    import_source(config)
    from decoupled_wbc.control.robot_model.supplemental_info.g1.g1_supplemental_info import G1SupplementalInfo

    supplemental = G1SupplementalInfo()
    if supplemental.body_actuated_joints != JOINT_NAMES:
        raise ValueError("Unsupported GR00T body joint order")
    if deployment is None:
        deployment = load_policy_config(config)
    drives = load_mapping(config, "robot_config", ROBOT_CONFIG)
    default = np.zeros(29)
    lower = np.asarray(deployment["default_angles"], dtype=float)
    if lower.shape != (15,) or not np.isfinite(lower).all():
        raise ValueError("Invalid GR00T lower-body default pose")
    default[:15] = lower
    for joint, sides in supplemental.default_joint_q.items():
        for side, value in sides.items():
            default[JOINT_NAMES.index(f"{side}_{joint}_joint")] = value
    arm_pose = config.get("arm_joint_pos", {})
    if not isinstance(arm_pose, Mapping) or set(arm_pose) - set(JOINT_NAMES[15:]):
        raise ValueError("GR00T arm_joint_pos must map arm joint names to positions in radians")
    for name, value in arm_pose.items():
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"Invalid GR00T arm position: {name}")
        default[JOINT_NAMES.index(name)] = value
    parameters = {"joint_pos": dict(zip(JOINT_NAMES, default.tolist()))}
    for name, key in (("stiffness", "MOTOR_KP"), ("damping", "MOTOR_KD")):
        values = np.asarray(drives[key], dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid GR00T {key}")
        parameters[name] = dict(zip(JOINT_NAMES, values.tolist()))
    return parameters
