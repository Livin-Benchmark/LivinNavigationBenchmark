"""G1 locomotion preset from amazon-far/holosoma, Apache-2.0.

Source revision: b739a6cb7b1f8b9918669f8f776edb1855bfda1a.
See holosoma_inference/config/config_values/{robot,observation,task}.py.
Only the released 100-observation, 29-action locomotion exports are supported.
"""

import hashlib
import json
import re

import numpy as np

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from utils.path import resolve_local_file

CONTROL_DT = 0.02
SOURCE_REVISION = "b739a6cb7b1f8b9918669f8f776edb1855bfda1a"
GAIT_PERIOD = 1.0
ACTION_SCALE = 0.25
DEFAULT_POSITION = (
    [-0.312, 0.0, 0.0, 0.669, -0.363, 0.0] * 2
    + [0.0] * 3
    + [0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0]
    + [0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0]
)
# Native inference sorts observation term names alphabetically before flattening.
OBSERVATION_SCALES = {
    "actions": 1.0, "base_ang_vel": 0.25, "command_ang_vel": 1.0,
    "command_lin_vel": 1.0, "cos_phase": 1.0, "dof_pos": 1.0,
    "dof_vel": 0.05, "projected_gravity": 1.0, "sin_phase": 1.0,
}


def load_deployment(config):
    """Read installation-time metadata without opening the ONNX weights."""
    path = resolve_local_file(config["model"])
    deployment = json.loads(resolve_local_file(config["deploy_config"]).read_text())
    if (deployment.get("schema_version") != 1 or deployment.get("source_revision") != SOURCE_REVISION
            or deployment.get("control_dt") != CONTROL_DT or deployment.get("model") != path.name):
        raise ValueError("Unsupported Holosoma deployment metadata; rerun scripts/install_holosoma.py")
    digest = deployment.get("model_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Holosoma deployment metadata requires a model SHA-256")
    metadata = deployment["onnx_metadata"]
    if metadata.get("dof_names") != JOINT_NAMES:
        raise ValueError("Holosoma checkpoint must use the native G1 29-joint SDK order")
    parameters = {"joint_pos": dict(zip(JOINT_NAMES, DEFAULT_POSITION))}
    for source, target in (("kp", "stiffness"), ("kd", "damping")):
        values = np.asarray(metadata.get(source), dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid Holosoma checkpoint {source}")
        parameters[target] = dict(zip(JOINT_NAMES, values.tolist()))
    ranges = metadata["command_ranges"]
    bounds = np.asarray([ranges[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")], dtype=float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Invalid Holosoma velocity command ranges")
    return dict(model_path=path, joint_names=tuple(JOINT_NAMES), robot_parameters=parameters,
                command_bounds=bounds, model_sha256=digest, onnx_metadata=metadata)


def verify_checkpoint(deployment, session):
    """Reject stale or edited sidecars before the first policy command."""
    with deployment["model_path"].open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != deployment["model_sha256"]:
        raise ValueError("Holosoma checkpoint SHA-256 differs from its deployment metadata")
    metadata = {key: json.loads(value) for key, value in session.get_modelmeta().custom_metadata_map.items()}
    if metadata != deployment["onnx_metadata"]:
        raise ValueError("Holosoma checkpoint metadata differs from its deployment sidecar")
