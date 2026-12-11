"""Read released Unitree RL Lab deployment contracts in SDK joint order."""

from collections.abc import Mapping

import numpy as np
import yaml

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from utils.path import resolve_local_file


def load_deployment(config):
    if config.get("name", "unitree_lab") != "unitree_lab":
        raise ValueError("This adapter supports the Unitree RL Lab deployment only")
    path = resolve_local_file(config["deploy_config"])
    with path.open(encoding="utf-8") as stream:
        deployment = yaml.safe_load(stream)
    if not isinstance(deployment, Mapping):
        raise ValueError(f"{path}: expected a deployment mapping")
    order = deployment.get("joint_ids_map")
    if (not isinstance(order, list) or any(type(index) is not int for index in order)
            or sorted(order) != list(range(len(JOINT_NAMES)))):
        raise ValueError(f"{path}: joint_ids_map must be a permutation of the 29 G1 joints")
    for name in ("stiffness", "damping", "default_joint_pos"):
        values = np.asarray(deployment.get(name), dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid {name}")
        if name != "default_joint_pos" and np.any(values < 0):
            raise ValueError(f"{path}: {name} must be nonnegative")
    duration = deployment.get("step_dt")
    if type(duration) not in (int, float) or not np.isfinite(duration) or duration <= 0:
        raise ValueError(f"{path}: step_dt must be finite and positive")
    return deployment


def robot_parameters(config, *, deployment=None):
    """Combine released deployment gains/pose with the native G1 motor profile."""
    if deployment is None:
        deployment = load_deployment(config)
    order = deployment["joint_ids_map"]
    # Deployment drive gains use SDK order; default/action arrays use policy order.
    default = dict(zip((JOINT_NAMES[index] for index in order), deployment["default_joint_pos"]))
    return {
        **native_motor_parameters(),
        "joint_pos": default,
        "stiffness": dict(zip(JOINT_NAMES, deployment["stiffness"])),
        "damping": dict(zip(JOINT_NAMES, deployment["damping"])),
    }


def native_motor_parameters():
    """UNITREE_G1_29DOF_CFG, unitree_rl_lab 4960b847, assets/robots/unitree.py.

    These are the native Isaac asset's motor limits and rotor inertias. They are
    distinct from rigid-body inertia and from the released deployment PD gains.
    """
    parameters = {key: {} for key in ("armature", "effort_limit", "velocity_limit")}
    for joint in JOINT_NAMES:
        if "hip_pitch" in joint or "hip_yaw" in joint or joint == "waist_yaw_joint":
            effort, velocity = 88.0, 32.0
        elif "hip_roll" in joint or "knee" in joint:
            effort, velocity = 139.0, 20.0
        elif "wrist_pitch" in joint or "wrist_yaw" in joint:
            effort, velocity = 5.0, 22.0
        else:
            effort, velocity = 25.0, 37.0
        parameters["armature"][joint] = 0.01
        parameters["effort_limit"][joint] = effort
        parameters["velocity_limit"][joint] = velocity
    return parameters
