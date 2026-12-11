"""Read the native CAT deployment resources without importing its training stack."""

from functools import cache
import importlib.util
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from utils.path import resolve_local_file, resolve_path

SITES = ("head", "imu_in_pelvis", "imu_in_torso", "left_foot", "right_foot",
         "left_palm", "right_palm", "left_knee", "right_knee", "left_shoulder", "right_shoulder")
DEPLOYMENT = "deploy/gx_loco_deploy/policies/g1_cat"
ROBOT_XML = "data/assets/unitree_g1/g1_mjx_feetonly_torque.xml"


def ground_filter_height(config):
    """Native hardware point-cloud ground rejection, relative to floor_z."""
    value = config.get("ground_filter_height", 0.10)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("CAT ground_filter_height must be finite and nonnegative")
    return float(value)


def source_path(config):
    path = resolve_path(config.get("source", "third_party/cat"))
    if not (path / DEPLOYMENT).is_dir():
        raise FileNotFoundError(f"Missing CAT deployment source: {path}")
    return path


@cache
def _module(path):
    spec = importlib.util.spec_from_file_location("livin_cat_" + Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_module(config, name):
    return _module(str(source_path(config) / DEPLOYMENT / (name + ".py")))


def load_deployment(config):
    ground_filter_height(config)
    path = resolve_local_file(config.get("deploy_config", "checkpoints/cat/config.json"))
    with path.open(encoding="utf-8") as stream:
        deployment = json.load(stream)["env_config"]
    dt = deployment.get("ctrl_dt")
    scale = deployment.get("action_scale")
    if type(dt) not in (float, int) or not math.isclose(dt, 0.02):
        raise ValueError("Released CAT generalist requires 50 Hz control")
    if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid native CAT action scale")
    if (deployment.get("num_obs"), deployment.get("num_act"), deployment.get("action_repeat")) != (162, 12, 1):
        raise ValueError("Expected CAT generalist 162-observation, 12-action deployment")
    return deployment


def robot_parameters(config):
    constants = native_module(config, "constants")
    result = {}
    for name, values in (("joint_pos", constants.DEFAULT_QPOS), ("stiffness", constants.KPs), ("damping", constants.KDs)):
        values = np.asarray(values, dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid CAT {name}")
        result[name] = dict(zip(JOINT_NAMES, values.tolist()))
    # Native torque limits and rotor inertias differ from the shared G1 asset,
    # particularly at the hip pitch joints. Keep this mapping simulator-free.
    xml = ET.parse(source_path(config) / ROBOT_XML).getroot()
    armatures = {}
    torques = np.asarray(constants.TORQUE_LIMIT, dtype=float)
    if torques.shape != (29,) or not np.isfinite(torques).all() or np.any(torques <= 0):
        raise ValueError("Invalid CAT torque limits")
    limits = dict(zip(JOINT_NAMES, torques.tolist()))
    for joint in xml.findall(".//worldbody//joint"):
        name = joint.get("name")
        if name not in JOINT_NAMES:
            continue
        native_default = xml.find(f".//default[@class='{joint.get('class')}']/joint")
        if native_default is None:
            raise ValueError(f"CAT joint is missing its native drive class: {name}")
        armature = float(joint.get("armature", native_default.get("armature", "nan")))
        bounds = np.fromstring(native_default.get("actuatorfrcrange", ""), sep=" ")
        if not math.isfinite(armature) or armature < 0:
            raise ValueError(f"Invalid CAT armature: {name}")
        if bounds.shape != (2,) or not np.allclose(bounds, [-limits[name], limits[name]]):
            raise ValueError(f"CAT torque constants disagree with its XML: {name}")
        armatures[name] = armature
    if set(armatures) != set(JOINT_NAMES):
        raise ValueError("CAT XML is missing body joint drive declarations")
    result["armature"] = armatures
    result["effort_limit"] = limits
    return result


def body_sites(config):
    path = source_path(config) / ROBOT_XML
    root = ET.parse(path).getroot()
    sites = {}
    for body in root.iter("body"):
        for site in body.findall("site"):
            name = site.get("name")
            if name in SITES:
                offset = np.fromstring(site.get("pos", "0 0 0"), sep=" ")
                if offset.shape != (3,) or not np.isfinite(offset).all():
                    raise ValueError(f"Invalid CAT site offset: {name}")
                sites[name] = (body.get("name"), offset)
    if set(sites) != set(SITES):
        raise ValueError("CAT robot XML is missing observation sites")
    return [sites[name] for name in SITES]
