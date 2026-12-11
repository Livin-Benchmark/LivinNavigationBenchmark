"""Read pinned ScaleBFM metadata and native actuator settings without Isaac or Torch."""

import ast
import hashlib
import json
import math
import operator
import re

import numpy as np
import yaml

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from env.trajectory_executor.policies.contract import RootReferenceRequirements
from env.trajectory_executor.policies.scalebfm.manifest import (
    CHECKPOINT_FILES,
    EXPORT,
    ROBOT,
    SOURCE_FILES,
    TIMING,
    XML,
)
from utils.path import resolve_local_file, resolve_path


def verified_file(path, digest):
    path = resolve_local_file(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"ScaleBFM resource differs from the pinned release: {path}")
    return path


def _expression(node, constants):
    """Evaluate only literals/arithmetic from the pinned actuator declarations."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_expression(value, constants) for value in node.elts]
    if isinstance(node, ast.Dict):
        return {_expression(key, constants): _expression(value, constants)
                for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_expression(node.operand, constants)
    if isinstance(node, ast.BinOp):
        operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                      ast.Div: operator.truediv, ast.Pow: operator.pow}
        if type(node.op) in operations:
            return operations[type(node.op)](_expression(node.left, constants), _expression(node.right, constants))
    raise ValueError("Unsupported ScaleBFM actuator configuration expression")


def native_parameters(path, names, metadata):
    tree = ast.parse(path.read_text())
    constants = {}
    definition = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "G1_29DOF_CYLINDER_CFG":
                definition = node.value
                break
            constants[node.targets[0].id] = _expression(node.value, constants)
    if not isinstance(definition, ast.Call):
        raise ValueError("Missing native ScaleBFM robot configuration")
    keywords = {item.arg: item.value for item in definition.keywords}
    groups = keywords["actuators"]
    parameters = {key: {} for key in ("stiffness", "damping", "armature", "effort_limit", "velocity_limit")}
    for group in groups.values:
        values = {item.arg: _expression(item.value, constants) for item in group.keywords}
        selected = [name for name in names if any(re.fullmatch(pattern, name) for pattern in values["joint_names_expr"])]
        for target, source in (("stiffness", "stiffness"), ("damping", "damping"), ("armature", "armature"),
                               ("effort_limit", "effort_limit_sim"), ("velocity_limit", "velocity_limit_sim")):
            value = values[source]
            for name in selected:
                matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)] if isinstance(value, dict) else [value]
                if len(matches) != 1 or name in parameters[target]:
                    raise ValueError(f"Ambiguous native ScaleBFM parameter: {target}/{name}")
                parameters[target][name] = float(matches[0])
    for field, values in parameters.items():
        if set(values) != set(names):
            raise ValueError(f"Incomplete ScaleBFM {field}")
    for field in ("stiffness", "damping"):
        np.testing.assert_allclose([parameters[field][name] for name in names], metadata[field], rtol=1e-5)
    np.testing.assert_allclose([parameters["effort_limit"][name] for name in names], metadata["torque_limit"], rtol=1e-5)
    parameters["joint_pos"] = dict(zip(names, metadata["default_dof_pos"]))
    initial = {item.arg: item.value for item in keywords["init_state"].keywords}
    height = float(_expression(initial["pos"], constants)[2])
    return parameters, height


def load_deployment(config):
    source = resolve_path(config.get("source", "third_party/scalebfm"))
    paths = {name: verified_file(source / name, SOURCE_FILES[name]) for name in (EXPORT, XML, ROBOT, TIMING)}
    metadata_path = verified_file(config.get("metadata", "checkpoints/scalebfm/metadata.json"),
                                  CHECKPOINT_FILES["metadata.json"])
    metadata = json.loads(metadata_path.read_text())
    names = metadata["joint_names"]
    if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
        raise ValueError("ScaleBFM requires its released G1 29-joint ordering")
    for key in ("default_dof_pos", "action_scale", "stiffness", "damping", "torque_limit"):
        values = np.asarray(metadata[key], dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid ScaleBFM metadata: {key}")
    timing = yaml.safe_load(paths[TIMING].read_text())["config"]
    control_dt = float(timing["low_dt"]) * int(timing["decimation"])
    if not math.isclose(control_dt, .02):
        raise ValueError("Released ScaleBFM checkpoint requires 50 Hz control")
    parameters, native_height = native_parameters(paths[ROBOT], names, metadata)
    height = config.get("root_height", native_height)
    root_reference = RootReferenceRequirements(tuple(index * control_dt for index in metadata["future_idx"]), height)
    # Description may verify existence but never deserializes or reads model weights.
    model = resolve_local_file(config.get("model", "checkpoints/scalebfm/model_22200.pt"))
    modes = resolve_local_file(config.get("mode_table", "checkpoints/scalebfm/mode_table.pt"))
    return dict(source=source, export_path=paths[EXPORT], xml_path=paths[XML], metadata=metadata,
                model=model, mode_table=modes, joint_names=tuple(names), control_dt=control_dt,
                native_physics_dt=float(timing["low_dt"]), robot_parameters=parameters,
                root_reference=root_reference)
