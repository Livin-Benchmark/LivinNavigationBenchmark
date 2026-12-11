"""Sparse deployment overrides applied after asset defaults resolve, before reset."""

from collections.abc import Mapping
import math
from numbers import Real

FIELDS = ("joint_pos", "stiffness", "damping", "armature", "effort_limit", "velocity_limit")


def validate_actuation(parameters, joint_names):
    """Return an independent, JSON-safe mapping with exact joint names only."""
    if parameters is None:
        return {}
    if not isinstance(parameters, Mapping):
        raise ValueError("Policy robot parameters must be a mapping")
    unknown = set(parameters) - set(FIELDS)
    if unknown:
        raise ValueError(f"Unsupported policy robot parameters: {sorted(unknown, key=str)}")
    result = {}
    for field, values in parameters.items():
        if not isinstance(values, Mapping):
            raise ValueError(f"Policy {field} must map exact joint names to values")
        unknown = set(values) - set(joint_names)
        if unknown:
            raise ValueError(f"Unknown policy {field} joints: {sorted(unknown, key=str)}")
        result[field] = {}
        for name, value in values.items():
            if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                    or (field != "joint_pos" and value < 0)
                    or (field in ("effort_limit", "velocity_limit") and value == 0)):
                raise ValueError(f"Invalid policy {field} for joint {name}: {value!r}")
            result[field][name] = float(value)
    return result


def apply_actuation(robot, parameters):
    """Update named defaults/drives before policy initialization or warmup.

    Scalar, regex and USD defaults have already been resolved by Isaac Lab.
    Drive overrides target implicit actuators (used by navigation robots).
    Explicit models can cache additional motor parameters: reject these rather
    than partially updating their model.
    """
    parameters = validate_actuation(parameters, robot.joint_names)
    drive_names = {name for field, values in parameters.items() if field != "joint_pos" for name in values}
    owners = {}
    for name in drive_names:
        matches = [(actuator, actuator.joint_names.index(name)) for actuator in robot.actuators.values()
                   if name in actuator.joint_names]
        if len(matches) != 1:
            raise ValueError(f"Deployment joint {name} must match exactly one robot actuator")
        actuator, index = matches[0]
        if not actuator.is_implicit_model:
            raise ValueError(f"Deployment drive overrides require an implicit actuator: {name}")
        owners[name] = actuator, index
    # Validate the whole request before mutating buffers or simulator values.
    if not any(parameters.values()):
        return
    import torch

    for field, values in parameters.items():
        if not values:
            continue
        names = list(values)
        ids = [robot.joint_names.index(name) for name in names]
        tensor = torch.tensor(list(values.values()), device=robot.device,
                              dtype=robot.data.default_joint_pos.dtype)[None, :]
        if field == "joint_pos":
            robot.data.default_joint_pos[:, ids] = tensor
            continue
        for index, name in enumerate(names):
            actuator, local_id = owners[name]
            getattr(actuator, field)[:, local_id] = tensor[0, index]
            if field in ("effort_limit", "velocity_limit"):
                getattr(actuator, field + "_sim")[:, local_id] = tensor[0, index]
        getattr(robot, f"write_joint_{field}_to_sim")(tensor, joint_ids=ids)


def resolved_actuation(robot):
    """Read effective simulator values, including untouched defaults, for audit."""
    def named(values):
        return dict(zip(robot.joint_names, values[0].tolist()))

    view = robot.root_physx_view
    getters = dict(stiffness="get_dof_stiffnesses", damping="get_dof_dampings",
                   armature="get_dof_armatures", effort_limit="get_dof_max_forces",
                   velocity_limit="get_dof_max_velocities")
    result = {key: named(getattr(view, getter)()) for key, getter in getters.items()}
    result["joint_pos"] = named(robot.data.default_joint_pos)
    return result
