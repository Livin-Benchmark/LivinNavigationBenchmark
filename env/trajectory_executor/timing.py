"""Fixed navigation physics clock and native policy scheduling."""

import math

PHYSICS_DT = 1.0 / 200


def physics_steps_per_control(control_dt):
    if isinstance(control_dt, bool) or not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError("Policy control period must be finite and positive")
    ratio = control_dt / PHYSICS_DT
    substeps = round(ratio)
    if substeps <= 0 or not math.isclose(ratio, substeps):
        raise ValueError("Native policy period must contain whole 200 Hz physics steps")
    return substeps


def resolve_segment_timeout(speeds):
    """Resolve the optional pair of planning speeds (m/s, rad/s)."""
    if speeds is None:
        return None
    if len(speeds) == 0:
        return [0.2, 0.3]
    if len(speeds) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in speeds):
        raise ValueError("--segment-timeout takes either no values or two positive finite speeds (m/s, rad/s)")
    return list(speeds)
