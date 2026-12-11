"""Simulation-free deployment requirements supplied by each policy adapter."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RootReferenceRequirements:
    """Model-owned sampling schedule and pelvis height for planar references."""

    offsets_seconds: tuple[float, ...]
    height_above_floor: float

    def __post_init__(self):
        offsets = tuple(self.offsets_seconds)
        if (not offsets or offsets[0] != 0
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in offsets)
                or any(a >= b for a, b in zip(offsets, offsets[1:]))
                or type(self.height_above_floor) not in (int, float)
                or not math.isfinite(self.height_above_floor) or self.height_above_floor <= 0):
            raise ValueError("Invalid root reference sampling offsets or height")
        object.__setattr__(self, "offsets_seconds", offsets)


@dataclass(frozen=True)
class PolicyDescription:
    command_space: str
    robots: tuple[str, ...]
    joint_names: tuple[str, ...]
    control_dt: float
    robot_parameters: dict
    command_bounds: object = None
    body_names: tuple[str, ...] = ()
    scene_inputs: tuple[str, ...] = ()
    root_reference: RootReferenceRequirements | None = None
