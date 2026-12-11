"""Commands exchanged between a path follower and its robot policy."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PointGoal:
    xy: tuple[float, float]
    active: bool = True

    def __post_init__(self):
        if len(self.xy) != 2 or not all(math.isfinite(v) for v in self.xy) or type(self.active) is not bool:
            raise ValueError("Point goal requires finite world XY and a boolean active flag")

    def record(self):
        return dict(type="point_goal", frame="world", xy=list(self.xy), active=self.active)


@dataclass(frozen=True)
class RootPoseWindow:
    """World pelvis poses at offsets from the current policy command time.

    Positions are meters; unit quaternions use wxyz order. Offsets are seconds,
    include the current reference pose at zero, and increase strictly.
    """

    offsets_seconds: tuple[float, ...]
    positions: tuple[tuple[float, float, float], ...]
    quaternions_wxyz: tuple[tuple[float, float, float, float], ...]

    def __post_init__(self):
        offsets = tuple(self.offsets_seconds)
        positions = tuple(tuple(row) for row in self.positions)
        quaternions = tuple(tuple(row) for row in self.quaternions_wxyz)
        if (not offsets or offsets[0] != 0 or len(positions) != len(offsets)
                or len(quaternions) != len(offsets)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in offsets)
                or any(a >= b for a, b in zip(offsets, offsets[1:]))):
            raise ValueError("Root pose offsets must start at zero and increase, with one pose per offset")
        for position, quaternion in zip(positions, quaternions):
            if (len(position) != 3 or len(quaternion) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in (*position, *quaternion))
                    or not math.isclose(sum(v * v for v in quaternion), 1.0, abs_tol=1e-5)):
                raise ValueError("Root poses require finite XYZ and unit wxyz quaternions")
        object.__setattr__(self, "offsets_seconds", offsets)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "quaternions_wxyz", quaternions)

    def record(self):
        return dict(type="root_pose_window", frame="world", time_origin="current_policy_command",
                    offsets_seconds=list(self.offsets_seconds), positions=[list(p) for p in self.positions],
                    quaternions_wxyz=[list(q) for q in self.quaternions_wxyz])
