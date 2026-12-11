"""Navigation depth output settings, independent of RGB render clipping."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthSettings:
    min_depth: float = 0.0
    max_depth: float = 10.0
    out_of_range: str = "clip"
    normalize_depth: bool = False

    def validate_clipping_range(self, clipping_range):
        if self.max_depth > clipping_range[1]:
            raise ValueError(
                f"depth.max_depth={self.max_depth} m exceeds the camera render far plane "
                f"({clipping_range[1]} m); postprocessing cannot recover clipped geometry"
            )

    def apply(self, depth):
        """Return owned float32 output; invalid raw samples always remain zero."""
        valid = np.isfinite(depth) & (depth > 0)
        if self.out_of_range == "zero":
            valid &= (depth >= self.min_depth) & (depth <= self.max_depth)
        output = np.zeros_like(depth, dtype=np.float32)
        values = np.clip(depth[valid], np.float32(self.min_depth), np.float32(self.max_depth))
        if self.normalize_depth:
            values = (values - np.float32(self.min_depth)) / (
                np.float32(self.max_depth) - np.float32(self.min_depth))
        output[valid] = values
        return output
