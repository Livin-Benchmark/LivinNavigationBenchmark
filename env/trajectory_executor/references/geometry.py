"""Observation-time paths and smooth geometry for trajectory execution.

The XY smoother adapts Nav2 SimpleSmoother::smoothImpl (Apache-2.0),
Copyright (c) 2022 Samsung Research America, navigation2 commit
99503c8a238d0012eb477d6a1f3f70e4b8bac767. ROS/costmap handling is omitted.
License: https://www.apache.org/licenses/LICENSE-2.0
"""

import math

import numpy as np


def world_poses(trajectory, observation_origin):
    points = np.asarray(trajectory, dtype=float)
    origin = np.asarray(observation_origin, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
        or origin.shape != (3,)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("Expected finite trajectory points and observation-time [x, y, yaw] origin")
    c, s = math.cos(origin[2]), math.sin(origin[2])
    points = points.copy()
    points[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]]) + origin[:2]
    points[:, 2] += origin[2]
    poses = np.vstack((origin, points))
    poses[:, 2] = np.unwrap(poses[:, 2])
    keep = np.r_[True, np.max(abs(np.diff(poses, axis=0)), axis=1) > 1e-12]
    return poses[keep]


def smooth_geometry(poses, spacing=0.1):
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Geometry spacing must be finite and positive")
    samples = []
    for a, b in zip(poses, poses[1:]):
        count = max(1, math.ceil(np.linalg.norm(b[:2] - a[:2]) / spacing), math.ceil(abs(b[2] - a[2]) / 0.1))
        samples.extend(a + (b - a) * fraction for fraction in np.arange(count) / count)
    sampled = np.array([*samples, poses[-1]])
    # Stationary XY intervals are constraints, not smoothing opportunities.
    stationary = np.linalg.norm(np.diff(sampled[:, :2], axis=0), axis=1) < 1e-12
    fixed = np.r_[True, stationary] | np.r_[stationary, True]
    result = sampled.copy()
    for _ in range(3):
        original = result.copy()
        for _ in range(999):
            change = 0.0
            for i in range(1, len(result) - 1):
                if fixed[i]:
                    continue
                for j in range(2):
                    previous = result[i, j]
                    result[i, j] += 0.2 * (original[i, j] - result[i, j]) + 0.3 * (
                        result[i - 1, j] + result[i + 1, j] - 2 * result[i, j]
                    )
                    change += abs(result[i, j] - previous)
            if change < 1e-10:
                break
        else:
            raise RuntimeError("Nav2 XY smoother did not converge")
    return result


def path_parameters(poses):
    # A pose-space coordinate includes rotations without inventing XY motion.
    # The scale is a geometric parameter, not a velocity or execution threshold.
    differences = np.diff(poses, axis=0)
    lengths = np.linalg.norm(differences * np.array([1.0, 1.0, 0.5]), axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("Degenerate consecutive geometric poses")
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    return cumulative / cumulative[-1]
