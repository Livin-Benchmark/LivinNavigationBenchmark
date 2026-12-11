"""Segment-local projection and arc-length lookahead for point-goal policies."""

import math

import numpy as np

from env.trajectory_executor.commands import PointGoal
from env.trajectory_executor.references.geometry import world_poses


class DynamicGoalFollower:
    command_space = "point_goal"
    uses_yaw = False
    requires_stationary = False
    reference = None

    def __init__(self, config, control_dt):
        self.lookahead = float(config.get("lookahead", 0.8))
        self.corner_radius = float(config.get("corner_radius", 0.5))
        self.update_dt = float(config.get("goal_update_dt", 0.2))
        self.terminal_arc_m = config.get("terminal_arc_m")
        if self.terminal_arc_m is not None and (type(self.terminal_arc_m) not in (int, float)
                or not math.isfinite(self.terminal_arc_m) or self.terminal_arc_m <= 0):
            raise ValueError("terminal_arc_m must be a positive finite distance")
        self.native_goal_completion = self.terminal_arc_m is not None
        if not all(math.isfinite(v) and v > 0 for v in (self.lookahead, self.corner_radius, self.update_dt)):
            raise ValueError("Dynamic goal distances and update period must be positive and finite")
        ratio = self.update_dt / control_dt
        if ratio < 1 or not math.isclose(ratio, round(ratio)):
            raise ValueError("Goal update period must contain whole policy steps")

    def reset(self, state):
        self.xy = self.lengths = self.arc = self.target = None
        self.segment = 0
        self.progress = 0.0
        self.next_update = 0.0
        self.goal = self.idle(state)
        self.terminal_goal = None

    def idle(self, state):
        return PointGoal(tuple(state["xyz"][:2]), active=False)

    def set_path(self, trajectory, origin, state):
        poses = world_poses(trajectory, origin)
        xy = poses[:, :2]
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-8]
        xy = xy[keep]
        if len(xy) < 2:
            raise ValueError("Point-goal follower does not support pure rotation or zero-translation paths")
        self.reset(state)
        self.xy = xy
        self.lengths = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.arc = np.r_[0.0, np.cumsum(self.lengths)]
        self.target = poses[-1]
        return dict(
            event="trajectory_reference", follower="dynamic_goal", trajectory=trajectory,
            observation_origin=list(origin), geometry=self.xy.tolist(),
            initialization=dict(lookahead=self.lookahead, corner_radius=self.corner_radius,
                                goal_update_dt=self.update_dt, yaw_control=False),
        )

    def ready(self, elapsed):
        return self.segment == len(self.lengths) - 1

    def _project(self, position):
        index = self.segment
        start, end = self.xy[index:index + 2]
        length = self.lengths[index]
        along = np.clip(np.dot(position - start, end - start) / length, 0.0, length)
        self.progress = max(self.progress, self.arc[index] + along)

    def advance(self, state, elapsed):
        if self.terminal_goal is not None:
            return self.terminal_goal
        if elapsed + 1e-8 >= self.next_update:
            position = np.asarray(state["xyz"][:2], dtype=float)
            if not np.isfinite(position).all():
                raise ValueError("Nonfinite position for dynamic goal")
            i = self.segment
            self._project(position)
            if (i < len(self.lengths) - 1
                    and self.progress >= self.arc[i + 1] - min(self.corner_radius, 0.5 * self.lengths[i])
                    and np.linalg.norm(position - self.xy[i + 1]) <= self.corner_radius):
                self.segment += 1
                i = self.segment
                self._project(position)
            a, b = self.xy[i:i + 2]
            distance = min(self.progress + self.lookahead, self.arc[i + 1])
            xy = a + (distance - self.arc[i]) / self.lengths[i] * (b - a)
            self.goal = PointGoal(tuple(xy))
            # Distance along the remaining polyline, not straight-line distance
            # to its endpoint. This may latch before the last geometric segment.
            if self.native_goal_completion and self.arc[-1] - distance < self.terminal_arc_m:
                self.terminal_goal = PointGoal(tuple(self.xy[-1]))
                self.goal = self.terminal_goal
            self.next_update = elapsed + self.update_dt
        return self.goal
