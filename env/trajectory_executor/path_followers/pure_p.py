"""Continuous arc-length path tracking with proportional feedback and limits."""
import math
import numpy as np
from env.trajectory_executor.path_followers.p import PPathFollower, angle_error
from env.trajectory_executor.path_followers.arc_path import ArcPath
from env.trajectory_executor.references.geometry import world_poses


class PurePFollower(PPathFollower):
    VERSION = 'continuous_arc_tracking_v3'
    command_space = 'velocity'
    uses_yaw = True
    requires_stationary = False
    reference = None

    def __init__(self, config, control_dt):
        super().__init__({'kp': 2.0, 'yaw_kp': 1.5, **config}, control_dt)
        self.position_tolerance = float(config.get('position_tolerance', .1))
        self.yaw_tolerance = float(config.get('yaw_tolerance', math.radians(10)))
        self.lookahead = float(config.get('lookahead_m', .1))
        self.heading_window = float(config.get('heading_window_m', .3))
        self.heading_speed_scaling = config.get('heading_speed_scaling', True)
        if type(self.heading_speed_scaling) is not bool:
            raise ValueError('heading_speed_scaling must be boolean')
        self.corner_deviation = float(config.get('corner_deviation_m', .03))
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.position_tolerance, self.yaw_tolerance, self.lookahead, self.corner_deviation, self.heading_window)):
            raise ValueError('Pure P tolerances and path distances must be finite and positive')
        self.geometry = None
        self.index = 0
        self.path = None

    def reset(self, state):
        super().reset(state)
        self.geometry = None
        self.index = 0
        self.path = None

    def idle(self, state):
        return np.zeros(3)

    def _block(self, start):
        self.start = start
        self.end = start
        while self.end < len(self.geometry)-1 and np.linalg.norm(
                self.geometry[self.end+1, :2]-self.geometry[self.end, :2]) > 1e-12:
            self.end += 1
        self.path = (ArcPath(self.geometry[start:self.end+1], self.lookahead, self.corner_deviation, self.heading_window, self.position_tolerance)
                     if self.end > start else None)
        self.index = min(start+1, len(self.geometry)-1)

    def set_path(self, trajectory, origin, state):
        geometry = world_poses(trajectory, origin)
        if self.geometry is None:
            self.reset(state)
        self.geometry = geometry
        self.target = geometry[-1].copy()
        self._block(0)
        if self.path is not None:
            self.path.project(np.asarray(state['xyz'][:2], dtype=float), self.position_tolerance)
        # Every new path gets a fresh reference immediately, without resetting
        # command slew or the native locomotion policy history.
        self.next_update = 0.
        return dict(event='trajectory_path', follower_version=self.VERSION, trajectory=trajectory,
                    observation_origin=list(origin), geometry=geometry.tolist(),
                    lookahead_m=self.lookahead, corner_deviation_m=self.corner_deviation,
                    heading_window_m=self.heading_window, heading_speed_scaling=self.heading_speed_scaling)

    def observe(self, state):
        if self.path is not None:
            self.path.project(np.asarray(state['xyz'][:2], dtype=float), self.position_tolerance)

    def ready(self, elapsed):
        if self.geometry is None:
            return False
        if self.path is None:
            return self.index == len(self.geometry)-1
        if self.end != len(self.geometry)-1:
            return False
        return self.path.arc[-1]-self.path.progress <= self.position_tolerance

    def advance(self, state, elapsed):
        if self.geometry is None:
            raise RuntimeError('Set a path before advancing the pure P follower')
        position = np.asarray(state['xyz'][:2], dtype=float)
        while True:
            if self.path is None:
                pose = self.geometry[self.index]
                aligned = (np.linalg.norm(pose[:2]-position) <= self.position_tolerance
                           and abs(angle_error(pose[2], state['yaw'])) <= self.yaw_tolerance)
                if self.index < len(self.geometry)-1 and aligned:
                    self._block(self.index)
                    self.next_update = elapsed
                    continue
                reference = pose
                reference_s = 0.
                break
            self.path.project(position, self.position_tolerance)
            remaining = self.path.arc[-1]-self.path.progress
            if (self.end < len(self.geometry)-1 and remaining <= self.position_tolerance
                    and np.linalg.norm(position-self.geometry[self.end, :2]) <= self.position_tolerance
                    and abs(angle_error(self.geometry[self.end, 2], state['yaw'])) <= self.yaw_tolerance):
                self._block(self.end)
                self.next_update = elapsed
                continue
            if remaining <= self.position_tolerance:
                reference, reference_s = self.geometry[self.end], self.path.arc[-1]
            else:
                reference, reference_s = self.path.reference()
            self.index = self.start + min(len(self.path.poses)-1,
                np.searchsorted(self.path.arc, reference_s, side='left'))
            break
        control_reference = np.array(reference, copy=True)
        scale = 1.
        if self.heading_speed_scaling:
            scale = max(0., math.cos(angle_error(reference[2], state['yaw']))) ** 2
            control_reference[:2] = position + scale * (reference[:2] - position)
        command = self.command(control_reference, np.zeros(3), state, elapsed)
        self.diagnostics.update(waypoint_index=int(self.index),
            path_progress_m=self.path.progress if self.path else 0.,
            reference_arc_m=float(reference_s), reference_pose=reference.tolist(),
            heading_translation_scale=float(scale), control_reference_pose=control_reference.tolist())
        return command
