"""Continuous references on an unchanged polyline, bounded by rotation barriers."""
import numpy as np


class ArcPath:
    def __init__(self, poses, lookahead, corner_deviation, heading_window=None, arrival_distance=0.):
        self.poses = np.asarray(poses, dtype=float)
        self.lengths = np.linalg.norm(np.diff(self.poses[:, :2], axis=0), axis=1)
        if len(self.lengths) == 0 or np.any(self.lengths <= 1e-12):
            raise ValueError('ArcPath requires a nonempty translating block')
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.lookahead = lookahead
        self.corner_deviation = corner_deviation
        self.arrival_distance = arrival_distance
        self.heading_window = lookahead if heading_window is None else heading_window
        self.progress = 0.
        self.previous_position = self.poses[0, :2].copy()

    def sample(self, distance):
        return np.array([np.interp(distance, self.arc, self.poses[:, i]) for i in range(3)])

    def project(self, position, corridor):
        # Only inspect the forward neighbourhood of the already traversed path.
        # Do not globally snap to a spatially nearby branch of a loop/U-turn.
        moved = np.linalg.norm(position - self.previous_position)
        upper = min(self.arc[-1], self.progress + max(self.lookahead, moved))
        first = min(len(self.lengths)-1, np.searchsorted(self.arc, self.progress, side='right')-1)
        best_distance, best_s = float('inf'), self.progress
        for i in range(first, len(self.lengths)):
            if self.arc[i] > upper:
                break
            a, b = self.poses[i:i+2, :2]
            fraction = np.clip(np.dot(position-a, b-a)/self.lengths[i]**2, 0., 1.)
            s = float(np.clip(self.arc[i]+fraction*self.lengths[i], self.progress, upper))
            distance = np.linalg.norm(position-self.sample(s)[:2])
            if i > first and distance > corridor:
                continue
            if distance < best_distance-1e-10:
                best_distance, best_s = distance, s
        self.progress = max(self.progress, best_s)
        self.previous_position = position.copy()
        return self.progress

    def _chord_deviation(self, end):
        start_xy, end_xy = self.sample(self.progress)[:2], self.sample(end)[:2]
        vertices = self.poses[(self.arc > self.progress) & (self.arc < end), :2]
        if not len(vertices):
            return 0.
        delta = end_xy-start_xy
        norm = float(delta @ delta)
        fraction = np.zeros(len(vertices)) if norm < 1e-20 else np.clip((vertices-start_xy) @ delta/norm, 0., 1.)
        return float(np.max(np.linalg.norm(vertices-(start_xy+fraction[:, None]*delta), axis=1)))

    def reference(self):
        end = min(self.arc[-1], self.progress+self.lookahead)
        # Cap corner cutting without changing the collision-checked polyline.
        if self._chord_deviation(end) > self.corner_deviation:
            low, high = self.progress, end
            for _ in range(18):
                middle = (low+high)/2
                if self._chord_deviation(middle) <= self.corner_deviation:
                    low = middle
                else:
                    high = middle
            end = low
        reference = self.sample(end)
        # Integrate unwrapped supplied headings over an arc-length window.
        # Collinear resampling does not change the reference; grid cell headings
        # no longer create a command discontinuity at every 3 cm waypoint.
        lo = max(0., self.progress-self.heading_window/2)
        hi = min(self.arc[-1], self.progress+self.heading_window/2)
        knots = np.r_[lo, self.arc[(self.arc > lo) & (self.arc < hi)], hi]
        yaw = np.interp(knots, self.arc, self.poses[:, 2])
        heading = float(np.sum((yaw[1:]+yaw[:-1])/2*np.diff(knots))/(hi-lo))
        remaining = self.arc[-1]-self.progress
        blend = np.clip(1.-max(0., remaining-self.arrival_distance)/self.heading_window, 0., 1.)
        reference[2] = (1.-blend)*heading + blend*self.poses[-1, 2]
        return reference, end
