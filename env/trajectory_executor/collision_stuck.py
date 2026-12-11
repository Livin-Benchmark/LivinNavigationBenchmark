"""Detect a blocked navigation action using control time and live obstacle contacts."""

from collections import deque
import math

from .commands import PointGoal, RootPoseWindow


def translation_requested(command, xy):
    if isinstance(command, PointGoal):
        return command.active and math.dist(xy, command.xy) >= 0.1
    if isinstance(command, RootPoseWindow):
        return any(math.dist(xy, pose[:2]) >= 0.1 for pose in command.positions)
    return math.hypot(*command[:2]) >= 0.1


class CollisionStuck:
    def __init__(self, control_dt, obstacle_contacts):
        self.obstacle_contacts = obstacle_contacts
        self.samples = deque(maxlen=math.ceil(5.0 / control_dt))
        self.anchor = None
        self.retries = 0
        self.total_retries = 0

    def observe(self, before_xy, after_xy, command):
        xy = tuple(after_xy)
        contacts = self.obstacle_contacts()
        if self.anchor is not None and math.dist(self.anchor, xy) > 0.2:
            self.anchor = None
            self.retries = 0
            self.samples.clear()
        if not contacts:
            # A separation restarts the contact timer, but cannot grant more retries.
            self.samples.clear()
            return None
        if self.anchor is None:
            self.anchor = xy
        self.samples.append((xy, translation_requested(command, before_xy)))
        if len(self.samples) < self.samples.maxlen:
            return None
        if sum(moving for _, moving in self.samples) < 0.8 * len(self.samples):
            return None
        xs, ys = zip(*(position for position, _ in self.samples))
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if span > 0.1:
            return None
        self.samples.clear()
        reason = "collision_reobserve" if self.retries < 3 else "collision_stuck"
        return dict(event=reason, contact_objects=sorted(contacts), xy_span_m=span)

    def record_trigger(self, event):
        if event["event"] == "collision_reobserve":
            self.retries += 1
            self.total_retries += 1
        event.update(retry=self.retries, reobservations_total=self.total_retries)
