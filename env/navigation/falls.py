"""Detect a fall from the measured robot posture at each simulation step."""
import math

PROTOCOL_VERSION = 'navigation-immediate-fall-2026-11-24'
DEFAULTS = dict(height_enter_m=.40, up_enter=.4)


class PostureObservation:
    def __init__(self, floor_z, record):
        self.floor_z = float(floor_z)
        if not math.isfinite(self.floor_z):
            raise ValueError('Invalid floor height')
        self.record = record or (lambda event: None)
        self.last_time = self.origin = None
        self.observed = False

    def observe(self, state):
        t, height, up = state['time'], state['xyz'][2] - self.floor_z, state['up']
        if not all(math.isfinite(v) for v in (t, *state['xyz'], state['yaw'], up)) or not -1.00001 <= up <= 1.00001:
            raise ValueError('Invalid robot state for fall evaluation')
        if self.last_time is not None and t < self.last_time:
            raise ValueError('Nonmonotonic fall time')
        if self.origin is None:
            self.origin = t
        self.last_time = t
        self.observed = True
        return t, height, up


class FallMonitor(PostureObservation):
    VERSION = 'posture_immediate_v1'

    def __init__(self, floor_z, *, config=None, record=None):
        super().__init__(floor_z, record)
        self.config = dict(DEFAULTS, **(config or {}))
        if (set(self.config) != set(DEFAULTS)
                or not all(math.isfinite(v) and v > 0 for v in self.config.values())
                or self.config['up_enter'] > 1):
            raise ValueError('Invalid fall parameters')
        self.fallen = False

    def __call__(self, state):
        t, height, up = self.observe(state)
        if not self.fallen and height <= self.config['height_enter_m'] and up <= self.config['up_enter']:
            self.fallen = True
            self.record(dict(event='fall_started', time=t-self.origin, height_m=height, up=up))
        return ['fall'] if self.fallen else []

    def summary(self):
        return dict(fall_count=int(self.fallen) if self.observed else None,
                    fall_recovery_count=0 if self.observed else None,
                    fall_active=self.fallen, fall_recovery_timed_out=False,
                    fall_status='available' if self.observed else 'unavailable',
                    fall_rule_version=self.VERSION, fall_parameters=self.config,
                    fall_thresholds_calibrated=False)
