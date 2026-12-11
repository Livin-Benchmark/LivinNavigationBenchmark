"""Nonterminal per-tool execution bounds; episode budgets remain authoritative."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ActionLimits:
    max_control_steps: int = 1000
    progress_window_steps: int = 100
    min_translation_m: float = .03
    min_rotation_rad: float = .05
    yaw_tolerance_rad: float | None = None

    def __post_init__(self):
        if self.yaw_tolerance_rad is not None and (not math.isfinite(self.yaw_tolerance_rad) or self.yaw_tolerance_rad <= 0):
            raise ValueError('yaw_tolerance_rad must be positive when specified')
        for name in ('max_control_steps', 'progress_window_steps'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('min_translation_m', 'min_rotation_rad'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')


class ActionProgress:
    def __init__(self, limits, state, step):
        self.limits = limits
        self.start_step = self.window_step = step
        self.origin = self.window = (tuple(state['xyz'][:2]), state['yaw'])

    def check(self, state, step):
        if step-self.window_step >= self.limits.progress_window_steps:
            distance = math.dist(state['xyz'][:2], self.window[0])
            delta = state['yaw']-self.window[1]
            angle = abs(math.atan2(math.sin(delta), math.cos(delta)))
            self.window_step, self.window = step, (tuple(state['xyz'][:2]), state['yaw'])
            if distance < self.limits.min_translation_m and angle < self.limits.min_rotation_rad:
                return 'action_no_progress'
        if step-self.start_step >= self.limits.max_control_steps:
            return 'action_horizon'
        return None
