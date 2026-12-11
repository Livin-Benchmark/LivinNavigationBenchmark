"""Seeded disk sampling and bounded, scene-validated initial translation."""
from copy import deepcopy
from .conditions import episode_rng
import math

import numpy as np


DEFAULT_POSITION = dict(radius_m=0.0, max_attempts=32, clearance_m=0.03,
                        floor_tolerance_m=0.02, support_spacing_m=0.05)


def position_config(config):
    value = config.get('position_randomization', {})
    if not isinstance(value, dict) or set(value) - DEFAULT_POSITION.keys():
        raise ValueError('Invalid position_randomization fields')
    result = {**DEFAULT_POSITION, **value}
    for name, upper in (('radius_m', 0.5), ('clearance_m', 0.2),
                        ('floor_tolerance_m', 0.05), ('support_spacing_m', 0.1)):
        v = result[name]
        if type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= upper:
            raise ValueError(f'Invalid position_randomization.{name}')
    if result['support_spacing_m'] == 0 or result['floor_tolerance_m'] == 0:
        raise ValueError('Support spacing and floor tolerance must be positive')
    if type(result['max_attempts']) is not int or not 1 <= result['max_attempts'] <= 256:
        raise ValueError('max_attempts must be an integer in [1, 256]')
    return result


def disk_offsets(identity, radius, count):
    rng = episode_rng(identity, 'position')
    for _ in range(count):
        theta = rng.uniform(0, 2 * math.pi)
        r = radius * math.sqrt(rng.uniform(0, 1))
        yield [r * math.cos(theta), r * math.sin(theta)]


def _same_pose_geometry(saved, current):
    """Allow float32 body-transform noise only in envelope bounds (10 microns)."""
    if saved == current:
        return True
    saved, current = deepcopy(saved), deepcopy(current)
    for key in ('low', 'high'):
        try:
            a = np.asarray(saved['envelope'].pop(key), dtype=float)
            b = np.asarray(current['envelope'].pop(key), dtype=float)
        except (KeyError, TypeError, ValueError):
            return False
        if (a.shape != (3,) or b.shape != (3,) or
                not np.allclose(a, b, rtol=0, atol=1e-5, equal_nan=False)):
            return False
    return saved == current


def select_pose(task, conditions, checker, *, config=None):
    """Sample XY and yaw together or verify the recorded pose against the scene."""
    saved = conditions.get('position')
    if config is None:
        config = position_config(conditions['config'])
    origin = np.asarray(task['start_xy'], dtype=float)
    baseline = float(task['start_yaw_degrees'])
    if origin.shape != (2,) or not np.isfinite(origin).all() or not math.isfinite(baseline):
        raise ValueError('Task start pose must be finite')
    if saved is not None:
        if saved.get('pose_sampling') != 'joint_xy_yaw_v1':
            raise ValueError('Unsupported spawn pose sampling version')
        yaw = saved['resolved_yaw_degrees']
        if not math.isfinite(yaw) or yaw != conditions['resolved_yaw_degrees']:
            raise ValueError('Replay spawn heading differs')
        candidate = checker.with_yaw(yaw)
        xy = np.asarray(saved['resolved_xy'], dtype=float)
        if (saved.get('fallback_to_original') or saved['baseline_xy'] != origin.tolist()
                or xy.shape != (2,) or not np.isfinite(xy).all()
                or np.linalg.norm(xy - origin) > config['radius_m'] + 1e-9
                or not _same_pose_geometry(saved['geometry'], candidate.description)):
            raise ValueError('Replay spawn position or robot geometry differs')
        reason = candidate.check(origin, xy)
        if reason is not None:
            raise ValueError(f'Replay spawn is no longer valid: {reason}')
        return deepcopy(saved)

    rng = episode_rng(conditions['identity'], 'spawn-heading-v1')
    initial_yaw = conditions['resolved_yaw_degrees']
    rejections = []
    for index, offset in enumerate(disk_offsets(conditions['identity'], config['radius_m'],
                                                config['max_attempts'])):
        delta = (conditions['delta_yaw_degrees'] if index == 0 else
                 float(rng.uniform(*conditions['config']['heading_delta_degrees'])))
        yaw = (baseline + delta + 180) % 360 - 180
        candidate = checker.with_yaw(yaw)
        xy = origin + offset
        reason = candidate.check(origin, xy)
        if reason is None:
            break
        rejections.append(dict(offset_xy=offset, yaw_degrees=yaw, reason=reason))
    else:
        conditions['position_failure'] = dict(
            pose_sampling='joint_xy_yaw_v1', baseline_xy=origin.tolist(),
            baseline_yaw_degrees=baseline, sampled_yaw_degrees=initial_yaw,
            rejections=rejections, geometry=deepcopy(checker.description))
        raise ValueError(f'No valid sampled spawn pose after {len(rejections)} attempts')
    conditions.pop('position_failure', None)
    conditions['resolved_yaw_degrees'] = yaw
    conditions['delta_yaw_degrees'] = delta
    return dict(pose_sampling='joint_xy_yaw_v1', baseline_xy=origin.tolist(),
                baseline_yaw_degrees=baseline, initial_sampled_yaw_degrees=initial_yaw,
                resolved_xy=xy.tolist(), resolved_yaw_degrees=yaw,
                offset_xy=(xy-origin).tolist(), attempts=len(rejections) + 1,
                fallback_to_original=False, rejections=rejections,
                geometry=deepcopy(candidate.description))
