"""PointNav task validation, goal tracking and reference-route execution."""
import math
from numbers import Real


GOAL_RADIUS_M = .3

def _number(value, label):
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)

def _pair(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be a pair")
    return [_number(v, f"{label}[{i}]") for i, v in enumerate(value)]



def arrival_events(task, state, pointnav_arrival=False):
    """Benchmark termination for coordinate-conditioned model baselines."""
    if task.get('task_type') != 'pointnav' or not pointnav_arrival:
        return []
    distance = math.dist(state['xyz'][:2], task['goal_xy'])
    velocity = state['velocity']
    if len(velocity) != 3 or not all(math.isfinite(v) for v in velocity) or not math.isfinite(distance):
        raise ValueError('PointNav arrival requires finite position and actual XYZ linear velocity')
    # Euclidean XY goal distance; measured world XYZ speed, not commanded speed.
    if distance <= GOAL_RADIUS_M and math.hypot(*velocity) < .3:
        return ['pointnav_arrival']
    return []



class SmallActionGuard:
    """Count consecutive PointNav trajectories inside executor completion tolerances."""

    def __init__(self, executor):
        self.position_tolerance = executor.position_tolerance
        self.yaw_tolerance = executor.yaw_tolerance
        self.limit = executor.config['pointnav_small_action_limit']
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError('pointnav_small_action_limit must be a positive integer')
        self.consecutive = 0
        self.rejected = 0

    def inspect(self, action):
        # The episode boundary validates trajectory shape, finiteness and STOP first.
        if action['stop']:
            self.consecutive = 0
            return None
        distance = max(math.hypot(x, y) for x, y, _ in action['trajectory'])
        yaw = max(abs(math.atan2(math.sin(a), math.cos(a))) for _, _, a in action['trajectory'])
        if distance > self.position_tolerance or yaw > self.yaw_tolerance:
            self.consecutive = 0
            return None
        self.consecutive += 1
        self.rejected += 1
        return dict(event='pointnav_small_action_rejected', consecutive=self.consecutive,
                    limit=self.limit, max_translation_m=distance, max_rotation_rad=yaw,
                    position_tolerance_m=self.position_tolerance, yaw_tolerance_rad=self.yaw_tolerance)

    def summary(self):
        return dict(limit=self.limit, consecutive=self.consecutive, rejected=self.rejected,
                    position_tolerance_m=self.position_tolerance, yaw_tolerance_rad=self.yaw_tolerance)


def validate_task(task):
    if task.get("task_type") != "pointnav":
        raise ValueError("Expected a pointnav task")
    if not isinstance(task.get("task_id"), str) or not task["task_id"]:
        raise ValueError("PointNav requires a task_id")
    for key in ("start_xy", "goal_xy"):
        _pair(task.get(key), key)
    _number(task.get("start_yaw_degrees"), "start_yaw_degrees")
    _number(task.get("floor_z"), "floor_z")


def relative_goal(task, state):
    """Planar final goal in observation-time base_link: forward/left metres."""
    gx, gy = _pair(task["goal_xy"], "goal_xy")
    x, y = state["xyz"][:2]
    yaw = state["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * (gx - x) + s * (gy - y), -s * (gx - x) + c * (gy - y)]


def run_reference(episode, reference):
    """Feed the authored world path to the existing follower, then explicit STOP."""
    from LivinPolicyLab.utils.navigation import navigation_result

    episode.get_obs()
    origin = episode.origin
    route = reference["sparse_points_xyz"]
    poses = []
    previous_heading = origin["yaw"]
    for i, point in enumerate(route[1:], 1):
        previous = route[i - 1]
        if math.dist(previous[:2], point[:2]) > 1e-9:
            previous_heading = math.atan2(point[1] - previous[1], point[0] - previous[0])
        local = relative_goal({"goal_xy": point[:2]}, origin)
        poses.append([*local, previous_heading - origin["yaw"]])
    episode.take_action(navigation_result(poses))
    if not episode.is_episode_end():
        episode.get_obs()
        episode.take_action(navigation_result(stop=True))
