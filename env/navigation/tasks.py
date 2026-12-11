"""Prepare published tasks for scoring without writing into the dataset or run output."""
import json
import math
from pathlib import Path

from .scoring.metrics import path_length, xy_path


def navigation_budget(reference, *, control_dt, seconds_per_meter, wall_time_multiplier, override=None):
    if override:
        seconds = override * control_dt
        return dict(source="control_budget_override", limit=override, sim_seconds=seconds,
                    wall_seconds=seconds * wall_time_multiplier)
    length = path_length(xy_path(reference["sparse_points_xyz"]))
    if not math.isfinite(length) or length <= 0:
        raise ValueError("A distance-based time limit requires a positive reference route length")
    seconds = length * seconds_per_meter
    # Round up to a whole control step without adding a step for floating-point noise.
    steps = max(1, math.ceil(round(seconds / control_dt, 9)))
    wall_seconds = steps * control_dt * wall_time_multiplier
    if override == 0:
        return dict(source="control_budget_override", limit=0, reference_length_m=length,
                    wall_seconds=wall_seconds)
    return dict(source="reference_route_length", seconds_per_meter=seconds_per_meter, reference_length_m=length,
                sim_seconds=steps * control_dt, limit=steps, wall_seconds=wall_seconds)


def _authored_episode(task, source):
    """Bind stages to the current final route in the authored traversal order."""
    route = task["final_route"]
    legs = route["legs"]
    stages = {stage["target_id"]: stage for stage in task["stages"]}
    order = [leg["target_id"] for leg in legs]
    if not order or len(order) != len(set(order)) or len(order) != len(task["stages"]) or set(order) != set(stages):
        raise ValueError(f"Route and instruction stages differ in {source}")
    floor = float(task.get("floor_z", task.get("authoring_parameters", {}).get("floor_z_m", 0.0)))
    yaw = math.degrees(route["start_yaw_rad"])
    if not (math.isfinite(floor) and math.isfinite(yaw)):
        raise ValueError(f"Invalid authored floor or heading in {source}")
    start = route["start_xy"]
    if len(start) != 2 or not all(map(math.isfinite, start)):
        raise ValueError(f"Invalid authored start in {source}")
    previous = start
    navigation_stages = []
    points = []
    for leg in legs:
        stage = stages[leg["target_id"]]
        poses = leg["path_xyyaw"]
        if len(poses) < 2 or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in poses):
            raise ValueError(f"Invalid reference poses for {stage['target_id']} in {source}")
        if math.dist(previous, poses[0][:2]) > 1e-4:
            raise ValueError(f"Discontinuous reference at {stage['target_id']} in {source}")
        bound = leg["goal_instance_id"]
        if bound not in {obj["id"] for obj in stage["semantic_candidate_instances"]}:
            raise ValueError(f"Reference target {bound} is missing from {stage['target_id']} in {source}")
        previous = poses[-1][:2]
        navigation_stages.append(dict(target_id=stage["target_id"], instruction=stage["instruction"],
                                      semantic_candidate_instances=stage["semantic_candidate_instances"],
                                      goal_instance_id=bound, reference_xyyaw=poses))
        for x, y, _ in poses:
            point = [x, y, floor]
            if not points or points[-1] != point:
                points.append(point)
    task.update(runtime_format="current_authoring_v1", task_type="instruction",
                scene=task["scene_id"], scene_asset=dict(id=task["scene_id"], version="current_authoring_v1"),
                start_xy=start, start_yaw_degrees=yaw, floor_z=floor, goal_xy=previous,
                navigation_stages=navigation_stages, object_overrides=[])
    if task.get("instruction_delivery") == "stage_by_stage":
        task["instruction"] = navigation_stages[0]["instruction"]
    return dict(sparse_points_xyz=points, length_m=sum(math.dist(a, b) for a, b in zip(points, points[1:])),
                status=route.get("status"), provenance="final_route")


def load_inputs(task_path):
    source = Path(task_path).resolve()
    if source.is_dir():
        source = source / "task.json"
    task = json.loads(source.read_bytes())
    folder = source.parent
    selection = dict(task_id=task["task_id"], source=str(folder), task_file=str(source))
    if "runtime_format" not in task and task.get("type") in ("if", "single_object", "multi_object"):
        reference = _authored_episode(task, source)
        selection["layout_file"] = str((folder / task["layout_file"]).resolve(strict=True))
    elif "runtime_format" not in task and task.get("task_type") == "pointnav":
        from utils.pointnav import validate_task

        validate_task(task)
        reference_file = folder / task["reference_file"]
        reference = json.loads(reference_file.read_bytes())
        if not reference.get("sparse_points_xyz"):
            raise ValueError(f"PointNav task {source} requires a route in {reference_file}")
        task["runtime_format"] = "pointnav_v1"
        task["scene_path"] = str((folder / task["scene_path"]).resolve(strict=True))
    else:
        raise ValueError(f"Unsupported navigation task format in {source}")
    return task, reference, selection
