"""Resolve stage viewpoints and evaluate STOP positions."""

import json
from pathlib import Path

import numpy as np

STAGE_STOP_RADIUS_M = 0.1


def resolve_stage_viewpoint_xy(task, stage, *, task_dir):
    if task_dir is None:
        return None, "unavailable"
    archive = Path(task_dir) / "goal_viewpoints.npz"
    if not archive.is_file():
        return None, "unavailable"
    eligible = {obj["id"] for obj in stage["semantic_candidate_instances"]}
    with np.load(archive, allow_pickle=False) as data:
        if data["task_id"].item() != task["task_id"]:
            return None, "unavailable"
        sets = []
        for key in data.files:
            if key == "task_id":
                continue
            target, instance = json.loads(key)
            if target == stage["target_id"] and instance in eligible:
                xy = data[key]
                if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
                    raise ValueError(f"Invalid XY viewpoints for {target} in {archive}")
                sets.append(xy)
        if sets:
            return np.unique(np.concatenate(sets), axis=0), archive.name
    return None, "unavailable"


def evaluate_stage_stop(xy_points, state, *, radius_m=STAGE_STOP_RADIUS_M):
    count = len(xy_points) if xy_points is not None else 0
    distance = (
        float(np.linalg.norm(np.asarray(xy_points, dtype=np.float64) - np.asarray(state["xyz"][:2], dtype=np.float64), axis=1).min())
        if count else None
    )
    return dict(success=bool(distance <= radius_m) if count else None, min_viewpoint_distance_m=distance,
                stage_stop_radius_m=radius_m, viewpoint_count=count)
