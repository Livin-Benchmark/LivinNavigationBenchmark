"""Online LIVIN metrics; simulator-independent, and independent of task release status."""

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point, shape

from utils.pointnav import GOAL_RADIUS_M
from utils.usd_scoring_grid import build_grid
from .grid_reference import ordered_prefix_length
from .metrics import normalized_dtw, path_length, xy_path
from .stages import evaluate_stage_stop, resolve_stage_viewpoint_xy


def online_suite(task):
    if task.get("task_type") == "pointnav":
        return "pointnav"
    suite = task.get("type")
    if task.get("runtime_format") == "current_authoring_v1" and suite in ("if", "single_object", "multi_object"):
        return suite
    raise ValueError(f"Unsupported navigation suite: {suite!r}")


def goal_region(task, stage, task_dir):
    path = Path(task_dir) / "goal_regions.json"
    region = json.loads(path.read_bytes())[stage["target_id"]]
    domain = shape(region["allowed_standing_xy"])
    if domain.geom_type not in ("Polygon", "MultiPolygon") or domain.is_empty or not domain.is_valid:
        raise ValueError("Invalid allowed_standing_xy polygon")
    if region.get("radius_m", 1.5) != 1.5:
        raise ValueError("Expected the published 1.5 m standing region")
    return domain, dict(instance_id=region.get("instance_id"), goal_region_source=str(path), goal_region_radius_m=1.5)


def region_candidates(grid, domain):
    walk, _, origin, cell = grid
    rows, columns = np.nonzero(walk)
    centers = origin + (np.column_stack((columns, rows)) + 0.5) * cell
    shapely.prepare(domain)
    covered = shapely.covers(domain, shapely.points(centers))
    return [dict(xy=xy) for xy in centers[covered].tolist()]


def efficiency(reference, traveled):
    if reference is None:
        return None
    return reference / max(reference, traveled) if reference or traveled else 1.0


def score_episode(
    task,
    task_dir,
    actual,
    metric_reference,
    event,
    state,
    *,
    fall_active=False,
    completed_prefix=0,
    collision_count=None,
    stage_task_success=None,
    stage_viewpoints=None,
    scene_path=None,
):
    suite = online_suite(task)
    stages = task.get("navigation_stages", [])
    traveled = path_length(xy_path(actual)) if actual else None
    result = dict(
        ndtw_applicable=suite == "if",
        ndtw=None,
        path_length_m=traveled,
        reference_status="unavailable",
        reference_length_m=None,
    )
    if suite == "if" and len(stages) != 1:
        return dict(result, scoring_unavailable="unsupported_multistage_if", task_success=None, spl=None)
    if suite == "single_object" and len(stages) != 1:
        return dict(result, scoring_unavailable="invalid_object_stage_count", task_success=None, spl=None)
    if suite == "multi_object" and len(stages) < 2:
        return dict(result, scoring_unavailable="invalid_multi_object_stage_count", task_success=None, spl=None, ppl=None)
    if suite == "multi_object" and task.get("instruction_delivery") != "stage_by_stage":
        return dict(result, scoring_unavailable="unsupported_instruction_delivery", task_success=None, spl=None, ppl=None)
    stopped_event = event == "stop_complete"
    domain = None
    candidates = []
    if suite == "pointnav":
        distance = math.dist(state["xyz"][:2], task["goal_xy"])
        success = event == "pointnav_arrival" and distance <= GOAL_RADIUS_M
        result.update(goal_distance_m=distance, goal_radius_m=GOAL_RADIUS_M)
        candidates = [[dict(xy=task["goal_xy"])]]
    elif suite == "if":
        if actual and metric_reference:
            result["ndtw"] = normalized_dtw(actual, metric_reference)
        try:
            domain, diagnostics = goal_region(task, stages[0], task_dir)
            point = Point(state["xyz"][:2])
            inside = domain.covers(point)
            result.update(diagnostics, position_in_goal_region=inside, goal_region_distance_m=domain.distance(point))
            success = stopped_event and inside
        except (OSError, KeyError, IndexError, ValueError, shapely.errors.ShapelyError) as exc:
            result.update(scoring_unavailable=f"goal_region_unavailable: {exc}")
            success = None if stopped_event else False
    else:
        for stage in stages:
            if stage_viewpoints is not None and stage["target_id"] in stage_viewpoints:
                points, source = stage_viewpoints[stage["target_id"]]
            else:
                points, source = resolve_stage_viewpoint_xy(task, stage, task_dir=task_dir)
            candidates.append([] if points is None else [dict(xy=point.tolist()) for point in points])
        if suite == "single_object":
            check = evaluate_stage_stop(points, state)
            if check["success"] is None:
                success = None if stopped_event else False
                if stopped_event and not fall_active:
                    result["scoring_unavailable"] = "no_valid_goal_viewpoint"
            else:
                success = stopped_event and check["success"]
            result.update(viewpoint_source=source, **{key: value for key, value in check.items() if key != "success"})
        else:
            terminal_fail = event in ("fall", "collision_stuck", "budget_exhausted", "runtime_error")
            if terminal_fail:
                success = False
            elif stage_task_success is None:
                success = None
                if not fall_active:
                    result["scoring_unavailable"] = "missing_stage_viewpoints"
            else:
                success = bool(stage_task_success)
            result.update(
                completed_prefix=completed_prefix,
                stage_count=len(stages),
                progress=completed_prefix / len(stages),
                prefix_reference_length_m=None,
                prefix_reference_status="no_completed_stage",
            )
    if event in ("fall", "collision_stuck", "runtime_error"):
        success = False
    if fall_active:
        if success is True or (suite == "multi_object" and success is None):
            result["success_rejection"] = "stop_during_unrecovered_fall"
        success = False
    if suite == "pointnav":
        result["collision_free_success"] = (
            False if not success else (None if collision_count is None else collision_count == 0)
        )
    try:
        if not actual:
            raise ValueError("missing_actual_start")
        grid = build_grid(task, task_dir, scene_path=scene_path)
        if suite == "if":
            candidates = [region_candidates(grid, domain)] if domain is not None else []

        def reference(count):
            return ordered_prefix_length(*grid, actual[0][:2], candidates[:count])

        full = reference(len(candidates))
        result.update(reference_status=full["status"], reference_length_m=full.get("reference_length_m"))
        if suite == "multi_object" and completed_prefix:
            prefix = full if completed_prefix == len(stages) else reference(completed_prefix)
            result.update(
                prefix_reference_status=prefix["status"], prefix_reference_length_m=prefix.get("reference_length_m")
            )
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        result.update(reference_status="geometry_unavailable", reference_error=f"{type(exc).__name__}: {exc}")
        if suite == "multi_object" and completed_prefix:
            result["prefix_reference_status"] = "geometry_unavailable"
    result["task_success"] = success
    result["spl"] = (
        efficiency(result["reference_length_m"], traveled) if success else (None if success is None else 0.0)
    )
    if suite == "multi_object":
        ratio = efficiency(result["prefix_reference_length_m"], traveled)
        result["ppl"] = 0.0 if not completed_prefix else (None if ratio is None else result["progress"] * ratio)
    return result
