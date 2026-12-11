"""Navigation stage progression and reference-route execution."""
from copy import deepcopy
import math

from .scoring.stages import STAGE_STOP_RADIUS_M, evaluate_stage_stop, resolve_stage_viewpoint_xy


class StageProgress:
    def __init__(self, task, *, task_dir=None):
        self.task = task
        self.task_dir = task_dir
        self.stop_radius_m = STAGE_STOP_RADIUS_M
        self.terminated_on_stage_failure = False
        self.stages = deepcopy(task["navigation_stages"])
        if not self.stages:
            raise ValueError("Staged task needs at least one stage")
        if task.get("instruction_delivery") != "stage_by_stage":
            raise ValueError("Stage progression requires sequential instruction delivery")
        self.index = 0
        self.stops = []
        self.viewpoints = {}

    @property
    def instruction(self):
        return self.stages[self.index]["instruction"]

    @property
    def context(self):
        return dict(stage_index=self.index, target_id=self.stages[self.index]["target_id"])

    def stop(self, state, *, time, contact_statistics=None, fall_statistics=None):
        """Return True only when the deploy loop should receive a new stage."""
        stage = self.stages[self.index]
        points, source = resolve_stage_viewpoint_xy(self.task, stage, task_dir=self.task_dir)
        self.viewpoints[stage["target_id"]] = (points, source)
        result = dict(
            **self.context,
            instruction=self.instruction,
            state=deepcopy(state),
            time=time,
            contact_statistics=deepcopy(contact_statistics),
            fall_statistics=deepcopy(fall_statistics),
            viewpoint_source=source,
            **evaluate_stage_stop(points, state, radius_m=self.stop_radius_m),
        )
        self.stops.append(result)
        if result["success"] is False:
            self.terminated_on_stage_failure = True
            return False
        if self.index + 1 == len(self.stages):
            return False
        self.index += 1
        return True

    def summary(self):
        completed_prefix = 0
        for stop in self.stops:
            if stop["success"] is not True:
                break
            completed_prefix += 1
        failed_index = next((stop["stage_index"] for stop in self.stops if stop["success"] is False), None)
        failed = failed_index is not None
        all_stopped = len(self.stops) == len(self.stages)
        task_success = False if failed else None
        if all_stopped and completed_prefix == len(self.stages):
            task_success = True
        return dict(
            stage_results=deepcopy(self.stops),
            stopped_stages=len(self.stops),
            total_stages=len(self.stages),
            all_stages_stopped=all_stopped,
            completed_prefix=completed_prefix,
            progress_rate=completed_prefix / len(self.stages),
            terminated_on_stage_failure=self.terminated_on_stage_failure,
            failed_stage_index=failed_index,
            stage_stop_radius_m=self.stop_radius_m,
            task_success=task_success,
            **({"effective_termination": "incorrect_stop"} if failed else {}),
            valid_metric_sample=False,
        )


def run_current_reference(episode):
    """Privileged execution check, preserving authored headings and stage STOPs."""
    from LivinPolicyLab.utils.navigation import navigation_result

    executed = set()
    while not episode.is_episode_end():
        episode.get_obs()
        progress = episode.progress
        index = progress.index if progress is not None else 0
        if index in executed:
            action = navigation_result(stop=True)
        else:
            origin = episode.origin
            ox, oy = origin["xyz"][:2]
            yaw = origin["yaw"]
            c, s = math.cos(yaw), math.sin(yaw)
            points = []
            if progress is not None:
                authored = progress.stages[index]["reference_xyyaw"]
            else:
                authored = episode.env.task_data["navigation_stages"][0]["reference_xyyaw"]
            for x, y, heading in authored[1:]:
                dx, dy = x - ox, y - oy
                points.append([c * dx + s * dy, -s * dx + c * dy, heading - yaw])
            if not points:
                raise ValueError("Stage reference has no execution points")
            executed.add(index)
            action = navigation_result(points)
        episode.take_action(action)
