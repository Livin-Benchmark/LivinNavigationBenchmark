"""Sample a shared TOPPRA reference directly into world pelvis pose windows."""

import math

from env.trajectory_executor.commands import RootPoseWindow
from env.trajectory_executor.policies.contract import RootReferenceRequirements


class ToppraRootFollower:
    command_space = "root_pose_window"
    uses_yaw = True
    requires_stationary = True

    def __init__(self, config, control_dt):
        self.config = config
        self.control_dt = float(control_dt)
        if not math.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError("Invalid root reference control period")
        self.requirements = RootReferenceRequirements(**config["root_reference"])
        self.floor_z = config.get("reference_floor_z")
        if self.floor_z is not None and (type(self.floor_z) not in (int, float) or not math.isfinite(self.floor_z)):
            raise ValueError("Root reference floor height must be finite")
        self.reference = None
        self.initial_pose = None

    def reset(self, state):
        self.target = self.reference = None
        self.initial_pose = [float(state["xyz"][0]), float(state["xyz"][1]), float(state["yaw"])]

    def _window(self, poses):
        if self.floor_z is None:
            raise ValueError("Root reference requires the actual runtime floor height")
        height = self.floor_z + self.requirements.height_above_floor
        return RootPoseWindow(
            self.requirements.offsets_seconds,
            tuple((float(x), float(y), height) for x, y, _ in poses),
            tuple((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)) for _, _, yaw in poses),
        )

    def idle(self, state):
        if self.initial_pose is None:
            self.reset(state)
        return self._window([self.initial_pose] * len(self.requirements.offsets_seconds))

    def set_path(self, trajectory, origin, state):
        from env.trajectory_executor.references.toppra import ToppraReference

        self.reference = ToppraReference(trajectory, origin, state, self.config)
        self.target = self.reference.sample(self.reference.duration)[0]
        return dict(event="trajectory_reference", follower="toppra_root", trajectory=trajectory,
                    observation_origin=list(origin), geometry=self.reference.geometry.tolist(),
                    initialization=self.reference.initialization,
                    root_reference=dict(offsets_seconds=list(self.requirements.offsets_seconds),
                                        height_above_floor=self.requirements.height_above_floor))

    def ready(self, elapsed):
        return elapsed >= self.reference.duration

    def advance(self, state, elapsed):
        # ToppraReference.sample clamps each future time to the endpoint. Holding
        # the endpoint continues until shared executor tolerances/budgets decide.
        return self._window([self.reference.sample(elapsed + dt)[0]
                             for dt in self.requirements.offsets_seconds])
