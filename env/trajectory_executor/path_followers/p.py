"""Reference velocity feedforward and proportional pose feedback."""

import math

import numpy as np


def angle_error(target, current):
    return math.atan2(math.sin(target - current), math.cos(target - current))


class PPathFollower:
    def __init__(self, config, control_dt):
        self.control_dt = float(control_dt)
        self.update_dt = float(config.get("update_dt", 0.1))
        self.kp = float(config.get("kp", 1.2))
        self.yaw_kp = float(config.get("yaw_kp", 1.2))
        self.lower = np.asarray(config.get("velocity_lower", [-0.5, -0.4, -0.5]), dtype=float)
        self.upper = np.asarray(config.get("velocity_upper", [1.0, 0.4, 0.5]), dtype=float)
        self.acceleration = np.asarray(config.get("command_acceleration", [0.6, 0.6, 1.0]), dtype=float)
        if (
            not all(
                math.isfinite(value) and value > 0 for value in (self.control_dt, self.update_dt, self.kp, self.yaw_kp)
            )
            or not self.lower.shape == self.upper.shape == self.acceleration.shape == (3,)
            or not np.isfinite(np.r_[self.lower, self.upper, self.acceleration]).all()
            or not (self.lower < 0).all()
            or not (self.upper > 0).all()
            or not (self.acceleration > 0).all()
        ):
            raise ValueError("Invalid P follower timing, gains or command bounds")
        ratio = self.update_dt / self.control_dt
        if ratio < 1 or not math.isclose(ratio, round(ratio)):
            raise ValueError("P update duration must contain whole control steps")
        self.previous = np.zeros(3)
        self.heading = None
        self.last_elapsed = None
        self.next_update = 0.0
        self.world_velocity = np.zeros(2)
        self.omega = 0.0
        self.diagnostics = {}

    def reset(self, state):
        self.target = self.reference = None
        self.previous[:] = 0.0
        self.heading = float(state["yaw"])
        self.last_elapsed = None
        self.next_update = 0.0
        self.world_velocity[:] = 0.0
        self.omega = 0.0
        self.diagnostics = {}

    def command(self, pose, velocity, state, elapsed):
        pose = np.asarray(pose, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        if (
            pose.shape != (3,)
            or velocity.shape != (3,)
            or not np.isfinite(np.r_[pose, velocity]).all()
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError("Invalid P follower reference or elapsed time")
        yaw = float(state["yaw"])
        position = np.asarray(state["xyz"], dtype=float)[:2]
        if not math.isfinite(yaw) or not np.isfinite(position).all():
            raise ValueError("Invalid measured planar pose")
        if elapsed == 0.0 or self.last_elapsed is None or elapsed < self.last_elapsed:
            self.next_update = elapsed
        if elapsed + 1e-8 >= self.next_update:
            self.world_velocity = velocity[:2] + self.kp * (pose[:2] - position)
            # Use the same reference for yaw feedback and yaw-rate feedforward.
            # Output velocity/acceleration limits below bound the combined command.
            self.heading = float(pose[2])
            self.omega = float(velocity[2]) + self.yaw_kp * angle_error(self.heading, yaw)
            self.next_update = elapsed + self.update_dt
        c, s = math.cos(yaw), math.sin(yaw)
        raw = np.array(
            [
                c * self.world_velocity[0] + s * self.world_velocity[1],
                -s * self.world_velocity[0] + c * self.world_velocity[1],
                self.omega,
            ]
        )
        bounded = np.clip(raw, self.lower, self.upper)
        command = self.previous + np.clip(
            bounded - self.previous, -self.acceleration * self.control_dt, self.acceleration * self.control_dt
        )
        self.previous = command.copy()
        self.last_elapsed = elapsed
        self.diagnostics = dict(
            raw_command_body=raw.tolist(),
            bounded_command_body=bounded.tolist(),
            command_velocity_body=command.tolist(),
            heading=self.heading,
        )
        return command


class ToppraPFollower(PPathFollower):
    command_space = "velocity"
    uses_yaw = True
    requires_stationary = True
    reference = None

    def idle(self, state):
        return np.zeros(3)

    def set_path(self, trajectory, origin, state):
        from env.trajectory_executor.references.toppra import ToppraReference

        if self.reference is None:
            self.reset(state)
        self.reference = ToppraReference(trajectory, origin, state, self.config)
        self.target = self.reference.sample(self.reference.duration)[0]
        return dict(event="trajectory_reference", trajectory=trajectory,
                    observation_origin=list(origin), geometry=self.reference.geometry.tolist(),
                    initialization=self.reference.initialization)

    def __init__(self, config, control_dt):
        super().__init__(config, control_dt)
        self.config = config

    def ready(self, elapsed):
        return elapsed >= self.reference.duration

    def advance(self, state, elapsed):
        pose, velocity, _ = self.reference.sample(elapsed)
        return self.command(pose, velocity, state, elapsed)
