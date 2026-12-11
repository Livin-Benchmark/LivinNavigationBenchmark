"""Rest-to-rest TOPPRA references with body-frame velocity constraints."""

import math

import numpy as np

from env.trajectory_executor.references.geometry import path_parameters, smooth_geometry, world_poses


def body_velocity(velocity, yaw):
    velocity = np.asarray(velocity)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack(
        (c * velocity[..., 0] + s * velocity[..., 1], -s * velocity[..., 0] + c * velocity[..., 1], velocity[..., 2]),
        axis=-1,
    )


def planar_yaw_rate(state):
    """Return the ZYX heading derivative, or None near the pitch singularity."""
    quaternion = np.asarray(state["quaternion_wxyz"], dtype=float)
    omega = np.asarray(state["angular_velocity_body"], dtype=float)
    if quaternion.shape != (4,) or omega.shape != (3,) or not np.isfinite(omega).all():
        raise ValueError("Expected finite quaternion and measured velocities")
    norm = math.hypot(*quaternion)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Expected finite nonzero quaternion")
    qw, qx, qy, qz = quaternion / norm
    cos_pitch = math.hypot(1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy + qw*qz))
    if cos_pitch < 0.1:
        return None
    roll = math.atan2(2 * (qy*qz + qw*qx), 1 - 2 * (qx*qx + qy*qy))
    return (math.sin(roll) * omega[1] + math.cos(roll) * omega[2]) / cos_pitch


def measured_twist(state):
    velocity = np.asarray(state["velocity"], dtype=float)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError("Expected finite measured velocity")
    yaw_rate = planar_yaw_rate(state)
    if yaw_rate is None:
        raise ValueError("Cannot initialize planar reference near pitch singularity")
    return np.r_[velocity[:2], yaw_rate]


def velocity_constraint(bounds):
    from toppra.constraint import JointVelocityConstraint

    class BodyVelocityConstraint(JointVelocityConstraint):
        def compute_constraint_params(self, path, gridpoints):
            class BodyTangent:
                dof = 3

                def __call__(self, positions, order=0):
                    if order != 1:
                        raise ValueError("Velocity constraints require the path derivative")
                    return body_velocity(path(positions, 1), path(positions)[..., 2])

            parameters = list(super().compute_constraint_params(BodyTangent(), gridpoints))
            # A zero pose tangent is a geometric cusp between stationary and
            # moving coordinates. Bound path speed there to avoid an unbounded
            # parameter rate at a physically stationary join.
            stationary = np.linalg.norm(path(gridpoints, 1), axis=1) < 1e-10
            parameters[-1][stationary, 1] = 0.0
            return tuple(parameters)

    return BodyVelocityConstraint(bounds)


def unique_grid(values):
    values = np.sort(np.asarray(values, dtype=float))
    return values[np.r_[True, np.diff(values) > 1e-10]]


def constrained_spline(parameters, geometry):
    """Preserve stationary intervals in one C2 geometric path.

    Ordinary moving paths retain the tested cubic spline. A rotation/translation
    join uses quintic Hermite pieces with zero first/second XY derivatives on
    stationary intervals. This changes geometry, not the executor's state model.
    """
    from scipy.interpolate import BPoly
    import toppra as ta
    from toppra.interpolator import AbstractGeometricPath

    stationary = np.linalg.norm(np.diff(geometry[:, :2], axis=0), axis=1) < 1e-12
    spline = ta.SplineInterpolator(parameters, geometry, bc_type="natural")
    if not stationary.any() or stationary.all():
        return spline, "cubic"
    first = spline(parameters, 1)
    second = spline(parameters, 2)
    # At every stationary interval both endpoint derivatives vanish for each
    # constant coordinate. The Hermite polynomial then stays exactly constant.
    flat = np.abs(np.diff(geometry, axis=0)) < 1e-12
    for index, axes in enumerate(flat):
        first[index : index + 2, axes] = 0.0
        second[index : index + 2, axes] = 0.0
    polynomial = BPoly.from_derivatives(parameters, list(zip(geometry, first, second)))

    class PosePath(AbstractGeometricPath):
        dof = 3
        path_interval = np.array([0.0, 1.0])

        def __call__(self, positions, order=0):
            return polynomial(positions, nu=order)

    return PosePath(), "stationary_constrained_c2_quintic"


class ToppraReference:
    def __init__(self, trajectory, observation_origin, state, config):
        from toppra import algorithm, constraint

        self.original = world_poses(trajectory, observation_origin)
        self.geometry = smooth_geometry(self.original, config.get("geometry_spacing", 0.1))
        self.duration = 0.0
        self.trajectory = None
        self.initialization = dict(geometry_kind="constant", initial_velocity_mode="zero")
        if len(self.geometry) == 1:
            return
        bounds = np.column_stack(
            (config.get("velocity_lower", [-0.5, -0.4, -0.5]), config.get("velocity_upper", [1.0, 0.4, 0.5]))
        )
        acceleration = np.array(
            [config.get("reference_accel_mps2", 0.3) / math.sqrt(2)] * 2
            + [config.get("reference_yaw_accel_rad_s2", 1.5)]
        )
        if (
            bounds.shape != (3, 2)
            or not np.isfinite(bounds).all()
            or not (bounds[:, 0] < 0).all()
            or not (bounds[:, 1] > 0).all()
            or not np.isfinite(acceleration).all()
            or not (acceleration > 0).all()
        ):
            raise ValueError("Invalid TOPPRA velocity or acceleration bounds")
        if np.linalg.norm(self.geometry[0, :2] - np.asarray(state["xyz"])[:2]) > 1e-3:
            raise ValueError("Path must begin at the observation-time base XY")
        self.geometry[0, :2] = state["xyz"][:2]
        self.geometry[0, 2] = state["yaw"] + 2 * math.pi * round((self.geometry[0, 2] - state["yaw"]) / (2 * math.pi))
        parameters = path_parameters(self.geometry)
        # Measurements remain diagnostic data. Each reference starts at rest;
        # neither the physical state nor the follower's previous command is reset.
        measured = measured_twist(state)
        body = body_velocity(measured, self.geometry[0, 2])
        start_rate = 0.0
        path, kind = constrained_spline(parameters, self.geometry)
        grid_count = config.get("toppra_grid_points", 2001)
        if type(grid_count) is not int or grid_count < 3:
            raise ValueError("TOPPRA grid count must be an integer >= 3")
        grid = unique_grid(np.r_[np.linspace(0.0, 1.0, grid_count), parameters])
        from toppra.parametrizer import ParametrizeConstAccel

        class StationaryToppra(algorithm.TOPPRA):
            def _one_step(self, index, next_interval):
                interval = super()._one_step(index, next_interval)
                # Seidel can return [epsilon, 0] for the exact [0, 0]
                # constraint at a geometric cusp. Feeding that inverted
                # interval into the next backward stage causes false
                # infeasibility. Canonicalize this analytically fixed boundary,
                # without relaxing speed bounds or changing measured motion.
                position = self.problem_data.gridpoints[index]
                if (
                    np.isfinite(interval).all()
                    and np.max(abs(interval)) <= 1e-12
                    and np.linalg.norm(self.path(position, 1)) < 1e-10
                ):
                    interval[:] = 0.0
                return interval

        refinements = 0
        for refinements in range(9):
            instance = StationaryToppra(
                [velocity_constraint(bounds), constraint.JointAccelerationConstraint(acceleration)],
                path,
                gridpoints=grid,
                solver_wrapper="seidel",
                parametrizer="ParametrizeConstAccel",
            )
            path_acceleration, path_speed, _ = instance.compute_parameterization(start_rate, 0.0)
            if path_speed is None or not np.isfinite(path_speed).all():
                raise RuntimeError("TOPPRA cannot plan a rest-to-rest reference under current constraints")
            fractions = np.array([0.25, 0.5, 0.75])
            lengths = np.diff(grid)
            positions = (grid[:-1, None] + lengths[:, None] * fractions).ravel()
            speeds_squared = (
                path_speed[:-1, None] ** 2 + 2 * path_acceleration[:, None] * lengths[:, None] * fractions
            ).ravel()
            speeds = np.sqrt(np.maximum(speeds_squared, 0.0))
            derivatives = path(positions, 1)
            velocities = body_velocity(derivatives * speeds[:, None], path(positions)[:, 2])
            accelerations = (
                path(positions, 2) * speeds_squared[:, None]
                + derivatives * np.repeat(path_acceleration, len(fractions))[:, None]
            )
            invalid = (
                (velocities < bounds[:, 0] - 1e-5).any(axis=1)
                | (velocities > bounds[:, 1] + 1e-5).any(axis=1)
                | (abs(accelerations) > acceleration + 1e-4).any(axis=1)
            )
            if not invalid.any():
                self.trajectory = ParametrizeConstAccel(path, grid, path_speed)
                break
            if refinements == 8:
                raise RuntimeError("TOPPRA reference violates between-grid velocity or acceleration bounds")
            grid = unique_grid(np.r_[grid, positions[invalid]])
        self.duration = float(self.trajectory.duration)
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise RuntimeError("TOPPRA returned an invalid duration")
        if not np.allclose(self.trajectory(0.0, 1), np.zeros(3), atol=1e-6):
            raise RuntimeError("TOPPRA reference does not start at zero velocity")
        if not np.allclose(self.trajectory(self.duration, 1), np.zeros(3), atol=1e-6):
            raise RuntimeError("TOPPRA reference does not end at zero velocity")
        diagnostic_positions = np.linspace(0.0, 1.0, 2001)
        baseline = np.column_stack([np.interp(diagnostic_positions, parameters, self.geometry[:, i]) for i in range(3)])
        sampled_xy = path(diagnostic_positions)[:, :2]
        deviation = np.linalg.norm(sampled_xy - baseline[:, :2], axis=1)
        original_deviation = np.full(len(sampled_xy), np.inf)
        for start, end in zip(self.original[:-1, :2], self.original[1:, :2]):
            edge = end - start
            length_squared = edge @ edge
            fraction = (
                np.clip((sampled_xy - start) @ edge / length_squared, 0.0, 1.0)
                if length_squared
                else np.zeros(len(sampled_xy))
            )
            distance = np.linalg.norm(sampled_xy - start - fraction[:, None] * edge, axis=1)
            original_deviation = np.minimum(original_deviation, distance)
        self.initialization = dict(
            geometry_kind=kind,
            initial_velocity_mode="zero",
            max_spline_xy_deviation_m=float(deviation.max()),
            max_original_path_xy_deviation_m=float(original_deviation.max()),
            measured_world_xy_yaw_rate=measured.tolist(),
            measured_body_xy_yaw_rate=body.tolist(),
            start_path_rate=start_rate,
            initial_reference_velocity=self.trajectory(0.0, 1).tolist(),
            final_reference_velocity=self.trajectory(self.duration, 1).tolist(),
            body_velocity_bounds=bounds.tolist(),
            world_acceleration_limits=acceleration.tolist(),
            grid_points=len(grid),
            grid_refinements=refinements,
            duration_s=self.duration,
            original_world_poses=self.original.tolist(),
            smooth_world_poses=self.geometry.tolist(),
        )

    def sample(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Reference elapsed time must be finite and nonnegative")
        if self.trajectory is None:
            return self.geometry[-1].copy(), np.zeros(3), np.zeros(3)
        value = min(elapsed, self.duration)
        pose = np.asarray(self.trajectory(value))
        if elapsed >= self.duration:
            return pose, np.zeros(3), np.zeros(3)
        return pose, np.asarray(self.trajectory(value, 1)), np.asarray(self.trajectory(value, 2))
