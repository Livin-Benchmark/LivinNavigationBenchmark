"""Deployment and inference interface for the Unitree RL Lab velocity policy."""

from env.trajectory_executor.policies.contract import PolicyDescription
from env.trajectory_executor.policies.unitree.config import JOINT_NAMES, load_deployment, robot_parameters


def describe(config):
    deployment = load_deployment(config)
    ranges = deployment["commands"]["base_velocity"]["ranges"]
    return PolicyDescription(
        command_space="velocity", robots=("g1",), joint_names=tuple(JOINT_NAMES),
        control_dt=float(deployment["step_dt"]), robot_parameters=robot_parameters(config, deployment=deployment),
        command_bounds=[ranges[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")],
    )


def create(config, robot_info, inputs):
    from env.trajectory_executor.policies.unitree.policy import UnitreePolicy

    return UnitreePolicy(config, robot_info)
