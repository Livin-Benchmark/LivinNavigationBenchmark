"""Holosoma G1 velocity control, with checkpoint-specific gains and ranges."""

from env.trajectory_executor.policies.contract import PolicyDescription
from env.trajectory_executor.policies.holosoma.config import CONTROL_DT, load_deployment


def describe(config):
    deployment = load_deployment(config)
    return PolicyDescription(
        command_space="velocity", robots=("g1",), joint_names=deployment["joint_names"],
        control_dt=CONTROL_DT, robot_parameters=deployment["robot_parameters"],
        command_bounds=deployment["command_bounds"],
    )


def create(config, robot_info, inputs):
    from env.trajectory_executor.policies.holosoma.policy import HolosomaPolicy

    return HolosomaPolicy(config, robot_info)
