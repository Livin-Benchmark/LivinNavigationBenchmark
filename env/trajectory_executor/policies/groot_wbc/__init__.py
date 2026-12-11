"""Deployment and inference interface for GR00T Decoupled WBC."""

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from env.trajectory_executor.policies.contract import PolicyDescription
from env.trajectory_executor.policies.groot_wbc.config import load_policy_config, robot_parameters


def describe(config):
    deployment = load_policy_config(config)
    return PolicyDescription(
        command_space="velocity", robots=("g1",), joint_names=tuple(JOINT_NAMES),
        control_dt=float(deployment["simulation_dt"]) * int(deployment["control_decimation"]),
        robot_parameters=robot_parameters(config, deployment),
    )


def create(config, robot_info, inputs):
    from env.trajectory_executor.policies.groot_wbc.policy import GrootWbcPolicy

    return GrootWbcPolicy(config, robot_info)
