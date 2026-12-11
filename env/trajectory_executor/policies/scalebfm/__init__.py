"""Simulation-free ScaleBFM Root-mode deployment and lazy runtime creation."""

from env.trajectory_executor.policies.contract import PolicyDescription
from env.trajectory_executor.policies.scalebfm.config import load_deployment


def describe(config):
    deployment = load_deployment(config)
    return PolicyDescription(command_space="root_pose_window", robots=("g1",),
                             joint_names=deployment["joint_names"], control_dt=deployment["control_dt"],
                             robot_parameters=deployment["robot_parameters"],
                             root_reference=deployment["root_reference"])


def create(config, robot_info, inputs):
    from env.trajectory_executor.policies.scalebfm.policy import ScaleBFMRootPolicy

    return ScaleBFMRootPolicy(config, robot_info)
