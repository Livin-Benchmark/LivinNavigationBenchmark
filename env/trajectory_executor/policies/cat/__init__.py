"""Deployment and inference interface for the CAT point-goal policy."""

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from env.trajectory_executor.policies.cat.config import body_sites, load_deployment, robot_parameters
from env.trajectory_executor.policies.contract import PolicyDescription


def describe(config):
    return PolicyDescription(
        command_space="point_goal", robots=("g1",), joint_names=tuple(JOINT_NAMES),
        control_dt=float(load_deployment(config)["ctrl_dt"]), robot_parameters=robot_parameters(config),
        body_names=tuple(dict.fromkeys(name for name, _ in body_sites(config))),
        scene_inputs=("collision_voxels",),
    )


def create(config, robot_info, inputs):
    from env.trajectory_executor.policies.cat.policy import CatPolicy

    return CatPolicy(config, robot_info, inputs["collision_voxels"])
