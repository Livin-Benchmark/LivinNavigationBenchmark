"""Follower selection and command compatibility, independent of robot selection."""

from importlib import import_module

import numpy as np

from utils.pipeline_utils import DEFAULT_FOLLOWER, load_component_config

FOLLOWERS = {
    "pure_p": ("env.trajectory_executor.path_followers.pure_p", "PurePFollower"),
    "toppra_p": ("env.trajectory_executor.path_followers.p", "ToppraPFollower"),
    "dynamic_goal": ("env.trajectory_executor.path_followers.dynamic_goal", "DynamicGoalFollower"),
    "toppra_root": ("env.trajectory_executor.path_followers.root", "ToppraRootFollower"),
}


def follower_type(config):
    name = config["name"]
    if name not in FOLLOWERS:
        raise ValueError(f"Unsupported trajectory follower: {name!r}")
    module, symbol = FOLLOWERS[name]
    return getattr(import_module(module), symbol)


def resolve_follower_config(config, policy):
    result = dict(config)
    # The standalone Python API accepts overrides on the default follower.
    # Named YAMLs are required to declare their adapter by resolve_execution.
    if "name" not in result:
        result = {**load_component_config("follower", DEFAULT_FOLLOWER), **result}
    follower = follower_type(result)
    if follower.command_space != getattr(policy, "command_space", "velocity"):
        raise ValueError(f"Follower {result['name']!r} does not match the policy command space")
    if follower.command_space == "root_pose_window":
        from env.trajectory_executor.policies.contract import RootReferenceRequirements

        requirements = getattr(policy, "root_reference", None)
        if not isinstance(requirements, RootReferenceRequirements):
            raise ValueError("Root-pose policy must describe its reference sampling requirements")
        result["root_reference"] = dict(offsets_seconds=list(requirements.offsets_seconds),
                                        height_above_floor=requirements.height_above_floor)
        # Description-time validation has no scene yet. Runtime policy supplies
        # the actual task floor; never infer it from the moving robot's height.
        result["reference_floor_z"] = getattr(policy, "floor_z", None)
    bounds = getattr(policy, "command_bounds", None)
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        lower = np.asarray(result.get("velocity_lower", [-0.5, -0.4, -0.5]), dtype=float)
        upper = np.asarray(result.get("velocity_upper", [1.0, 0.4, 0.5]), dtype=float)
        if (lower.shape != (3,) or upper.shape != (3,) or bounds.shape != (3, 2)
                or not np.isfinite(np.r_[lower, upper, bounds.ravel()]).all()
                or np.any(lower >= 0) or np.any(upper <= 0)
                or np.any(bounds[:, 0] >= 0) or np.any(bounds[:, 1] <= 0)):
            raise ValueError("Invalid executor or policy velocity bounds")
        result["velocity_lower"] = np.maximum(lower, bounds[:, 0]).tolist()
        result["velocity_upper"] = np.minimum(upper, bounds[:, 1]).tolist()
    return result


def create_follower(config, control_dt, policy):
    resolved = resolve_follower_config(config, policy)
    return follower_type(resolved)(resolved, control_dt)
