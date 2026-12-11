"""Lazy policy adapters: describe deployment requirements, then create inference."""

from importlib import import_module

ADAPTERS = {
    "unitree_lab": "env.trajectory_executor.policies.unitree",
    "groot_wbc": "env.trajectory_executor.policies.groot_wbc",
    "cat": "env.trajectory_executor.policies.cat",
    "holosoma": "env.trajectory_executor.policies.holosoma",
    "scalebfm": "env.trajectory_executor.policies.scalebfm",
}


def policy_adapter(config):
    name = config.get("name")
    if name not in ADAPTERS:
        raise ValueError(f"Unsupported locomotion policy: {name!r}")
    return import_module(ADAPTERS[name])


def describe_policy(config):
    return policy_adapter(config).describe(config)


def policy_control_dt(config):
    return describe_policy(config).control_dt


def robot_parameters(config):
    return describe_policy(config).robot_parameters


def create_policy(config, robot_info, *, scene_inputs=None):
    return policy_adapter(config).create(config, robot_info, scene_inputs or {})
