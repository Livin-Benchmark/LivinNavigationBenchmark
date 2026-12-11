from collections.abc import Mapping
import os

from omegaconf import OmegaConf
import yaml

from utils.path import ROOT_DIR

ENV_CONFIG_PATH = ROOT_DIR / "env_cfg"
DEFAULT_NAV_CAMERA = "navigation"
DEFAULT_FOLLOWER = "pure_p"
DEFAULT_LOCOMOTION_POLICY = "g1_groot_wbc"
DEFAULT_EXECUTOR = "default"


_COMPONENTS = ("robot", "camera", "trajectory_executor", "follower", "locomotion_policy")


def load_component_config(component, config_name):
    if component not in _COMPONENTS:
        raise ValueError(f"{ENV_CONFIG_PATH}: unsupported component {component!r}")
    if not isinstance(config_name, str) or not config_name.strip() or any(c in config_name for c in "/\\."):
        raise ValueError(f"{ENV_CONFIG_PATH}/{component}: expected a configuration name without path or extension, got {config_name!r}")
    directory = component
    if component in ("follower", "locomotion_policy"):
        directory = os.path.join("trajectory_executor", component)
    path = os.path.join(ENV_CONFIG_PATH, directory, config_name + ".yml")
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: YAML top level must be a mapping")
    return OmegaConf.create(data)
