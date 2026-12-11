"""Serializable episode conditions, independent of model/global random streams."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import yaml

from utils.task_metadata import published_sampling_namespace

def seed_episode(seed):
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a uint32")
    return seed

ROOT = Path(__file__).resolve().parents[2]


def episode_rng(identity, domain):
    payload = json.dumps([identity, domain], sort_keys=True, separators=(",", ":")).encode()
    return np.random.default_rng(int.from_bytes(payload, "big"))


def load_conditions(path=None):
    path = Path(path) if path else ROOT / "env_cfg/navigation/random.yml"
    return yaml.safe_load(path.read_text())


def parse_conditions(config):
    allowed = {"version", "heading_delta_degrees", "light_intensity_scale", "light_paths", "render_settings"}
    optional = {"white_light_temperature_kelvin", "position_randomization", "light_intensity_scope"}
    if not isinstance(config, dict) or not allowed <= set(config) or set(config) - allowed - optional:
        raise ValueError(f"Episode conditions require {sorted(allowed)}; optional fields: {sorted(optional)}")
    if config["version"] != "livin-episode-v1":
        raise ValueError("Unsupported episode conditions version")
    if config.get("light_intensity_scope", "all_active") not in ("all_active", "white_with_colored_fallback"):
        raise ValueError("Invalid light_intensity_scope")
    for key in ("heading_delta_degrees", "light_intensity_scale"):
        bounds = config[key]
        if not isinstance(bounds, list) or len(bounds) != 2 or not all(
                type(x) in (int, float) and math.isfinite(x) for x in bounds) or bounds[0] > bounds[1]:
            raise ValueError(f"Invalid range: {key}")
    if config["heading_delta_degrees"][0] < -180 or config["heading_delta_degrees"][1] > 180:
        raise ValueError("Heading offsets must be within [-180, 180]")
    if config["light_intensity_scale"][0] <= 0:
        raise ValueError("Light intensity scales must be positive")
    temperature = config.get("white_light_temperature_kelvin")
    if temperature is not None and (not isinstance(temperature, list) or len(temperature) != 2
            or not all(type(v) in (int, float) and math.isfinite(v) for v in temperature)
            or not 1000 <= temperature[0] <= temperature[1] <= 10000):
        raise ValueError("white_light_temperature_kelvin must be null or an ordered range within [1000, 10000]")
    paths = config["light_paths"]
    if not isinstance(paths, list) or any(not isinstance(x, str) or not x.startswith("/") for x in paths):
        raise ValueError("light_paths must contain absolute scene-relative USD paths")
    if not isinstance(config["render_settings"], dict):
        raise ValueError("render_settings must be a mapping")
    for key, value in config["render_settings"].items():
        if not key.startswith("/rtx/") or type(value) not in (bool, int, float, str):
            raise ValueError("Only scalar /rtx/ rendering settings are supported")
    if config["render_settings"].get("/rtx/post/histogram/enabled") is not False:
        raise ValueError("Episode conditions require fixed exposure (histogram disabled)")
    from .spawn import position_config

    parsed = deepcopy(config)
    parsed["position_randomization"] = position_config(config)
    return parsed


def resolve_conditions(task, seed, config):
    config = parse_conditions(config)
    identity = dict(seed=seed, task_id=task.get("task_id"), repeat_index=0,
                    dataset_version=published_sampling_namespace(task.get("task_id")),
                    version=config["version"])

    def sample(domain, bounds):
        return float(episode_rng(identity, domain).uniform(*bounds))

    yaw = float(task["start_yaw_degrees"])
    if not math.isfinite(yaw):
        raise ValueError("Nonfinite task heading")
    delta = sample("heading", config["heading_delta_degrees"])
    return dict(identity=identity, config=config,
                baseline_yaw_degrees=yaw, delta_yaw_degrees=delta,
                resolved_yaw_degrees=(yaw + delta + 180) % 360 - 180,
                light_intensity_scale=sample("lighting", config["light_intensity_scale"]),
                white_light_temperature_kelvin=(sample("white-light-temperature", config["white_light_temperature_kelvin"])
                    if config.get("white_light_temperature_kelvin") is not None else None))
