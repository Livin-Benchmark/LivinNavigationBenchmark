"""Resolve policy-owned observations against benchmark camera specifications."""

from copy import deepcopy

from utils.pipeline_utils import DEFAULT_NAV_CAMERA, load_component_config

from LivinPolicyLab.utils.observation_config import policy_observations


def select_cameras(names, config_name=DEFAULT_NAV_CAMERA, fields=(), *, observations=None):
    requirements = policy_observations(
        {"observations": observations} if observations is not None
        else {"cameras": names, "camera_fields": fields})["cameras"]
    return camera_config_from_views(requirements, config_name)


def camera_config_from_views(requirements, config_name):
    from omegaconf import OmegaConf

    catalog = OmegaConf.to_container(load_component_config("camera", config_name), resolve=True)
    capture_config = OmegaConf.to_container(load_component_config("camera", "capture"), resolve=True)
    available = {name for name, value in catalog.items() if isinstance(value, dict) and "camera" in value}
    unknown = set(requirements) - available
    if unknown:
        raise ValueError(f"Unknown cameras {sorted(unknown)}; available cameras: {sorted(available)}")
    selected = {name: deepcopy(value) for name, value in catalog.items() if name not in available}
    # Output requirements come exclusively from the policy. The catalog supplies
    # mount poses and physical camera specifications, not input preprocessing.
    selected.pop("depth", None)
    selected["annotator"] = {}
    for name, view in requirements.items():
        selected[name] = deepcopy(catalog[name])
        selected[name].pop("depth", None)
        selected[name].update(deepcopy(view))
        capture = {"enabled": True}
        for field in view["fields"]:
            capture.update(deepcopy(capture_config["fields"].get(field, {})))
        selected["annotator"][name] = capture
    return selected
