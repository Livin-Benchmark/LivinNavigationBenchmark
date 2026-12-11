"""Environment-owned input providers requested by deployment descriptions."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class SceneInput:
    create: Callable
    scene_queries: bool = False


def collision_voxels(robot_manager):
    from isaaclab.sim import find_matching_prim_paths

    from env.scene_manager.collision_voxels import CollisionVoxels

    entity = robot_manager.robot_key[0]
    # Articulation roots can be links such as pelvis. Exclude the whole asset.
    return CollisionVoxels(find_matching_prim_paths(entity.cfg.prim_path))


INPUTS = {"collision_voxels": SceneInput(collision_voxels, scene_queries=True)}


def resolve_scene_inputs(names):
    unknown = set(names) - INPUTS.keys()
    if unknown:
        raise ValueError(f"Unsupported policy scene inputs: {sorted(unknown)}")
    return {name: INPUTS[name] for name in names}
