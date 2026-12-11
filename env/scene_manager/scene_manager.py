"""Unified USD scene loader and batched PhysX Tensor state manager."""

import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from utils.path import resolve_local_file
from .scene_objects import check_scene_composition, scene_objects


def _current_stage():
    from isaacsim.core.utils.stage import get_current_stage

    return get_current_stage()


class SceneManager:
    """Manage a task-owned USD scene instance and its live PhysX Tensor snapshots.

    Lifecycle:
    1. Pre-play USD phase: ``load_base_scene()`` mounts the source USD into an
       anonymous session sublayer (never dirtying the source asset) and discovers
       objects, target bodies, and dynamic/kinematic rigid bodies directly from
       the composed USD stage. ``apply_task_overrides()`` authors pre-play pose
       overrides into that session layer.
    2. Physics snapshot phase: once PhysX starts, ``capture_initial_state()``
       creates PhysX rigid-body and articulation views and
       snapshots initial world poses and initial 6D velocities on the simulator
       device.
    3. Episode soft-reset phase: ``restore_initial_state()`` writes the cached
       GPU Tensor snapshots (poses and initial velocities) directly back to
       PhysX with zero USD mutations. When called offline (before physics
       capture), it restores the authored USD transforms in the session layer.
    """

    def __init__(
        self,
        num_envs: int = 1,
        device="cpu",
        *,
        stage=None,
        root_path: str = "/World/envs/env_0/Room",
    ):
        self.num_envs = int(num_envs)
        self.device = str(device)
        self.stage = stage if stage is not None else _current_stage()
        self.root_path = root_path
        self.composed_layer = None
        self.layout_manager = None

        self.layer = Sdf.Layer.CreateAnonymous("task-scene.usda")
        self._ensure_session_layer()

        self._loaded = False
        self.objects = {}
        self.target_bodies = {}
        self.dynamic_body_paths = []
        self.kinematic_body_paths = []
        self.rigid_paths = []
        self._base_usd_transforms = {}

        self._physics_captured = False
        self._rigid_states = []
        self._joint_states = []

    def _ensure_session_layer(self):
        layers = self.stage.GetSessionLayer().subLayerPaths
        if self.layer.identifier not in layers:
            layers.insert(0, self.layer.identifier)

    @staticmethod
    def _check_env(env_id):
        if env_id != 0:
            raise ValueError("USD task scenes currently support env_id=0")

    def load_base_scene(self, scene_path, lighting_path=None):
        """Mount a scene USD into the anonymous session layer and index live prims."""
        if self.num_envs != 1:
            raise ValueError("USD task scene loading currently supports num_envs=1")
        if self._loaded:
            self.close()
        if self.stage.GetPrimAtPath(self.root_path):
            raise ValueError(f"Scene root already exists: {self.root_path}")

        scene_path = resolve_local_file(scene_path)
        reference = str(scene_path)
        if lighting_path is not None:
            from .episode_lighting import compose_preset
            self.composed_layer = compose_preset(scene_path, lighting_path)
            reference = self.composed_layer.identifier
        self._ensure_session_layer()
        try:
            with Usd.EditContext(self.stage, self.layer):
                root = UsdGeom.Xform.Define(self.stage, self.root_path).GetPrim()
                root.GetReferences().AddReference(reference)
                # Isaac Lab owns the top-level /physicsScene; deactivate any bundled
                # room PhysicsScene to avoid duplicate physics scenes on the stage.
                room_physics = self.stage.GetPrimAtPath(self.root_path + "/PhysicsScene")
                if room_physics and room_physics.IsA(UsdPhysics.Scene):
                    room_physics.SetActive(False)

            check_scene_composition(root, scene_path)
            self._discover_scene_prims(root)
        except Exception:
            self.close()
            raise
        self._loaded = True

    def _discover_scene_prims(self, root):
        """Index active objects, target bodies, and rigid bodies directly from USD."""
        self.target_bodies = {}
        self.dynamic_body_paths = []
        self.kinematic_body_paths = []
        self._base_usd_transforms = {}

        self.objects = scene_objects(root)
        self.object_categories = {oid: category for oid, prim in self.objects.items()
                                  if (category := prim.GetAttribute("navigation:category").Get())}
        for oid, prim in self.objects.items():
            bodies_prim = prim.GetChild("Bodies")
            if bodies_prim and bodies_prim.IsActive():
                for body_prim in bodies_prim.GetChildren():
                    if body_prim.IsActive():
                        self.target_bodies[(oid, body_prim.GetName())] = str(body_prim.GetPath())
            else:
                self.target_bodies[(oid, "base")] = str(prim.GetPath())

        tracked = {prim.GetPath(): prim for prim in self.objects.values() if prim.IsActive()}
        for prim in Usd.PrimRange(root):
            if not prim.IsActive() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            body = UsdPhysics.RigidBodyAPI(prim)
            if body.GetRigidBodyEnabledAttr().Get() is False:
                continue
            path_str = str(prim.GetPath())
            if body.GetKinematicEnabledAttr().Get():
                self.kinematic_body_paths.append(path_str)
            else:
                self.dynamic_body_paths.append(path_str)
            tracked[prim.GetPath()] = prim

        self.rigid_paths = self.dynamic_body_paths + self.kinematic_body_paths
        for path, prim in tracked.items():
            xform = UsdGeom.Xformable(prim)
            self._base_usd_transforms[path] = (xform.GetLocalTransformation(), xform.GetResetXformStack())

    def get_object(self, object_id, *, env_id=0):
        self._check_env(env_id)
        try:
            return self.objects[object_id]
        except KeyError:
            raise ValueError(f"env {env_id}: unknown object ID {object_id!r}") from None

    @staticmethod
    def _is_multi_body_assembly(prim):
        rigid_bodies = [
            child
            for child in Usd.PrimRange(prim)
            if child.IsActive()
            and child.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(child).GetRigidBodyEnabledAttr().Get() is not False
        ]
        if len(rigid_bodies) > 1:
            return True
        if any(child != prim for child in rigid_bodies):
            # Single-body v2 objects store the rigid body at <obj>/Bodies/base;
            # only reject when there are joints or multiple bodies under Bodies/.
            bodies_prim = prim.GetChild("Bodies")
            if bodies_prim and sum(1 for c in bodies_prim.GetChildren() if c.IsActive()) > 1:
                return True
            joints_prim = prim.GetChild("Joints")
            if joints_prim and any(c.IsActive() for c in joints_prim.GetChildren()):
                return True
        return False

    def apply_task_overrides(self, overrides):
        """Author pre-play absolute scene-frame poses in the session layer."""
        if self._physics_captured:
            raise RuntimeError("apply_task_overrides() must be called before physics state capture")
        prepared = []
        cache = UsdGeom.XformCache()
        root_prim = self.stage.GetPrimAtPath(self.root_path)
        scene_world = cache.GetLocalToWorldTransform(root_prim)
        for env_id, rows in overrides.items():
            self._check_env(env_id)
            seen = set()
            for row in rows:
                object_id = row["id"]
                if object_id in seen:
                    raise ValueError(f"env {env_id}: repeated object ID {object_id!r}")
                seen.add(object_id)
                prim = self.get_object(object_id, env_id=env_id)
                unsupported = row.keys() - {"id", "initial_pose"}
                if unsupported:
                    raise ValueError(f"{object_id}: unsupported override fields {sorted(unsupported)}")
                if "initial_pose" not in row:
                    continue
                if self._is_multi_body_assembly(prim):
                    raise ValueError(f"{object_id}: assembly pose overrides are not implemented")
                pose = row["initial_pose"]
                if set(pose) != {"position", "orientation_xyzw"}:
                    raise ValueError(f"{object_id}: initial_pose requires position and orientation_xyzw")
                position, quaternion = pose["position"], pose["orientation_xyzw"]
                if len(position) != 3 or len(quaternion) != 4 or not all(
                    isinstance(x, (int, float)) and math.isfinite(x) for x in [*position, *quaternion]
                ):
                    raise ValueError(f"{object_id}: invalid pose")
                q = Gf.Quatd(quaternion[3], Gf.Vec3d(*quaternion[:3]))
                if abs(q.GetLength() - 1.0) > 1e-5:
                    raise ValueError(f"{object_id}: orientation must be a unit quaternion")
                # For v2 objects whose rigid body lives at Bodies/base, move the
                # rigid body prim itself so PhysX picks up the authored pose cleanly.
                target_prim = prim
                bodies_prim = prim.GetChild("Bodies")
                if bodies_prim and bodies_prim.GetChild("base") and bodies_prim.GetChild("base").HasAPI(UsdPhysics.RigidBodyAPI):
                    target_prim = bodies_prim.GetChild("base")
                parent_world = cache.GetLocalToWorldTransform(target_prim.GetParent())
                scale = Gf.Transform(cache.GetLocalToWorldTransform(target_prim) * scene_world.GetInverse()).GetScale()
                target = Gf.Transform()
                target.SetTranslation(Gf.Vec3d(*position))
                target.SetRotation(Gf.Rotation(q))
                target.SetScale(scale)
                prepared.append((target_prim, target.GetMatrix() * scene_world * parent_world.GetInverse()))

        with Usd.EditContext(self.stage, self.layer):
            for prim, transform in prepared:
                self._set_transform(prim, transform)

    @staticmethod
    def _set_transform(prim, transform, reset_xform_stack=False):
        xform = UsdGeom.Xformable(prim)
        attr = prim.GetAttribute("xformOp:transform")
        op = UsdGeom.XformOp(attr) if attr else xform.AddTransformOp()
        xform.SetXformOpOrder([op], resetXformStack=reset_xform_stack)
        op.Set(transform)

    def capture_initial_state(self, device=None, *, dynamic_paths=None, kinematic_paths=None, zero_velocities: bool = False):
        """Initialize batched PhysX views and snapshot initial poses and velocities.

        Call once after the simulation starts (and after any one-time task
        initialization). Subsequent ``restore_initial_state()`` calls write
        these cached tensors directly back to PhysX without touching USD.
        """
        from isaacsim.core.simulation_manager import SimulationManager
        import torch

        if dynamic_paths is not None:
            self.dynamic_body_paths = list(dynamic_paths)
        if kinematic_paths is not None:
            self.kinematic_body_paths = list(kinematic_paths)
        self.rigid_paths = self.dynamic_body_paths + self.kinematic_body_paths

        self._rigid_states.clear()
        self._joint_states.clear()
        links = set()
        sim_view = SimulationManager.get_physics_sim_view()
        for path in self.rigid_paths:
            prim = self.stage.GetPrimAtPath(path)
            if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                continue
            if prim.GetAttribute("physxArticulation:articulationEnabled").Get() is False:
                continue
            view = sim_view.create_articulation_view(path)
            # Child links are restored through the articulation joint state.
            links.update(view.link_paths[0][1:])
            if view.max_dofs:
                positions = view.get_dof_positions().clone()
                velocities = view.get_dof_velocities().clone()
                indices = torch.arange(view.count, dtype=torch.int32, device=velocities.device)
                if zero_velocities:
                    view.set_dof_velocities(velocities.zero_(), indices)
                self._joint_states.append((view, positions.to(device), velocities.to(device), indices))

        for paths, dynamic in ((self.dynamic_body_paths, True), (self.kinematic_body_paths, False)):
            bodies = [path for path in paths if path not in links]
            if not bodies:
                continue
            view = sim_view.create_rigid_body_view(bodies)
            if set(view.prim_paths) != set(bodies):
                raise ValueError(f"Scene bodies missing from PhysX: {sorted(set(bodies) - set(view.prim_paths))}")
            poses = view.get_transforms().clone()
            indices = torch.arange(view.count, dtype=torch.int32, device=poses.device)
            velocities = view.get_velocities().clone() if dynamic else None
            if dynamic and zero_velocities:
                view.set_velocities(velocities.zero_(), indices)
            self._rigid_states.append((view, poses.to(device), velocities.to(device) if dynamic else None, indices))

        self._physics_captured = True

    def restore_initial_state(self, env_ids):
        """Restore initial scene state.

        - Live simulation (after ``capture_initial_state()``): writes cached
          poses and initial 6D velocities directly via batched PhysX Tensor
          views, without touching USD or static colliders.
        - Offline USD mode (before physics capture): restores base USD
          transforms in the session layer, preserving ``resetXformStack``.
        """
        for env_id in env_ids:
            self._check_env(env_id)
        if not env_ids:
            return

        if self._physics_captured:
            for view, poses, velocities, indices in self._rigid_states:
                view.set_transforms(poses.to(indices.device), indices)
                if velocities is not None:
                    view.set_velocities(velocities.to(indices.device), indices)
            for view, positions, velocities, indices in self._joint_states:
                view.set_dof_positions(positions.to(indices.device), indices)
                view.set_dof_velocities(velocities.to(indices.device), indices)
            return

        with Usd.EditContext(self.stage, self.layer):
            for path, (transform, reset_stack) in self._base_usd_transforms.items():
                prim = self.stage.GetPrimAtPath(path)
                if prim and prim.IsValid():
                    self._set_transform(prim, transform, reset_stack)

    def rebind_stage(self, stage=None):
        """Bind this manager to a newly created USD stage after an in-process reset."""
        self.stage = stage if stage is not None else _current_stage()
        self.layer = Sdf.Layer.CreateAnonymous("task-scene.usda")
        self._ensure_session_layer()

    def close(self, *, discard_stage=False):
        """Release views; remove owned prims only if their stage will survive."""
        if self._loaded and not discard_stage:
            with Usd.EditContext(self.stage, self.stage.GetRootLayer()):
                self.stage.RemovePrim(self.root_path)
        self._loaded = False
        self.composed_layer = None
        if not discard_stage:
            layers = self.stage.GetSessionLayer().subLayerPaths
            if self.layer.identifier in layers:
                layers.remove(self.layer.identifier)
            self.layer.Clear()
        else:
            self.layer = self.stage = None
        self._physics_captured = False
        self._rigid_states.clear()
        self._joint_states.clear()
        self.objects.clear()
        self.target_bodies.clear()
        self.dynamic_body_paths.clear()
        self.kinematic_body_paths.clear()
        self.rigid_paths.clear()
        self._base_usd_transforms.clear()
