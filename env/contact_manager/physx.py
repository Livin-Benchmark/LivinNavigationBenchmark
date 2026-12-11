"""PhysX report adapter; import only after SimulationApp starts."""

from pathlib import Path

from .monitor import ContactMonitor


def scene_collider_map(stage, objects, robot_root, sole_paths, ground_paths):
    """Resolve exact collider paths, including instance proxies and static shapes."""
    from pxr import Usd, UsdPhysics

    mapping = {}
    errors = []
    roots = sorted(
        ((path, oid) for oid, obj in objects.items() for path in {obj.usd_prim_path, *obj.body_paths.values()}),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        path = str(prim.GetPath())
        if path.startswith(robot_root + "/"):
            body = prim
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if not body:
                errors.append("robot_collider_without_body:" + path)
                continue
            mapping[path] = dict(
                kind="robot", env_id=0, robot_id="robot0", body=str(body.GetPath()), sole=path in sole_paths
            )
            continue
        owner = next((oid for root, oid in roots if path == root or path.startswith(root + "/")), None)
        if owner is None:
            errors.append("unmapped_scene_collider:" + path)
            continue
        obj = objects[owner]
        body = next(
            (
                name
                for name, root in sorted(obj.body_paths.items(), key=lambda x: len(x[1]), reverse=True)
                if path == root or path.startswith(root + "/")
            ),
            None,
        )
        ancestor = prim
        while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
            ancestor = ancestor.GetParent()
        # A disabled RigidBodyAPI still defines the aggregate static actor.
        # Filtering its child shapes on GPU is unsupported; filter the actor.
        actor_path = str(ancestor.GetPath()) if ancestor else path
        mapping[path] = dict(
            kind="ground" if path in ground_paths else "obstacle",
            env_id=0,
            object_id=owner,
            body=body,
            actor_path=actor_path,
        )
    for label, paths in [("sole", sole_paths), ("ground", ground_paths)]:
        if not paths:
            errors.append("missing_" + label + "_mapping")
        for path in sorted(paths):
            if path not in mapping:
                errors.append("missing_" + label + "_collider:" + path)
    if not any(row["kind"] == "robot" for row in mapping.values()):
        errors.append("missing_robot_colliders")
    return mapping, errors


class PhysxContactMonitor(ContactMonitor):
    MAX_PENDING_REPORTS = 1000000

    def __init__(self, stage, colliders, *, robot_root, record=None):
        import carb.settings
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema, UsdUtils

        self.settings = carb.settings.get_settings()
        self.previous_disable_processing = self.settings.get("/physics/disableContactProcessing")
        # Isaac Lab disables contact processing by default; ContactReportAPI
        # alone does not turn it back on (ContactSensor does the same opt-in).
        self.settings.set_bool("/physics/disableContactProcessing", False)
        super().__init__(colliders, record=record)
        self.report_headers = 0
        self.report_stage_ids = set()
        self.robot_root = robot_root
        self.stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        self.pending = []
        self.subscription = None
        import omni.kit.app

        # Pop subscriptions run when pumped on the simulation thread. A global
        # carb Python logger can deadlock PhysX worker initialization/shutdown.
        self.log_stream = omni.kit.app.get_app().get_log_event_stream()
        self.log_stream.pump()
        self.log_subscription = self.log_stream.create_subscription_to_pop(
            self._log_event, name="navigation contact diagnostics"
        )
        # Author only in the runtime session layer, never in source assets.
        from pxr import Usd

        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for body in sorted({r["body"] for r in colliders.values() if r["kind"] == "robot"}):
                api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(body))
                api.CreateThresholdAttr(0.0)
        try:
            self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._receive)
        except Exception as exc:
            self.invalidate("contact_subscription_failed:" + str(exc))

    def _log_event(self, event):
        if self.finished:
            return
        import carb.logging

        payload = event.payload
        message = str(payload.get("message", ""))
        text = message.lower()
        source = str(payload.get("source", "")).lower()
        level = payload.get("level", 0)
        unsupported = "gpu contact filter" in text and "not supported" in text
        overflow = ("contact" in text or "pair" in text) and any(
            word in text for word in ("overflow", "capacity", "dropped", "discard")
        )
        if (level >= carb.logging.LEVEL_WARN and (unsupported or overflow)) or (
            level >= carb.logging.LEVEL_ERROR and "physx" in source
        ):
            self.invalidate("physics_contact_diagnostic:" + message)

    def _poll_diagnostics(self):
        stream = getattr(self, "log_stream", None)
        if stream is not None:
            stream.pump()

    def finish_episode(self):
        if not self.finished:
            self._poll_diagnostics()
        return super().finish_episode()

    def _receive(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools

        states = {
            ContactEventType.CONTACT_FOUND: "found",
            ContactEventType.CONTACT_PERSIST: "persists",
            ContactEventType.CONTACT_LOST: "lost",
        }
        if self.finished:
            return
        try:
            for header in headers:
                self.report_headers += 1
                self.report_stage_ids.add(int(header.stage_id))
                if int(header.stage_id) != self.stage_id:
                    continue
                a, b = (str(PhysicsSchemaTools.intToSdfPath(value)) for value in (header.collider0, header.collider1))
                if not any(path.startswith(self.robot_root + "/") for path in (a, b)):
                    continue
                for path in (a, b):
                    if path not in self.colliders:
                        self.invalidate("unmapped_collider:" + path)
                if len(self.pending) >= self.MAX_PENDING_REPORTS:
                    self.invalidate("contact_report_buffer_overflow")
                    return
                self.pending.append((states[header.type], a, b))
        except Exception as exc:
            self.invalidate("contact_decode_failed:" + str(exc))

    def before_physics_step(self):
        pass

    def after_physics_step(self, *, time, physics_step):
        # Physics-only simulate/fetch_results may not dispatch Kit callbacks.
        # Read this step's report buffer when no callback delivered it.
        if not self.pending and not self.finished:
            from omni.physx import get_physx_simulation_interface

            try:
                self._receive(*get_physx_simulation_interface().get_contact_report())
            except Exception as exc:
                self.invalidate("contact_read_failed:" + str(exc))
        pending, self.pending = self.pending, []
        self.update(pending, time=time, physics_step=physics_step)
        self._poll_diagnostics()
        if self.settings.get("/physics/disableContactProcessing"):
            self.invalidate("contact_processing_disabled")
        if self.subscription is None:
            self.invalidate("contact_subscription_unavailable")

    def reset(self):
        # Drain stale diagnostics from prior episodes/teardown before clearing state.
        self._poll_diagnostics()
        # Preserve static configuration failures across episode resets.
        reasons = list(getattr(self, "configuration_errors", []))
        super().reset()
        self.pending = []
        self.report_headers = 0
        self.report_stage_ids = set()
        self.reasons.extend(reasons)

    def snapshot(self):
        return dict(
            super().snapshot(),
            backend="physx_contact_report",
            stage_id=self.stage_id,
            ground_mapping=getattr(self, "ground_mapping", None), report_headers=self.report_headers,
            report_stage_ids=sorted(self.report_stage_ids),
        )

    def close(self):
        self.subscription = None
        self.log_subscription = self.log_stream = None
        self.pending.clear()
        if self.previous_disable_processing is not None:
            self.settings.set_bool("/physics/disableContactProcessing", self.previous_disable_processing)


def create_contact_monitor(env):
    """Navigation v1 supports one G1; other profiles remain explicitly unavailable."""
    from types import SimpleNamespace

    import yaml

    config = yaml.safe_load((Path(__file__).resolve().parents[2] / "env_cfg/contact/navigation.yml").read_text())
    robot_root = "/World/envs/env_0/robot0"
    sole_paths = {robot_root + "/" + path for path in config.get("sole_colliders", [])}
    scene = env.scene_manager
    objects = {
        oid: SimpleNamespace(
            usd_prim_path=str(prim.GetPath()),
            body_paths={body: path for (owner, body), path in scene.target_bodies.items() if owner == oid},
        )
        for oid, prim in scene.objects.items()
    }
    from .ground import native_floor_colliders, walkable_floor_mat_colliders

    ground_error = None
    current_ground = None
    scene_id = env.task_data["scene"]
    if env.task_data.get("runtime_format") == "pointnav_v1":
        scene_id = env.task_data.get("contact_scene_id", scene_id)
    expected_asset = dict(id=scene_id, version="current_authoring_v1")
    task_asset = env.task_data.get("scene_asset")
    current_format = env.task_data.get("runtime_format") == "current_authoring_v1"
    if current_format:
        version_ok = task_asset == expected_asset
    else:
        version_ok = task_asset is None or isinstance(task_asset, str) or task_asset == expected_asset
    try:
        floor_z = float(env.task_data.get('floor_z', 0.0))
        paths = native_floor_colliders(env.stage, root_path=scene.root_path, expected_scene_id=scene_id, floor_z=floor_z)
        mat_paths = walkable_floor_mat_colliders(env.stage, scene.objects, scene.object_categories, floor_z=floor_z) if current_format else []
        current_ground = dict(
            scene_asset=task_asset if isinstance(task_asset, dict) else expected_asset,
            ground_colliders=paths,
            walkable_mat_colliders=mat_paths,
            validation="native_floor_geometry",
        )
        ground_paths = (set(paths) | set(mat_paths)) if version_ok else set()
    except ValueError as exc:
        ground_error = "current_ground_mapping_unavailable:" + str(exc)
        ground_paths = set()
    mapping, errors = scene_collider_map(env.stage, objects, robot_root, sole_paths, ground_paths)
    if ground_error:
        errors.append(ground_error)
    if not version_ok:
        errors.append("ground_mapping_scene_version_mismatch")
    monitor_type = TensorContactMonitor if str(env.device).startswith("cuda") else PhysxContactMonitor
    monitor = monitor_type(env.stage, mapping, robot_root=robot_root)
    monitor.ground_mapping = current_ground
    monitor.configuration_errors = errors + list(monitor.reasons)
    for reason in monitor.configuration_errors:
        monitor.invalidate(reason)
    return monitor


class TensorContactMonitor(PhysxContactMonitor):
    """GPU contact data sampled every substep, without changing the physics device.

    PhysX tensors identify robot/rigid-object bodies and static collider paths.
    Keep all candidate shapes in the snapshot rather than inventing a shape ID.
    """

    MAX_CONTACT_POINTS = 65536

    def __init__(self, stage, colliders, *, robot_root, record=None):
        super().__init__(stage, colliders, robot_root=robot_root, record=record)
        self.subscription = None
        self.tensor_sim = self.tensor_view = None
        self.tensor_pairs = set()
        self.tensor_filters = []
        actors = {}
        for path, row in list(self.colliders.items()):
            actor = row["body"] if row["kind"] == "robot" else row.get("actor_path", path)
            actors.setdefault(actor, []).append(path)
        for actor, shapes in actors.items():
            rows = [self.colliders[path] for path in shapes]
            roles = {(r["kind"], r.get("object_id"), r.get("sole")) for r in rows}
            if len(roles) != 1:
                self.invalidate("mixed_actor_contact_roles:" + actor)
            if actor not in self.colliders:
                self.colliders[actor] = dict(rows[0], resolution="body", collider_candidates=sorted(shapes))
            self.tensor_filters.append(actor)
        self.tensor_filters.sort()
        self.tensor_sensors = sorted({r["body"] for r in colliders.values() if r["kind"] == "robot"})

    def before_physics_step(self):
        if self.tensor_view is not None or self.finished:
            return
        try:
            from isaacsim.core.simulation_manager import SimulationManager

            self.tensor_sim = SimulationManager.get_physics_sim_view()
            self.tensor_view = self.tensor_sim.create_rigid_contact_view(
                self.tensor_sensors,
                [self.tensor_filters for _ in self.tensor_sensors],
                max_contact_data_count=self.MAX_CONTACT_POINTS,
            )
            if self.tensor_view.sensor_count != len(self.tensor_sensors) or self.tensor_view.filter_count != len(
                self.tensor_filters
            ):
                raise ValueError("Contact tensor dimensions do not match the explicit mapping")
            # Read actual backend order; do not assume it matches input order.
            self.sensor_paths = list(self.tensor_view.sensor_paths)
            self.filter_paths = list(self.tensor_view.filter_paths)
            if (
                len(self.sensor_paths) != len(self.tensor_sensors)
                or set(self.sensor_paths) != set(self.tensor_sensors)
                or len(self.filter_paths) != len(self.sensor_paths)
                or any(
                    len(row) != len(self.tensor_filters) or set(row) != set(self.tensor_filters)
                    for row in self.filter_paths
                )
            ):
                raise ValueError("Contact tensor identities do not match the explicit mapping")
        except Exception as exc:
            self.invalidate("contact_tensor_initialization_failed:" + str(exc))

    def after_physics_step(self, *, time, physics_step):
        if self.finished:
            return
        reports = []
        try:
            if self.tensor_view is None:
                raise RuntimeError("Contact tensor view is not initialized")
            # Read on EVERY physics step: lazy force reads can retain stale data
            # after separation. Count contact points, not net vector force.
            data = self.tensor_view.get_contact_data(1.0)
            counts = data[4]
            if int(counts.sum().item()) >= self.MAX_CONTACT_POINTS:
                self.invalidate("contact_tensor_buffer_saturated")
            active = set()
            for i, j in (counts > 0).nonzero().tolist():
                a = self.sensor_paths[i]
                b = self.filter_paths[i][j]
                if a not in self.colliders or b not in self.colliders:
                    raise ValueError(f"Unmapped tensor contact: {a}, {b}")
                active.add(tuple(sorted((a, b))))
            reports = [("persists" if pair in self.tensor_pairs else "found", *pair) for pair in sorted(active)]
            reports += [("lost", *pair) for pair in sorted(self.tensor_pairs - active)]
            self.tensor_pairs = active
        except Exception as exc:
            self.invalidate("contact_tensor_read_failed:" + str(exc))
        self.update(reports, time=time, physics_step=physics_step)
        self._poll_diagnostics()
        if self.settings.get("/physics/disableContactProcessing"):
            self.invalidate("contact_processing_disabled")

    def reset(self):
        super().reset()
        self.tensor_pairs = set()
        self.tensor_sim = self.tensor_view = None

    def snapshot(self):
        return dict(
            super().snapshot(),
            backend="physx_tensor_contact_points",
            max_contact_points=self.MAX_CONTACT_POINTS,
            identity="rigid_body_and_static_collider",
        )

    def close(self):
        self.tensor_view = self.tensor_sim = None
        super().close()
