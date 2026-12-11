"""Link/object contact events. No simulator imports; times are simulation seconds."""

from copy import deepcopy


class ContactMonitor:
    VERSION = "link_object_contacts_v1"

    def __init__(self, colliders, *, record=None):
        self.colliders = deepcopy(colliders)
        self.record = record or (lambda event: None)
        self.reset()

    def reset(self):
        self.stage_context = {}
        self.pairs = {}
        self.events = {}
        self.counts = {}
        self.link_counts = {}
        self.reasons = []
        self.observed_robot_contacts = set()
        self.running = self.finished = False
        self.steps = 0
        self.sequence = 0
        self.time = 0.0
        self.physics_step = 0
        self.origin = 0.0
        self.origin_step = 0

    def set_stage_context(self, stage_index, target_id):
        """Tag subsequent reports without ending active contacts or resetting counts."""
        self.stage_context = dict(stage_index=stage_index, target_id=target_id)

    def invalidate(self, reason):
        if not self.finished and reason not in self.reasons:
            self.reasons.append(reason)
            if self.running:
                self._emit(event="contact_unavailable", reason=reason)

    def _emit(self, **event):
        self.record(dict(time=self.time - self.origin, physics_step=self.physics_step - self.origin_step,
                         **self.stage_context, **event))

    def _classify(self, a, b):
        left, right = self.colliders.get(a), self.colliders.get(b)
        robots = [row for row in (left, right) if row and row["kind"] == "robot"]
        if not robots:
            return None
        if left is None or right is None:
            self.invalidate("unmapped_collider:" + (a if left is None else b))
            return None
        if left["env_id"] != right["env_id"]:
            self.invalidate("cross_environment_contact")
            return None
        if left["kind"] != "robot":
            a, b, left, right = b, a, right, left
        env_id, robot_id = left["env_id"], left["robot_id"]
        kind = right["kind"]
        if kind == "robot":
            if right["robot_id"] != robot_id:
                self.invalidate("multiple_robot_contact_not_supported")
                return None
            category, oid = "self_contact", robot_id
        elif kind == "ground":
            if left.get("sole", False):
                return None
            category, oid = "ground_contact", right["object_id"]
        else:
            category, oid = "collision", right["object_id"]
        # PhysX shapes belong to rigid links; several shapes on the same link
        # touching one object constitute one event. Self contacts stay diagnostic.
        link = left["body"] if category != "self_contact" else ""
        key = (env_id, robot_id, category, link, oid)
        detail = dict(
            robot_collider=None if left.get("resolution") == "body" else a,
            other_collider=None if right.get("resolution") == "body" else b,
            body=left["body"],
            other_body=right.get("body"),
            robot_collider_candidates=left.get("collider_candidates", [a]),
            other_collider_candidates=right.get("collider_candidates", [b]),
        )
        return key, detail

    def update(self, reports, *, time, physics_step):
        """Apply all shape changes atomically at the end of one physical substep.

        Reports are (found|persists|lost, collider0, collider1). Persistent pairs
        remain active without callbacks (e.g. sleeping bodies).
        """
        if self.finished:
            return
        self.time, self.physics_step = float(time), int(physics_step)
        if self.running:
            self.steps += 1
        touched = {}
        for state, a, b in reports:
            pair = tuple(sorted((a, b)))
            if self.running and state in ('found', 'persists', 'lost'):
                for path in pair:
                    row = self.colliders.get(path)
                    if row and row['kind'] == 'robot':
                        self.observed_robot_contacts.add((row['env_id'], row['robot_id']))
            if state == "lost":
                self.pairs.pop(pair, None)
            elif state in ("found", "persists"):
                item = self._classify(a, b)
                if item is not None:
                    self.pairs[pair] = item
                    touched.setdefault(item[0], {})[pair] = item[1]
            else:
                self.invalidate("unknown_contact_event:" + str(state))
        if self.running:
            self._reconcile(touched)

    def _groups(self):
        groups = {}
        for pair, (key, detail) in self.pairs.items():
            groups.setdefault(key, {})[pair] = detail
        return groups

    def _reconcile(self, touched=None, *, initial=False):
        groups = self._groups()
        # Preserve an impact found and lost inside the same substep, even if
        # it has no active pair left at the end of that substep.
        candidates = dict(touched or {})
        for key, pairs in groups.items():
            candidates.setdefault(key, {}).update(pairs)
        for key in sorted(candidates):
            pairs = candidates[key]
            if key not in self.events:
                self.sequence += 1
                self.events[key] = dict(event_id=self.sequence, pairs={}, start_stage_index=self.stage_context.get("stage_index"))
                if key[2] == "collision":
                    counter = key[:2]
                    self.counts[counter] = self.counts.get(counter, 0) + 1
                    links = self.link_counts.setdefault(counter, {})
                    links[key[3]] = links.get(key[3], 0) + 1
                self._event(key, "start", pairs, initial_contact=initial)
            elif any(pair not in self.events[key]["pairs"] for pair in pairs):
                self._event(key, "update", pairs)
            self.events[key]["pairs"].update(pairs)
        for key in sorted(set(self.events) - set(groups)):
            self._event(key, "end", self.events[key]["pairs"], end_reason="separated")
            del self.events[key]

    def _event(self, key, phase, pairs, **extra):
        env_id, robot_id, category, link, oid = key
        self._emit(
            event=category + "_" + phase,
            event_id=self.events[key]["event_id"],
            start_stage_index=self.events[key]["start_stage_index"],
            env_id=env_id,
            robot_id=robot_id,
            robot_link=link or None,
            object_id=oid,
            contacts=[pairs[p] for p in sorted(pairs)],
            **extra,
        )

    def start_episode(self, *, time, physics_step):
        if self.running or self.finished:
            raise RuntimeError("Reset contact monitor before starting another episode")
        self.time = self.origin = float(time)
        self.physics_step = self.origin_step = int(physics_step)
        self.observed_robot_contacts.clear()
        self.running = True
        for reason in self.reasons:
            self._emit(event="contact_unavailable", reason=reason)
        self._reconcile(initial=True)

    def finish_episode(self):
        if not self.finished:
            if not self.running:
                self.invalidate("episode_not_started")
            if not self.observed_robot_contacts:
                self.invalidate("no_robot_contact_report_observed")
            if not self.steps:
                self.invalidate("no_episode_physics_steps")
            for key in sorted(self.events):
                self._event(key, "end", self.events[key]["pairs"], end_reason="episode_end")
            self.events.clear()
            self.running = False
            self.finished = True
        return self.summary()

    def active_obstacles(self):
        if self.reasons or not self.running:
            return set()
        return {oid for env, robot, category, _, oid in self.events
                if env == 0 and robot == "robot0" and category == "collision"}

    def summary(self, env_id=0, robot_id="robot0"):
        reasons = list(self.reasons)
        if (env_id, robot_id) not in self.observed_robot_contacts:
            reasons.append("no_robot_contact_report_observed")
        if not self.steps:
            reasons.append("no_episode_physics_steps")
        reasons = list(dict.fromkeys(reasons))
        valid = not reasons
        return dict(
            collision_count=self.counts.get((env_id, robot_id), 0) if valid else None,
            collision_counts_by_link=dict(self.link_counts.get((env_id, robot_id), {})) if valid else None,
            collision_status="available" if valid else "unavailable",
            collision_unavailable_reasons=reasons,
            collision_rule_version=self.VERSION,
        )

    def snapshot(self):
        return dict(
            rule_version=self.VERSION,
            report_threshold=0.0,
            grouping=["env_id", "robot_id", "robot_link", "object_id"],
            separation="all_link_object_pairs_absent_at_physics_step_end",
            ground_policy="diagnostic_only",
            self_contact_policy="diagnostic_only",
            colliders=self.colliders,
        )
