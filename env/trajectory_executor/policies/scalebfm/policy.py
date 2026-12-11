"""ScaleBFM native Root-mode observations/history and direct joint targets."""

import ast
import hashlib
import math
import sys
from types import ModuleType

import numpy as np

from env.trajectory_executor.commands import RootPoseWindow
from env.trajectory_executor.policies.scalebfm.config import load_deployment, verified_file
from env.trajectory_executor.policies.scalebfm.manifest import CHECKPOINT_FILES


def load_upstream(path):
    """Run unchanged definitions, excluding the export CLI and TensorRT startup.

    Source has already been hash-verified. Compile with the original filename and
    line numbers so torch.jit can inspect the original quaternion definitions.
    """
    name = "_scalebfm_export_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name in sys.modules:
        return sys.modules[name]
    module = ModuleType(name)
    module.__file__ = str(path)
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != "main"]
    sys.modules[name] = module
    try:
        exec("import math\nimport torch\nimport numpy as np\nimport torch.nn as nn\nimport xml.etree.ElementTree as ET", module.__dict__)
        exec(compile(tree, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class ScaleBFMRootPolicy:
    command_space = "root_pose_window"

    def __init__(self, config, robot_info):
        import torch

        deployment = load_deployment(config)
        self.control_dt = deployment["control_dt"]
        if not math.isclose(robot_info["control_dt"], self.control_dt):
            raise ValueError("ScaleBFM requires its native 50 Hz policy period")
        self.joint_names = list(deployment["joint_names"])
        if set(self.joint_names) - set(robot_info["joint_names"]):
            raise ValueError("Robot is missing ScaleBFM joints")
        self.floor_z = float(robot_info["floor_z"])
        if not math.isfinite(self.floor_z):
            raise ValueError("ScaleBFM requires a finite runtime floor height")
        self.root_reference = deployment["root_reference"]
        self.meta = deployment["metadata"]
        self.device = torch.device(config.get("device", "cpu"))
        self.upstream = load_upstream(deployment["export_path"])
        m = self.meta
        arch = m["policy_architecture"]
        actor = self.upstream.HumanoidTransformer(
            arch["prop_obs_dim"], arch["action_dim"], arch["output_dim"], arch["embedding_dim"],
            arch["num_heads"], arch["ff_dim"], arch["num_layers"])
        embedder = self.upstream.TaskEmbedder(arch["task_obs_dim"], arch["embedding_dim"],
                                             arch["reduced_task_dim"], arch["task_embedder_hidden_dims"])
        model_path = verified_file(deployment["model"], CHECKPOINT_FILES["model_22200.pt"])
        modes_path = verified_file(deployment["mode_table"], CHECKPOINT_FILES["mode_table.pt"])
        # Deserialization is restricted to the checksum-verified upstream release.
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)["model_state_dict"]
        actor.load_state_dict({key[len("actor."):]: value for key, value in checkpoint.items()
                               if key.startswith("actor.")}, strict=True)
        embedder.load_state_dict({key[len("actor_task_embedder."):]: value for key, value in checkpoint.items()
                                  if key.startswith("actor_task_embedder.")}, strict=True)
        actor.to(self.device).eval()
        embedder.to(self.device).eval()
        modes = torch.load(modes_path, map_location=self.device, weights_only=True)
        if (tuple(modes.shape) != (8, 14) or modes[0, 0] != 1 or modes[0].sum() != 1
                or m["selected_body_names"][0] != "pelvis"):
            raise ValueError("ScaleBFM mode zero must control only the pelvis")
        mappings = self.upstream.build_mode_mappings(modes, m["mode_feature_dims"], m["mode_mapping_with_time"])
        names, joints, parents, axes, translation, rotation = self.upstream.parse_xml(deployment["xml_path"], self.device)
        selected = torch.tensor([names.index(name) for name in m["selected_body_names"]], device=self.device)
        order = torch.tensor([self.joint_names.index(name) for name in joints], device=self.device)
        self.default = self._tensor([m["default_dof_pos"]])
        self.wrapper = self.upstream.HumanoidTransformerPolicyWrapperWithMode(
            actor, embedder, mappings, modes, self.default, self._tensor([m["action_scale"]]),
            m["history_buffer_size"], len(m["future_idx"]), translation,
            rotation / rotation.norm(dim=-1, keepdim=True), parents, axes, selected, order).to(self.device).eval()
        self.offset_frames = torch.tensor(m["future_idx"], dtype=torch.long, device=self.device)[None, :, None]
        self.mode = torch.tensor([0], device=self.device)
        self.infer = self.wrapper
        self.history = None
        self.last_action = torch.zeros_like(self.default)
        self.steps = 0
        self.closed = False
        trace = config.get("trace", True)
        if type(trace) is not bool:
            raise ValueError("ScaleBFM trace must be a boolean")
        if trace:
            future = len(m["future_idx"])
            history = m["history_buffer_size"]
            body_count = len(m["selected_body_names"])
            inputs = (self._tensor([1., 0., 0., 0.]).expand(1, history, 4).clone(),
                      torch.zeros(1, history, 3, device=self.device),
                      self.default[:, None].repeat(1, history, 1),
                      torch.zeros(1, history, 29, device=self.device),
                      torch.zeros(1, history, 29, device=self.device),
                      torch.zeros(1, future, body_count, 3, device=self.device),
                      self._tensor([1., 0., 0., 0.]).expand(1, future, body_count, 4).clone(),
                      self.mode, self.offset_frames)
            with torch.inference_mode():
                self.infer = torch.jit.trace(self.wrapper, inputs, check_trace=True)

    def _tensor(self, value):
        import torch

        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def reset(self, state):
        import torch

        if self.closed:
            raise RuntimeError("Cannot reset a closed ScaleBFM policy")
        self.history = None
        self.last_action = torch.zeros_like(self.default)
        self.steps = 0
        return dict(joint_names=self.joint_names, positions=self.meta["default_dof_pos"].copy(),
                    velocities=[0.0] * len(self.joint_names), root_height=self.root_reference.height_above_floor)

    @property
    def diagnostics(self):
        return dict(policy="scalebfm", policy_steps=self.steps, control_mode="root")

    def command(self, command, state):
        import torch

        if self.closed:
            raise RuntimeError("Cannot command a closed ScaleBFM policy")
        if not isinstance(command, RootPoseWindow):
            raise TypeError("ScaleBFM Root mode requires a RootPoseWindow command")
        if (len(command.offsets_seconds) != len(self.root_reference.offsets_seconds)
                or not np.allclose(command.offsets_seconds, self.root_reference.offsets_seconds, rtol=0, atol=1e-9)):
            raise ValueError("Root pose window timing differs from ScaleBFM deployment metadata")
        names = list(state["joint_names"])
        if len(names) != len(set(names)):
            raise ValueError("Duplicate measured joint names")
        indices = [names.index(name) for name in self.joint_names]
        q = np.asarray(state["quaternion_wxyz"], dtype=float)
        xyz = np.asarray(state["xyz"], dtype=float)
        angular = np.asarray(state["angular_velocity_body"], dtype=float)
        positions = np.asarray(state["joint_positions"], dtype=float)
        velocities = np.asarray(state["joint_velocities"], dtype=float)
        if (q.shape != (4,) or xyz.shape != angular.shape or xyz.shape != (3,)
                or positions.shape != velocities.shape or positions.shape != (len(names),)
                or not np.isfinite(np.r_[q, xyz, angular, positions, velocities]).all()
                or np.linalg.norm(q) < 1e-8):
            raise ValueError("Invalid measured ScaleBFM state")
        with torch.inference_mode():
            quaternion = self._tensor(q / np.linalg.norm(q))[None]
            terms = [quaternion, self._tensor(angular)[None], self._tensor(positions[indices])[None],
                     self._tensor(velocities[indices])[None], self.last_action]
            if self.history is None:
                history = [term[:, None].repeat(1, self.meta["history_buffer_size"], 1) for term in terms]
            else:
                history = [torch.cat((old[:, 1:], term[:, None]), dim=1) for old, term in zip(self.history, terms)]
            count = len(command.offsets_seconds)
            body_count = len(self.meta["selected_body_names"])
            targets = torch.zeros(1, count, body_count, 3, device=self.device)
            rotations = torch.zeros(1, count, body_count, 4, device=self.device)
            rotations[..., 0] = 1
            targets[0, :, 0] = self._tensor(command.positions)
            rotations[0, :, 0] = self._tensor(command.quaternions_wxyz)
            current = quaternion[:, None, None].expand(1, count, body_count, 4)
            local_positions = self.upstream.quat_apply_inverse(current, targets - self._tensor(xyz)[None, None, None])
            local_rotations = self.upstream.quat_mul_inverse_left(current, rotations)
            target, action = self.infer(*history, local_positions, local_rotations, self.mode, self.offset_frames)
            if tuple(target.shape) != (1, 29) or not torch.isfinite(target).all() or not torch.isfinite(action).all():
                raise RuntimeError("Invalid ScaleBFM joint output")
            self.history = history
            self.last_action = action
            self.steps += 1
            return dict(joint_names=self.joint_names, positions=target[0].cpu().tolist())

    def close(self):
        self.closed = True
        self.history = self.last_action = self.infer = self.wrapper = None
