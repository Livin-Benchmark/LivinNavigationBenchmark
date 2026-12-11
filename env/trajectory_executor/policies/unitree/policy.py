"""Released Unitree RL Lab observations and actions, independent of simulation ownership.

Deployment semantics follow unitree_rl_lab revision
4960b84732b0c2ec593dccbfe963fda1bcd7b1e3. The ONNX model and its unmodified
deploy.yaml stay in the configured checkpoint directory.
"""

from collections import deque
import math

import numpy as np

from env.trajectory_executor.policies.unitree.config import JOINT_NAMES, load_deployment
from utils.path import resolve_local_file


class UnitreePolicy:
    command_space = "velocity"

    def __init__(self, config, robot_info):
        import onnxruntime as ort

        self.name = config.get("name", "unitree_lab")
        self.config = load_deployment(config)
        self.control_dt = float(self.config["step_dt"])
        if not math.isclose(float(robot_info["control_dt"]), self.control_dt, abs_tol=1e-9):
            raise ValueError("Robot control period does not match Unitree deployment step_dt")
        self.joint_names = list(JOINT_NAMES)
        missing = set(self.joint_names) - set(robot_info["joint_names"])
        self._joint_layout = None
        if missing:
            raise ValueError(f"Unitree robot is missing joints: {sorted(missing)}")
        self.order = np.asarray(self.config["joint_ids_map"], dtype=int)
        self.default = np.zeros(29, dtype=np.float32)
        self.default[self.order] = self.config["default_joint_pos"]
        action = self.config["actions"]["JointPositionAction"]
        if action.get("joint_ids") is not None:
            raise ValueError("Unitree deployment must control all 29 body joints")
        self.scale = np.broadcast_to(np.asarray(action["scale"], dtype=np.float32), (29,)).copy()
        self.offset = np.broadcast_to(np.asarray(action["offset"], dtype=np.float32), (29,)).copy()
        self.action_clip = action.get("clip")
        ranges = self.config["commands"]["base_velocity"]["ranges"]
        self.command_bounds = np.asarray([ranges[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        if (
            self.command_bounds.shape != (3, 2)
            or not np.isfinite(self.command_bounds).all()
            or np.any(self.command_bounds[:, 0] > self.command_bounds[:, 1])
        ):
            raise ValueError("Invalid Unitree velocity command ranges")
        if not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all():
            raise ValueError("Invalid Unitree action scale or offset")
        for name, term in self.config["observations"].items():
            length = term["history_length"]
            if type(length) is not int or length <= 0:
                raise ValueError(f"Invalid history length for {name}")
            if name == "gait_phase":
                self.gait_period = float(term["params"]["period"])
                if not math.isfinite(self.gait_period) or self.gait_period <= 0:
                    raise ValueError("Gait period must be finite and positive")
        self.model_path = resolve_local_file(config["model"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
        if len(self.model.get_inputs()) != 1:
            raise ValueError("Unitree policy must expose one observation input")
        self.input = self.model.get_inputs()[0]
        self.reset(None)

    def reset(self, state):
        self.history = {}
        self.phase = 0.0
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.steps = 0
        return {"joint_names": self.joint_names, "positions": self.default.tolist(), "velocities": [0.0] * 29}

    @property
    def diagnostics(self):
        return {
            "policy": self.name,
            "policy_steps": self.steps,
            "gait_phase": self.phase,
            "model": str(self.model_path),
        }

    def command(self, velocity_body, state):
        command = np.asarray(velocity_body, dtype=np.float32)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Unitree velocity command must contain three finite values")
        if np.any(command < self.command_bounds[:, 0] - 1e-6) or np.any(command > self.command_bounds[:, 1] + 1e-6):
            raise ValueError("Velocity command exceeds Unitree deployment range")
        layout = tuple(state["joint_names"])
        if layout != self._joint_layout:
            self._state_indices = [layout.index(name) for name in self.joint_names]
            self._joint_layout = layout
        indices = self._state_indices
        position = np.asarray(state["joint_positions"], dtype=np.float32)[indices]
        velocity = np.asarray(state["joint_velocities"], dtype=np.float32)[indices]
        quaternion = np.asarray(state["quaternion_wxyz"], dtype=float)
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-8:
            raise ValueError("Invalid robot orientation")
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        gravity = np.array([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1])
        values = {
            "base_ang_vel": state["angular_velocity_body"],
            "projected_gravity": gravity,
            "velocity_commands": command,
            "joint_pos_rel": (position - self.default)[self.order],
            "joint_vel_rel": velocity[self.order],
            "last_action": self.previous_action,
        }
        terms = []
        for name, config in self.config["observations"].items():
            if name == "gait_phase":
                self.phase = (self.phase + self.control_dt / self.gait_period) % 1.0
                values[name] = [math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)]
            if name not in values:
                raise ValueError(f"Unsupported Unitree observation: {name}")
            term = np.asarray(values[name], dtype=np.float32)
            if not np.isfinite(term).all():
                raise ValueError(f"Nonfinite Unitree observation: {name}")
            if config.get("clip") is not None:
                term = np.clip(term, *config["clip"])
            if config.get("scale") is not None:
                term = term * np.asarray(config["scale"], dtype=np.float32)
            if name not in self.history:
                length = config["history_length"]
                self.history[name] = deque([term.copy() for _ in range(length)], maxlen=length)
            self.history[name].append(term.copy())
            terms.append(np.concatenate(self.history[name]))
        observation = np.concatenate(terms).astype(np.float32)
        if isinstance(self.input.shape[-1], int) and len(observation) != self.input.shape[-1]:
            raise ValueError("Unitree observation size does not match the exported model")
        action = np.asarray(self.model.run(None, {self.input.name: observation[None]})[0][0], dtype=np.float32)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise RuntimeError("Invalid Unitree policy action")
        self.previous_action = action.copy()
        if self.action_clip is not None:
            action = np.clip(action, *self.action_clip)
        target = self.default.copy()
        target[self.order] = self.offset + self.scale * action
        self.steps += 1
        return {"joint_names": self.joint_names, "positions": target.tolist()}

    def close(self):
        self.model = None
