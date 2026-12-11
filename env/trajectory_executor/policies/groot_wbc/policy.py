"""GR00T Balance/Walk inference using the upstream policy and observation history."""

import math
from pathlib import Path

import numpy as np

from env.robot_manager.robot_config.g1_joints import JOINT_NAMES
from env.trajectory_executor.policies.groot_wbc.config import (
    POLICY_CONFIG,
    import_source,
    load_policy_config,
    robot_parameters,
    source_path,
)
from utils.path import resolve_local_file


class BodyJointIndices:
    """Named body-only view: the lower policy uses no hand or kinematic queries."""

    def get_joint_group_indices(self, name):
        if name == "body":
            return list(range(29))
        if name == "lower_body":
            return list(range(15))
        raise ValueError(f"Unsupported GR00T policy joint group: {name}")


class GrootWbcPolicy:
    command_space = "velocity"

    def __init__(self, config, robot_info):
        import_source(config)
        from decoupled_wbc.control.policy.g1_gear_wbc_policy import G1GearWbcPolicy
        import onnxruntime as ort
        import torch

        deployment = load_policy_config(config)
        self.control_dt = float(deployment["simulation_dt"]) * int(deployment["control_decimation"])
        if not math.isclose(self.control_dt, 0.02) or not math.isclose(robot_info["control_dt"], self.control_dt):
            raise ValueError("Released GR00T Balance/Walk policies require 50 Hz control")
        self.joint_names = list(JOINT_NAMES)
        missing = set(self.joint_names) - set(robot_info["joint_names"])
        if missing:
            raise ValueError(f"GR00T robot is missing joints: {sorted(missing)}")
        parameters = robot_parameters(config, deployment)
        self.default = np.array([parameters["joint_pos"][name] for name in self.joint_names])
        self.config_path = str(
            resolve_local_file(config.get("policy_config", str(source_path(config) / POLICY_CONFIG)))
        )
        self.robot_model = BodyJointIndices()
        self.models = {
            name: resolve_local_file(config.get(key, f"checkpoints/groot_wbc/{name}"))
            for name, key in (
                ("GR00T-WholeBodyControl-Balance.onnx", "balance_model"),
                ("GR00T-WholeBodyControl-Walk.onnx", "walk_model"),
            )
        }
        self.sessions = {}
        sessions, models = self.sessions, self.models

        class RuntimePolicy(G1GearWbcPolicy):
            def load_onnx_policy(self, path):
                name = Path(path).name
                if name not in sessions:
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = options.inter_op_num_threads = 1
                    sessions[name] = ort.InferenceSession(
                        str(models[name]), options, providers=["CPUExecutionProvider"]
                    )
                session = sessions[name]

                def infer(observation):
                    result = session.run(None, {session.get_inputs()[0].name: observation.cpu().numpy()})[0]
                    return torch.from_numpy(result)

                return infer

        self.policy_class = RuntimePolicy
        self.reset(None)

    def reset(self, state):
        # New upstream state, cached inference sessions: reset history without
        # reloading weights. The executor calls this only at episode boundaries.
        self.lower = self.policy_class(self.robot_model, self.config_path, ",".join(self.models))
        self.lower.set_use_teleop_policy_cmd(True)
        self.lower.set_goal({"toggle_policy_action": True})
        self.base_height_command = float(self.lower.config["height_cmd"])
        self.steps = 0
        self.mode = "balance"
        return {"joint_names": self.joint_names, "positions": self.default.tolist(), "velocities": [0.0] * 29}

    @property
    def diagnostics(self):
        return {"policy": "groot_wbc", "policy_steps": self.steps, "wbc_mode": self.mode,
                "base_height_command": self.base_height_command}

    def set_base_height(self, height):
        # Native Pico/Joycon teleoperation bounds; no state reset or pose write.
        if isinstance(height, bool) or not np.isfinite(height) or not .2 <= height <= .74:
            raise ValueError("Native GR00T height command must be in [0.2, 0.74] metres")
        self.base_height_command = float(height)

    def command(self, velocity_body, state):
        command = np.asarray(velocity_body, dtype=np.float32)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("GR00T velocity command must contain three finite values")
        indices = [state["joint_names"].index(name) for name in self.joint_names]
        q = np.asarray(state["joint_positions"], dtype=float)[indices]
        dq = np.asarray(state["joint_velocities"], dtype=float)[indices]
        pose = np.r_[state["xyz"], state["quaternion_wxyz"]]
        twist = np.r_[state["velocity"], state["angular_velocity_body"]]
        if not np.isfinite(np.r_[q, dq, pose, twist]).all():
            raise ValueError("Nonfinite GR00T observation")
        # Official ordering: the newest history frame observes the previous
        # command; get_action then installs this command and selects the model.
        self.lower.set_observation(dict(q=q, dq=dq, floating_base_pose=pose, floating_base_vel=twist))
        action = self.lower.get_action(
            time=self.steps * self.control_dt,
            base_height_command=self.base_height_command,
            torso_orientation_rpy=np.zeros(3),
            interpolated_navigate_cmd=command,
        )["body_action"][0]
        action = np.asarray(action)
        if action.shape != (15,) or not np.isfinite(action).all():
            raise RuntimeError("Invalid GR00T lower-body action")
        target = self.default.copy()
        target[:15] = action
        self.mode = "balance" if np.linalg.norm(command) < 0.05 else "walk"
        self.steps += 1
        return {"joint_names": self.joint_names, "positions": target.tolist()}

    def close(self):
        self.lower = None
        self.sessions.clear()
