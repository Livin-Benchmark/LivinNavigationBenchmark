"""Port of Holosoma's native locomotion observation, gait and action loop.

Upstream: amazon-far/holosoma b739a6cb (Apache-2.0), holosoma_cpp/src/
{policy,locomotion_policy,observation}.cpp. TaskEnv owns physics and reset.
"""

import math

import numpy as np

from env.trajectory_executor.policies.holosoma.config import (
    ACTION_SCALE,
    CONTROL_DT,
    DEFAULT_POSITION,
    GAIT_PERIOD,
    OBSERVATION_SCALES,
    load_deployment,
    verify_checkpoint,
)


class HolosomaPolicy:
    name = "holosoma"
    command_space = "velocity"
    control_dt = CONTROL_DT

    def __init__(self, config, robot_info):
        import onnxruntime as ort

        deployment = load_deployment(config)
        self.joint_names = list(deployment["joint_names"])
        if not math.isclose(float(robot_info["control_dt"]), self.control_dt, abs_tol=1e-9):
            raise ValueError("Holosoma requires its native 50 Hz control period")
        missing = set(self.joint_names) - set(robot_info["joint_names"])
        self._joint_layout = None
        if missing:
            raise ValueError(f"Holosoma robot is missing joints: {sorted(missing)}")
        self.model_path = deployment["model_path"]
        self.command_bounds = deployment["command_bounds"]
        self.default = np.asarray(DEFAULT_POSITION, dtype=float)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
        verify_checkpoint(deployment, self.model)
        inputs, outputs = self.model.get_inputs(), self.model.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "actor_obs" or inputs[0].shape != [1, 100]
                or inputs[0].type != "tensor(float)" or len(outputs) != 1
                or outputs[0].name != "action" or outputs[0].shape != [1, 29]):
            raise ValueError("Expected Holosoma actor_obs [1,100] -> action [1,29] export")
        self.reset(None)

    def reset(self, state):
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.phase = np.array([0.0, np.pi])
        self.is_standing = False
        self.steps = 0
        return dict(joint_names=self.joint_names, positions=self.default.tolist(), velocities=[0.0] * 29)

    @property
    def diagnostics(self):
        return dict(policy=self.name, model=str(self.model_path), policy_steps=self.steps,
                    gait_phase=self.phase.tolist(), standing=self.is_standing)

    def command(self, velocity_body, state):
        command = np.asarray(velocity_body, dtype=float)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Holosoma velocity command must contain three finite values")
        if np.any(command < self.command_bounds[:, 0] - 1e-6) or np.any(command > self.command_bounds[:, 1] + 1e-6):
            raise ValueError("Velocity command exceeds Holosoma deployment range")
        layout = tuple(state["joint_names"])
        if layout != self._joint_layout:
            self._state_indices = [layout.index(name) for name in self.joint_names]
            self._joint_layout = layout
        indices = self._state_indices
        position = np.asarray(state["joint_positions"], dtype=float)[indices]
        velocity = np.asarray(state["joint_velocities"], dtype=float)[indices]
        quaternion = np.asarray(state["quaternion_wxyz"], dtype=float)
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-8:
            raise ValueError("Invalid robot orientation")
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        gravity = np.array([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1])
        # Native loop updates phase before inference, including at zero velocity.
        self.phase = np.fmod(self.phase + 2 * np.pi * self.control_dt / GAIT_PERIOD + np.pi, 2 * np.pi) - np.pi
        if np.linalg.norm(command[:2]) < 0.01 and abs(command[2]) < 0.01:
            self.phase[:] = np.pi
            self.is_standing = True
        elif self.is_standing:
            self.phase[:] = [0.0, np.pi]
            self.is_standing = False
        terms = dict(actions=self.previous_action, base_ang_vel=state["angular_velocity_body"],
                     command_ang_vel=command[2:], command_lin_vel=command[:2], cos_phase=np.cos(self.phase),
                     dof_pos=position - self.default, dof_vel=velocity,
                     projected_gravity=gravity, sin_phase=np.sin(self.phase))
        observation = np.concatenate([
            np.asarray(terms[name]) * OBSERVATION_SCALES[name] for name in sorted(OBSERVATION_SCALES)
        ]).astype(np.float32)
        if observation.shape != (100,) or not np.isfinite(observation).all():
            raise ValueError("Invalid Holosoma observation")
        action = np.asarray(self.model.run(["action"], {"actor_obs": observation[None]})[0], dtype=np.float32)
        if action.shape != (1, 29) or not np.isfinite(action).all():
            raise RuntimeError("Invalid Holosoma policy action")
        # Last-action observation uses the clipped, unscaled action in upstream.
        self.previous_action = np.clip(action[0], -100.0, 100.0)
        targets = self.default + self.previous_action * ACTION_SCALE
        self.steps += 1
        return dict(joint_names=self.joint_names, positions=targets.tolist())

    def close(self):
        self.model = None
