from collections.abc import Sequence
from copy import deepcopy
from importlib import import_module
import math

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import transforms3d as t3d

from env.environment.isaac.navigation_env import LivinNavigationEnv
from env.robot_manager.control_manager import ControlManager, MetaControl


class RobotManager:
    def __init__(
        self,
        num_envs: int,
        env_spacing: int,
        config: DictConfig,
        dt,
        device,
    ):
        self.sim: LivinNavigationEnv = None
        self.control_manager = ControlManager(num_envs=num_envs, robot_manager=self)
        self.num_envs = num_envs
        self.env_spacing = env_spacing
        self.robots_cfg = config.get("robots", [])
        self.device = device
        self.dt = dt
        self.floor_z = 0.0
        self._seeds_per_env: list[int] | None = None

        self.robot_list = []
        self.robot_key = []
        self.target_arm_nums = 0
        self.use_scene_cfg = []
        self.robot_origin_endpose = None
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]
        for idx, cfg in enumerate(self.robots_cfg):
            if not cfg.get("coupled", False):
                robot = self._get_robot(cfg, idx)
                self.robot_list.append(robot)
                self.use_scene_cfg.append(True)
                robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if robot.type == "target" and robot.robot_type == "arm" else 0
            else:
                left_robot, right_robot = self._get_robot(cfg, idx)
                self.robot_list.append(left_robot)
                self.use_scene_cfg.append(True)
                self.robot_list.append(right_robot)
                self.use_scene_cfg.append(False)
                left_robot.type = cfg.get("type", "target")
                right_robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if left_robot.type == "target" else 0
                self.target_arm_nums += 1 if right_robot.type == "target" else 0

        self._set_robot_obs_name()

    def update_env_seeds(self, seeds: Sequence[int] | None):
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list

    def get_robot_obs_name(self):
        obs_list = []
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type != "arm":
                continue
            obs_list.append(self.process_name(robot.arm_name))
            obs_list.append(self.process_name(robot.gripper_name))
        return obs_list

    def set_robot_init_pose(self):
        for idx, robot in enumerate(self.robot_list):
            key = self.robot_key[idx]
            if robot.robot_type == "arm":
                target_joints = key.data.default_joint_pos.clone()
                target_vel = key.data.default_joint_vel.clone()
                key.set_joint_position_target(target_joints)
                key.set_joint_velocity_target(target_vel)

    def set_robot_init_state(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)

        state_dict = [{} for _ in range(len(env_idx_list))]
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type == "arm":
                joint_list = self.get_joint(robot=robot)
                if robot.ee_type == "gripper":
                    gripper_scale = robot.gripper_scale
                    val = gripper_scale[1] if robot.gripper_move["sign"] == 1 else gripper_scale[0]
                    mimic = robot.gripper_move["mimic"]
                    gripper_list = [[val, val * mimic[1] + mimic[2]] for _ in range(len(joint_list))]
                elif robot.ee_type == "hand":
                    gripper_list = self.get_end_effector_real_val(robot=robot)
                for env_idx in env_idx_list:
                    state_dict[env_idx][self.process_name(robot.arm_name)] = {
                        "position": joint_list[env_idx],
                        "velocity": [0.0] * len(joint_list[env_idx]),
                    }
                    state_dict[env_idx][self.process_name(robot.gripper_name)] = {
                        "position": gripper_list[env_idx],
                        "velocity": [0.0] * len(gripper_list[env_idx]),
                    }

        for env_idx in env_idx_list:
            self.control_manager.update_prev_control(env_idx, MetaControl(state_dict[env_idx]))

    def set_origin_endpose(self):
        for idx, robot in enumerate(self.robot_list):
            delta_endpose = self.get_delta_endpose(robot)
            for env_idx in range(self.num_envs):
                self.robot_origin_endpose[env_idx][robot.arm_name] = deepcopy(delta_endpose[env_idx])

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        link_name = robot.ee_link_name
        return self.get_link_pose(
            robot,
            link_name=link_name,
            env_idx_list=env_idx_list,
            is_relative=is_relative,
        )

    def get_link_pose(self, robot, link_name, env_idx_list=None, is_relative=False):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        entity_link = key.body_names
        env_origin_pos = deepcopy(self.scene.env_origins)
        link_pose = key.data.body_link_pose_w.clone()

        if link_name not in entity_link:
            raise ValueError(f"Link name {link_name} not found in robot {robot.robot_name}")

        link_idx = entity_link.index(link_name)
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                pose = deepcopy(link_pose[env_idx][link_idx])
                if not is_relative:
                    results[env_idx] = np.array(pose.cpu())
                else:
                    origin_pos = env_origin_pos[env_idx]
                    # pose: [x, y, z, qw, qx, qy, qz] in world frame
                    # origin_pos: [x, y, z] of env origin in world frame
                    # relative position = world_pos - origin_pos (origin has translation only)
                    rel_pose = pose.clone()
                    rel_pose[:3] = rel_pose[:3] - origin_pos
                    results[env_idx] = np.array(rel_pose.cpu())

            else:
                results[env_idx] = None
        return results

    def get_joint(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        arm_indices = robot.arm_joint_indices
        joint_state = key.data.joint_pos.clone()
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                joints = deepcopy(joint_state[env_idx][arm_indices])
                results[env_idx] = np.array(joints.cpu())
            else:
                results[env_idx] = None
        return results

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        gripper_indices = robot.gripper_joint_indices
        joint_state = key.data.joint_pos.clone()
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                joints = deepcopy(joint_state[env_idx][gripper_indices])
                results[env_idx] = np.array(joints.cpu())
            else:
                results[env_idx] = None
        return results

    def get_delta_endpose(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        delta_matrix = robot.delta_matrix
        real_endpose = self.get_real_endpose(robot, env_idx_list=env_idx_list, is_relative=True)
        results = {}
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                ee_pose = real_endpose[env_idx]
                endpose_arr = np.eye(4)
                endpose_arr[:3, :3] = t3d.quaternions.quat2mat(ee_pose[-4:]) @ delta_matrix
                endpose_arr[:3, 3] = ee_pose[:3]
                res = endpose_arr[:3, 3].tolist() + t3d.quaternions.mat2quat(endpose_arr[:3, :3]).tolist()
                results[env_idx] = res
            else:
                results[env_idx] = None
        return results

    def get_robot_by_arm_name(self, arm_name):
        for robot in self.robot_list:
            if robot.arm_name == arm_name:
                return robot
        raise ValueError(f"No robot found with arm name: {arm_name}")

    def get_robot_by_gripper_name(self, gripper_name):
        for robot in self.robot_list:
            if robot.gripper_name == gripper_name:
                return robot
        raise ValueError(f"No robot found with gripper name: {gripper_name}")

    def process_name(self, name):
        if name.endswith("_state"):
            return name
        else:
            return name + "_joint_state"

    def restore_name(self, processed_name):
        if processed_name.endswith("_joint_state"):
            name = processed_name[:-12]
            if name.startswith("ee"):
                return "arm" + name[2:]
            else:
                return name
        else:
            return processed_name

    def control_robot(
        self,
        meta_control_list=None,
    ):
        sim = self.sim.sim
        scene = self.scene
        num_envs = scene.num_envs
        plan_num, plan_lst = 0, []
        for env_idx in range(num_envs):
            if isinstance(meta_control_list[env_idx], MetaControl):
                plan_num += 1
                plan_lst.append(env_idx)
        for robot in self.robot_list:
            if robot.robot_type == "arm":
                action_dim = len(robot.arm_joint_indices)
                gripper_dim = len(robot.gripper_joint_indices)
                arm = self.robot_key[self.robot_list.index(robot)]
                arm_position = torch.zeros((plan_num, action_dim), device=sim.device, dtype=torch.float32)
                arm_velocity = torch.zeros((plan_num, action_dim), device=sim.device, dtype=torch.float32)
                gripper_position = torch.zeros((plan_num, gripper_dim), device=sim.device, dtype=torch.float32)

                for id, env_idx in enumerate(plan_lst):
                    meta_control = meta_control_list[env_idx].get_action(
                        self,
                        env_idx=env_idx,
                    )  # get action dict
                    arm_position[id] = torch.tensor(
                        meta_control[self.process_name(robot.arm_name)]["position"],
                        device=sim.device,
                        dtype=torch.float32,
                    )
                    arm_velocity[id] = torch.tensor(
                        meta_control[self.process_name(robot.arm_name)]["velocity"],
                        device=sim.device,
                        dtype=torch.float32,
                    )
                    gripper_position[id][:] = torch.tensor(
                        meta_control[self.process_name(robot.gripper_name)]["position"],
                        device=sim.device,
                        dtype=torch.float32,
                    )

                env_ids = torch.tensor(plan_lst, dtype=torch.int32, device=arm_velocity.device)
                arm.set_joint_position_target(arm_position, joint_ids=robot.arm_joint_indices, env_ids=env_ids)  # arm
                arm.set_joint_velocity_target(arm_velocity, joint_ids=robot.arm_joint_indices, env_ids=env_ids)  # arm
                arm.set_joint_position_target(
                    gripper_position,
                    joint_ids=robot.gripper_joint_indices,
                    env_ids=env_ids,
                )  # gripper
            else:
                pass

    def reset(self):
        self.control_manager.reset()
        if self.robot_key is None or len(self.robot_key) == 0:
            self._setup_robot_key()
        from env.robot_manager.actuation import apply_actuation

        if any(cfg.get("actuation") for cfg in self.robots_cfg):
            if any(cfg.get("coupled", False) for cfg in self.robots_cfg):
                raise ValueError("Deployment actuation overrides require uncoupled robots")
            for cfg, entity in zip(self.robots_cfg, self.robot_key):
                apply_actuation(entity, cfg.get("actuation"))
        self.robot_origin_endpose = [dict() for _ in range(self.num_envs)]
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]
        self.set_robot_init_pose()
        for robot, entity in zip(self.robot_list, self.robot_key):
            if robot.robot_type == "humanoid":
                root = entity.data.default_root_state.clone()
                root[:, :3] += self.scene.env_origins
                entity.write_root_state_to_sim(root)
                joints = entity.data.default_joint_pos.clone()
                velocities = entity.data.default_joint_vel.clone()
                entity.write_joint_state_to_sim(joints, velocities)
                entity.set_joint_position_target(joints)
                entity.set_joint_velocity_target(velocities)
                entity.reset()
                # These writes happen after DirectRLEnv.reset's forward pass.
                # Synchronize articulation links/Fabric before policy state reads.
                self.sim.sim.forward()
                self.scene.update(self.dt)

    def _locomotion_robot(self):
        if self.num_envs != 1 or len(self.robot_key) != 1 or self.robot_list[0].robot_type != "humanoid":
            raise ValueError("Trajectory execution requires one humanoid in one environment")
        return self.robot_key[0]

    def locomotion_info(self):
        entity = self._locomotion_robot()
        return dict(joint_names=list(entity.joint_names),
                    default_joint_pos=entity.data.default_joint_pos[0].tolist(), floor_z=self.floor_z,
                    body_names=list(entity.body_names))

    def read_locomotion_state(self):
        entity = self._locomotion_robot()
        data = entity.data
        q = data.root_quat_w[0].tolist()
        state = dict(xyz=data.root_pos_w[0].tolist(), quaternion_wxyz=q,
                     yaw=math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)),
                     velocity=data.root_lin_vel_w[0].tolist(), angular_velocity=data.root_ang_vel_w[0].tolist(),
                     angular_velocity_body=data.root_ang_vel_b[0].tolist(), up=1 - 2 * (q[1] ** 2 + q[2] ** 2),
                     joint_names=list(entity.joint_names), joint_positions=data.joint_pos[0].tolist(),
                     joint_velocities=data.joint_vel[0].tolist())
        values = (state["xyz"] + q + state["velocity"] + state["angular_velocity_body"]
                  + state["angular_velocity"] + state["joint_positions"] + state["joint_velocities"])
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("Nonfinite robot state")
        return state

    def read_body_poses(self, body_names):
        entity = self._locomotion_robot()
        indices = [entity.body_names.index(name) for name in body_names]
        positions = entity.data.body_pos_w[0, indices].tolist()
        orientations = entity.data.body_quat_w[0, indices].tolist()
        angular_velocities = entity.data.body_ang_vel_w[0, indices].tolist()
        if not all(math.isfinite(v) for row in positions + orientations + angular_velocities for v in row):
            raise RuntimeError("Nonfinite robot body pose")
        return {name: dict(xyz=position, quaternion_wxyz=orientation, angular_velocity=angular_velocity)
                for name, position, orientation, angular_velocity
                in zip(body_names, positions, orientations, angular_velocities)}

    def _locomotion_targets(self, command):
        entity = self._locomotion_robot()
        names = list(command["joint_names"])
        if not names or len(set(names)) != len(names):
            raise ValueError("Expected unique commanded joint names")
        ids = [entity.joint_names.index(name) for name in names]
        positions = torch.as_tensor(command["positions"], dtype=torch.float32, device=entity.device)
        velocities = torch.as_tensor(command.get("velocities", [0.0] * len(ids)),
                                     dtype=torch.float32, device=entity.device)
        if positions.shape != (len(ids),) or velocities.shape != positions.shape:
            raise ValueError("Joint command dimensions do not match joint names")
        if not torch.isfinite(positions).all() or not torch.isfinite(velocities).all():
            raise ValueError("Nonfinite joint command")
        return entity, ids, positions.unsqueeze(0), velocities.unsqueeze(0)

    def apply_locomotion_command(self, command):
        entity, ids, positions, velocities = self._locomotion_targets(command)
        entity.set_joint_position_target(positions, joint_ids=ids)
        entity.set_joint_velocity_target(velocities, joint_ids=ids)

    def reset_locomotion_state(self, initial):
        entity, ids, positions, velocities = self._locomotion_targets(initial)
        root = entity.data.root_state_w.clone()
        if "root_height" in initial:
            height = float(initial["root_height"])
            if not math.isfinite(height) or height <= 0:
                raise ValueError("Initial root height must be finite and positive")
            root[:, 2] = self.floor_z + height
        root[:, 7:] = 0.0
        entity.write_root_state_to_sim(root)
        joints = entity.data.default_joint_pos.clone()
        joint_velocities = torch.zeros_like(joints)
        joints[:, ids], joint_velocities[:, ids] = positions, velocities
        for name, value in self.robots_cfg[0].get("initial_joint_pos_overrides", {}).items():
            joints[:, entity.joint_names.index(name)] = value
        entity.write_joint_state_to_sim(joints, joint_velocities)
        entity.set_joint_position_target(joints)
        entity.set_joint_velocity_target(joint_velocities)
        entity.reset()
        self.sim.sim.forward()
        self.scene.update(self.dt)

    def set_task_start(self, task_data):
        self.floor_z = task_data["floor_z"]
        yaw = math.radians(task_data['start_yaw_degrees'])
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type == "humanoid":
                position = [*task_data['start_xy'], task_data['floor_z'] + robot.default_root_pos[2]]
                rotation = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
                robot.entity_origin_pose = position + rotation
                robot.articulation_cfg.init_state.pos = tuple(position)
                robot.articulation_cfg.init_state.rot = tuple(rotation)
                if self.robot_key and idx < len(self.robot_key):
                    entity = self.robot_key[idx]
                    root = entity.data.default_root_state
                    pose = torch.tensor(position + rotation, dtype=root.dtype, device=root.device)
                    root[:, :7] = pose
                    root[:, 7:] = 0.0

    def align_settled_task_start(self):
        """Remove horizontal WBC warm-up drift without undoing standing height or balance posture."""
        from isaaclab.utils.math import quat_conjugate, quat_mul, yaw_quat

        for robot, entity in zip(self.robot_list, self.robot_key):
            if robot.robot_type != 'humanoid':
                continue
            root = entity.data.root_state_w.clone()
            default = entity.data.default_root_state
            root[:, :2] = default[:, :2] + self.scene.env_origins[:, :2]
            relative = quat_mul(quat_conjugate(yaw_quat(root[:, 3:7])), root[:, 3:7])
            root[:, 3:7] = quat_mul(default[:, 3:7], relative)
            root[:, 7:] = 0.0
            entity.write_root_state_to_sim(root)
        self.sim.sim.forward()
        self.scene.update(self.dt)

    def _load_camera_cfg(self, config: DictConfig):
        was_struct = OmegaConf.is_struct(config)
        OmegaConf.set_struct(config, False)

        def _get_robot_mount_name(i: int, idx: int):
            if not self.use_scene_cfg[i]:
                return f"robot{idx - 1}", idx
            return f"robot{idx}", idx + 1

        def _apply_camera_cfg(camera_cfg: dict, target_cfg: dict, robot_mount_name: str):
            target_cfg["mount_link"] = f"{robot_mount_name}/{camera_cfg['link']}"
            pos = camera_cfg.get("pos", None)
            if pos is not None:
                target_cfg["pos"] = pos
            ori = camera_cfg.get("ori", None)
            if ori is not None:
                target_cfg["ori"] = ori
            type = camera_cfg.get("type", None)
            if type is not None:
                target_cfg["type"] = type
            mesh = camera_cfg.get("mesh", None)
            if mesh is not None:
                target_cfg["mesh"] = mesh

        try:
            # wrist camera
            idx = 0
            for i, robot in enumerate(self.robot_list):
                if robot.type != "target":
                    continue
                robot_mount_name, idx = _get_robot_mount_name(i, idx)
                camera_cfg = getattr(robot, "camera", None)
                if camera_cfg is None:
                    continue

                for camera in camera_cfg:
                    name = camera.get("name", None)
                    if name.endswith("_wrist"):
                        if self.target_arm_nums == 1:
                            camera_name = name
                        elif self.target_arm_nums == 2:
                            camera_name = (
                                name.replace("cam_", "cam_left_", 1)
                                if i == 0
                                else name.replace("cam_", "cam_right_", 1)
                            )
                        else:
                            camera_name = f"{name}{i}"
                    elif not self.use_scene_cfg[i]:
                        continue
                    else:
                        camera_name = name

                    config[camera_name] = {
                        "camera": {},
                    }
                    _apply_camera_cfg(
                        camera,
                        config[camera_name]["camera"],
                        robot_mount_name,
                    )
        finally:
            OmegaConf.set_struct(config, was_struct)

    def _setup_robot_key(self):
        idx = 0
        for i in range(len(self.robot_list)):
            if not self.use_scene_cfg[i]:
                self.robot_key.append(self.scene[f"robot{idx - 1}"])
            else:
                self.robot_key.append(self.scene[f"robot{idx}"])
                idx += 1
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type == "humanoid":
                continue
            robot.gripper_joint_indices, gripper_names = self.robot_key[idx].find_joints(robot.gripper_joints_name)
            robot.gripper_joints_name = gripper_names

            if robot.robot_type == "arm":
                robot.arm_joint_indices, arm_names = self.robot_key[idx].find_joints(robot.arm_joints_name)
                robot.arm_joints_name = arm_names
                robot.action_dim = len(robot.arm_joint_indices)

            robot.base_link_origin_pose = self.get_link_pose(
                robot,
                link_name=robot.base_link,
                env_idx_list=[0],
                is_relative=True,
            )[0]

    def initialize(self, sim: LivinNavigationEnv):
        self.sim = sim
        self.scene = sim.scene

    def close(self):
        self.control_manager.reset()
        self.robot_key.clear()
        self.sim = self.scene = None
        self.robot_origin_endpose = [dict() for _ in range(self.num_envs)]
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]

    def build_scene_cfg(self, num_envs, env_spacing, replicate_physics=False):
        scene_cfg = InteractiveSceneCfg(
            num_envs=num_envs,
            env_spacing=env_spacing,
            replicate_physics=replicate_physics,
        )
        for idx, robot in enumerate(self.robot_list):
            if self.use_scene_cfg[idx]:
                setattr(scene_cfg, f"robot{idx}", robot.articulation_cfg)
        return scene_cfg

    def _set_robot_obs_name(self):
        arm_robots = [robot for robot in self.robot_list if robot.robot_type == "arm"]
        if self.target_arm_nums == 1:
            other_idx = 0
            for _, robot in enumerate(arm_robots):
                if robot.type == "target":
                    robot.arm_name = "arm"
                    robot.gripper_name = "ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        elif self.target_arm_nums == 2:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(arm_robots):
                if robot.type == "target":
                    if target_idx == 0:
                        robot.arm_name = "left_arm"
                        robot.gripper_name = "left_ee"
                        target_idx += 1
                    elif target_idx == 1:
                        robot.arm_name = "right_arm"
                        robot.gripper_name = "right_ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        else:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(arm_robots):
                if robot.type == "target":
                    robot.arm_name = f"arm{target_idx}"
                    robot.gripper_name = f"ee{target_idx}"
                    target_idx += 1
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1

    def _import_symbol(self, module_path: str, symbol_name: str):
        module = import_module(module_path, package=__package__)
        return getattr(module, symbol_name)

    def _attach_articulation_cfg(self, robot_name: str, robots, idx: int, cfg: dict):
        """
        Attach the Isaac Lab articulation configuration to robot instances.

        For single robot:
            robots[0] is the robot itself.

        For dual robots:
            robots[0] is left_robot.
            The scene init pose uses left_robot.entity_origin_pose by default.
        """
        if not isinstance(robots, tuple):
            robots = (robots,)

        articulation_cfg = self._get_robot_cfg(robot_name=robot_name, config=cfg)

        # Default rule:
        # - single robot: use robot.entity_origin_pose
        # - dual robot: use left_robot.entity_origin_pose
        base_pose = robots[0].entity_origin_pose
        if cfg is not None and "enabled_self_collisions" in cfg:
            articulation_cfg = articulation_cfg.replace(
                spawn=articulation_cfg.spawn.replace(
                    articulation_props=articulation_cfg.spawn.articulation_props.replace(
                        enabled_self_collisions=cfg["enabled_self_collisions"]
                    )
                )
            )

        articulation_cfg = articulation_cfg.replace(
            prim_path=f"{{ENV_REGEX_NS}}/robot{idx}",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=base_pose[:3],
                rot=base_pose[-4:],
                joint_pos=articulation_cfg.init_state.joint_pos,
            ),
        )

        for robot in robots:
            robot.articulation_cfg = articulation_cfg

        return robots[0] if len(robots) == 1 else robots

    def _get_robot(self, cfg: dict, idx: int):
        robot_name = cfg.get("robot_name", None)
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        if robot_name not in ROBOT_CLASS_REGISTRY:
            raise ValueError(f"No such robot: {robot_name}")

        robot_info = ROBOT_CLASS_REGISTRY[robot_name]
        module_name = robot_info["module"]
        class_names = robot_info["classes"]

        module_path = f".robot_class.{module_name}"

        robot_classes = [self._import_symbol(module_path, class_name) for class_name in class_names]

        robots = tuple(robot_class(cfg=cfg) for robot_class in robot_classes)

        return self._attach_articulation_cfg(
            robot_name=robot_name,
            robots=robots,
            idx=idx,
            cfg=cfg,
        )

    def _get_robot_cfg(self, robot_name=None, config=None):
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        if robot_name not in ROBOT_CONFIG_REGISTRY:
            raise ValueError(f"No such robot: {robot_name}")

        module_name = ROBOT_CONFIG_REGISTRY[robot_name]
        module = import_module(f".robot_config.{module_name}", package=__package__)

        return module.get_robot_config()


ROBOT_CLASS_REGISTRY = {
    "g1": {"module": "g1", "classes": ("G1",)},
}


ROBOT_CONFIG_REGISTRY = {
    "g1": "g1",
}
