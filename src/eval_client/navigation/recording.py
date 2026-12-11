"""Episode results, event/trajectory streams and optional first- and third-person videos."""

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import tempfile
import time

from utils.task_metadata import public_metadata
from env.camera_manager.capture.render_sync import wait_for_latest_cameras

ROOT = Path(__file__).resolve().parents[3]

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(public_metadata(value), stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def update_metric_eligibility(report, reference_route):
    report['score_available'] = report.get('task_success') is not None
    report['valid_metric_sample'] = (
        report['score_available'] and not reference_route and completed_episode(report)
    )


def persist_episode_result(output, report, *, pointnav, reference_route, cleanup_errors):
    """Persist the latest score and remember write failures while cleanup proceeds."""
    # Scoring owns completed episodes. Failures can occur before scoring or during cleanup.
    if pointnav and report['termination_reason'] == 'runtime_error':
        report.update(task_success=False, collision_free_success=False, spl=0., ndtw=None, ndtw_applicable=False)
        report.setdefault('metrics', {}).update(spl=0., ndtw=None)
        report.setdefault('reference_status', 'runtime_error')
        report.setdefault('reference_length_m', None)
    update_metric_eligibility(report, reference_route)
    try:
        write_json(output / 'result.json', report)
    except Exception as exc:
        cleanup_errors.append(dict(resource='result.json', error=f'{type(exc).__name__}: {exc}'))


def read_episode_record(path):
    """An interrupted episode may leave a missing, unreadable or partial record."""
    try:
        # Opening a FIFO would block the batch after the simulator has already exited.
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def completed_episode(result):
    return bool(result and result.get('runtime_completed') is True
                and result.get('cleanup_completed') is True
                and result.get('termination_reason') != 'runtime_error')


class EpisodeRecorder:
    def __init__(self, output):
        self.stage_context = {}
        self.output = Path(output)
        self.trace = (self.output / "trace.jsonl").open("w")
        self.actual = []
        self.frames = []
        self.video = self.camera = None
        self.front_manager = self.front_camera = self.front_video = None
        self.initial_control_step = None
        self.video_wall_seconds = 0.0
        self.camera_config = None

    def start_episode(self, env, control_step, state, *, first_person, third_person, camera_config):
        self.env = env
        self.initial_control_step = control_step
        self.control_dt = env.trajectory_executor.control_dt
        if not (first_person or third_person):
            return
        from isaacsim.sensors.camera import Camera
        import yaml

        from utils.save_file import VideoStreamWriter

        self.camera_config = yaml.safe_load((ROOT / "env_cfg/recording/third_person.yml").read_text())
        width, height = self.camera_config["resolution"]
        # Capture on control-state boundaries, within the configured rate limit.
        interval = 1.0 / self.camera_config["max_fps"]
        self.video_interval_steps = max(1, math.ceil(interval / self.control_dt - 1e-9))
        self.video_fps = 1.0 / (self.video_interval_steps * self.control_dt)
        if first_person:
            from omegaconf import OmegaConf
            from env.navigation.cameras import select_cameras
            from env.camera_manager.camera_manager import CameraManager

            # A recording-only mount also works when the policy declares no front view.
            spec = OmegaConf.create(select_cameras(["front"], camera_config))
            self.front_manager = CameraManager(1, spec, env.device)
            self.front_manager.initialize(env.sim)
            self.front_manager.post_init()
            self.front_manager.init_camera_pose(use_randomization=False)
            self.front_camera = self.front_manager.cameras[0][0]
            self.front_camera.initialize()
            front_width, front_height = self.front_camera.get_resolution()
            self.front_video = VideoStreamWriter(str(self.output / "video/first_person.mp4"),
                                                 front_height, front_width, 3, fps=self.video_fps)
        if not third_person:
            return
        self.camera = Camera("/World/ThirdPerson", resolution=(width, height))
        self.camera.initialize()
        self.camera.set_clipping_range(*self.camera_config["clipping_range"])
        self.camera.set_horizontal_aperture(self.camera_config["horizontal_aperture"])
        self.camera.set_vertical_aperture(self.camera_config["horizontal_aperture"] * height / width)
        self.camera.set_focal_length(self.camera_config["focal_length"])
        self._follow_camera(state)
        self.video = VideoStreamWriter(str(self.output / "video/third_person.mp4"), height, width, 3, fps=self.video_fps)

    def _follow_camera(self, state):
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        import numpy as np
        from omni.physx import get_physx_scene_query_interface

        # Keep the selected world direction while translating with the robot.
        base = np.array(state["xyz"])
        config = self.camera_config
        anchor = base + np.array([0.0, 0.0, config["target_height_offset_m"]])
        radius = config["horizontal_distance_m"]
        azimuth = math.radians(config["azimuth_degrees"])
        boom = np.array([radius * math.cos(azimuth), radius * math.sin(azimuth),
                         radius * math.tan(math.radians(config["pitch_degrees"]))])
        length = float(np.linalg.norm(boom))
        direction = boom / length
        # The target lies inside the robot. Ignore its own shapes when checking
        # the boom, but keep all scene surfaces as camera obstacles.
        distances = []
        def on_hit(hit):
            path = str(hit.rigid_body or hit.collision)
            if not (path.endswith("/robot0") or "/robot0/" in path):
                distances.append(float(hit.distance))
            return True

        get_physx_scene_query_interface().raycast_all(
            tuple(anchor.tolist()), tuple(direction.tolist()), length, on_hit
        )
        if distances:
            length = max(config["minimum_boom_length_m"], min(distances) - config["obstacle_margin_m"])
        position = anchor + direction * length
        delta = anchor - position
        orientation = euler_angles_to_quat(
            np.array([0.0, math.atan2(-delta[2], math.hypot(*delta[:2])), math.atan2(delta[1], delta[0])])
        )
        self.camera.set_world_pose(position=position, orientation=orientation)
        return position.tolist(), orientation.tolist()

    def record(self, event):
        if event["event"] not in ("episode_start", "state"):
            return
        state = dict(event["state"], **self.stage_context)
        fall_monitor = getattr(self.env, "navigation_fall_monitor", None)
        if fall_monitor is not None:
            state["navigation_fall_active"] = fall_monitor.fallen
        step = state["control_steps"] - self.initial_control_step
        state["time"] = step * self.control_dt
        state["episode_control_steps"] = step
        if "physics_steps" in event:
            state["episode_physics_steps"] = event["physics_steps"]
        if "command" in event:
            # Follower output for this control step; kept apart from policy diagnostics.
            state["follower_command"] = event["command"]
        if "follower_diagnostics" in event:
            state["follower_diagnostics"] = event["follower_diagnostics"]
        self.actual.append(state["xyz"])
        self.trace.write(json.dumps(public_metadata(state)) + "\n")
        if (self.front_video or self.video) and step % self.video_interval_steps == 0:
            capture_started = time.monotonic()
            before = self.env.sim.sim.current_time
            if self.video:
                camera_position, camera_orientation = self._follow_camera(state)
            wait_for_latest_cameras(self.env, env_ids=[0])
            if self.env.sim.sim.current_time != before:
                raise RuntimeError("Capture advanced physics")
            if self.front_video:
                self.front_video.append(self.front_camera.get_rgba()[:, :, :3])
            if self.video:
                self._record_third_person_frame(state, camera_position, camera_orientation)
            self.video_wall_seconds += time.monotonic() - capture_started

    def _record_third_person_frame(self, state, camera_position, camera_orientation):
        rgba = self.camera.get_rgba()
        width, height = self.camera_config["resolution"]
        if rgba.shape != (height, width, 4):
            raise RuntimeError(f"Expected {width}x{height} RGBA third-person frame, got {rgba.shape}")
        self.video.append(rgba[:, :, :3])
        self.frames.append(
            dict(
                frame=len(self.frames),
                time=state["time"],
                camera_position=camera_position,
                camera_orientation_wxyz=camera_orientation,
            )
        )

    def finish_video(self):
        with ExitStack() as cleanup:
            if self.front_video:
                video, self.front_video = self.front_video, None
                cleanup.callback(video.close)
            if self.video:
                video, self.video = self.video, None
                video.close()
                write_json(self.output / "video/metadata.json", dict(
                    fps=self.video_fps, control_dt=self.control_dt,
                    interval_control_steps=self.video_interval_steps,
                    resolution=self.camera_config["resolution"], camera_config=self.camera_config,
                    capture_wall_seconds=self.video_wall_seconds, frames=self.frames))

    def close(self):
        from env.camera_manager.recording_camera import destroy_recording_camera

        with self.trace, ExitStack() as cleanup:
            if self.front_manager is not None:
                cleanup.callback(self.front_manager.destroy)
            cleanup.callback(destroy_recording_camera, self.front_camera)
            cleanup.callback(destroy_recording_camera, self.camera)
            self.finish_video()
