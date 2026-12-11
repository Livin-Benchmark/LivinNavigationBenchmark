from types import SimpleNamespace

import numpy as np
import pytest

from env.observation_manager import obs_manager
from utils.save_file import VideoStreamWriter


def test_each_camera_publishes_only_its_declared_fields(monkeypatch):
    camera = SimpleNamespace(get_resolution=lambda: (3, 2), get_clipping_range=lambda: (0.1, 10.0))
    rgb = np.zeros((2, 3, 4), dtype=np.uint8)
    depth = np.ones((2, 3, 1), dtype=np.float32)
    samples = [{"rgb": [{"data": rgb}]}, {"distance_to_image_plane": [{"data": depth}]}]
    captures = []
    monkeypatch.setattr(obs_manager, "wait_for_latest_cameras", lambda env, env_ids: captures.append(env_ids))
    env = SimpleNamespace(
        camera_manager=SimpleNamespace(camera_names=[["front", "left"]], cameras=[[camera, camera]]),
        camera_config={"front": {"fields": ["color"]}, "left": {"fields": ["depth"], "depth": {}}},
        capture_manager=SimpleNamespace(step=lambda env_ids: samples),
        task_data={"instruction": "Turn left."},
    )
    obs = obs_manager.NavigationObservations(env).capture(origin=None)
    assert captures == [[0]]
    assert obs["instruction"] == "Turn left."
    assert set(obs["vision"]["front"]) == {"color"}
    assert set(obs["vision"]["left"]) == {"depth"}
    np.testing.assert_array_equal(obs["vision"]["front"]["color"], rgb[:, :, :3])
    np.testing.assert_array_equal(obs["vision"]["left"]["depth"], depth[:, :, 0])


def test_rgb_video_rejects_rgba_without_writing_a_partial_frame(tmp_path):
    writer = VideoStreamWriter(str(tmp_path / "rgb.mp4"), 16, 16, 3)
    try:
        with pytest.raises(ValueError, match="Frame shape"):
            writer.append(np.zeros((16, 16, 4), dtype=np.uint8))
        assert writer.n_frames == 0
        writer.append(np.zeros((16, 16, 3), dtype=np.uint8))
    finally:
        writer.close()
