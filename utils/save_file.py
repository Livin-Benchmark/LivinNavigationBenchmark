import os
from pathlib import Path
import subprocess

import numpy as np


class VideoStreamWriter:
    """Stream frames to an mp4 through a persistent ffmpeg pipe.

    Keeps a single ffmpeg process alive and flushes each frame to disk as soon
    as it arrives, so an episode's frames are never all held in memory at once.
    Use ``append`` per frame, then ``close`` to finalize a valid file or
    ``abort`` to discard the partial output.
    """

    def __init__(
        self,
        out_path: str,
        height: int,
        width: int,
        channels: int,
        fps: float = 30.0,
        is_rgb: bool = True,
    ) -> None:
        if channels == 3:
            pixel_format = "rgb24" if is_rgb else "bgr24"
        elif channels == 4:
            pixel_format = "rgba"
        else:
            raise ValueError(f"Unsupported channel count for video: {channels}")
        self.out_path = out_path
        self.height = height
        self.width = width
        self.channels = channels
        self.fps = fps
        self.n_frames = 0
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                pixel_format,
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                out_path,
            ],
            stdin=subprocess.PIPE,
        )

    def append(self, frame: np.ndarray) -> None:
        if self.proc is None:
            raise RuntimeError("Cannot append to a closed VideoStreamWriter.")
        if frame.shape != (self.height, self.width, self.channels):
            raise ValueError(
                f"Frame shape {tuple(frame.shape)} does not match writer ({self.height}x{self.width}x{self.channels})."
            )
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self.proc.stdin.write(frame.tobytes())
        self.n_frames += 1

    def close(self, *, announce: bool = True) -> None:
        if self.proc is None:
            return
        try:
            try:
                self.proc.stdin.close()
            finally:
                exit_code = self.proc.wait()
            if exit_code != 0:
                raise OSError(f"ffmpeg failed while finalizing `{self.out_path}`.")
        finally:
            self.proc = None
        if announce:
            print(
                f"🎬 Video is saved to `{self.out_path}`, containing "
                f"\033[94m{self.n_frames}\033[0m frames at {self.width}×{self.height} "
                f"resolution and {self.fps} FPS."
            )

    def abort(self) -> None:
        """Kill the ffmpeg process and remove the partial output file."""
        if self.proc is not None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.kill()
                self.proc.wait()
            except Exception:
                pass
            self.proc = None
        try:
            Path(self.out_path).unlink(missing_ok=True)
        except Exception:
            pass
