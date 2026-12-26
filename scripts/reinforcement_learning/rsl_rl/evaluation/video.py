# SPDX-License-Identifier: BSD-3-Clause
"""One headless LW camera frame per recorded transition, before automatic resets."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

SIZE = (640, 384)
DEFAULT_OFFSET = (2.0, -2.0, 1.2)


def check_offset(values):
    if (not isinstance(values, list) or len(values) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
            or math.hypot(*values[:2]) < 1e-6):
        raise ValueError("camera offset must be three finite numbers with a nonzero horizontal component")
    return [float(v) for v in values]


def parse_offset(text):
    return check_offset(json.loads(text) if text is not None else list(DEFAULT_OFFSET))


def configure_viewer(sim):
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    newton = isinstance(sim.physics, NewtonCfg)
    viewer = NewtonGLBackendCfg(show_collision=newton)
    sim.visualizer_cfgs = [VisualizerCfg(backend=viewer, headless=True, window=WindowCfg(size=SIZE))]
    sim.default_visualizer_cfg = None
    if newton:
        # Keep the same shape table as headless LW. Otherwise enabling GL adds
        # visual-only entries to body_shapes, changing ROA material bindings.
        # Newton draws the existing link collision geometry in this mode.
        sim.physics.load_visual_shapes = False


def video_metadata(offset, fps, frames, sha256):
    return dict(visualizer="newton_gl", target="robot", environment_index=0, offset_m=check_offset(offset),
                sampling_phase="post_physics_pre_reset", codec="h264", resolution=list(SIZE),
                fps=fps, frames=frames, sha256=sha256)


def encoder_binary():
    import imageio_ffmpeg

    binary = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not binary.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("use the FFmpeg binary from the active Python environment")
    return str(binary)


def inspect_video(path, offset, fps, frames):
    """Verify every decoded H.264 frame and its timestamp without retaining pixel buffers."""
    command = [encoder_binary(), "-nostdin", "-loglevel", "error", "-xerror", "-c:v", "h264", "-i", str(path),
               "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "framehash", "-hash", "sha256", "-"]
    required = {f"#tb 0: 1/{fps:g}", f"#dimensions 0: {SIZE[0]}x{SIZE[1]}"}
    count = 0
    first = None
    changed = False
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as decoder:
        for line in decoder.stdout:
            if line.startswith("#"):
                required.discard(line.strip())
                continue
            stream, dts, pts, duration, size, digest = line.split(",")
            if (int(stream) or int(dts) != count or int(pts) != count or int(duration) != 1
                    or int(size) != math.prod(SIZE) * 3 // 2):
                raise ValueError("invalid LW frame size or timestamp")
            first = first or digest
            changed |= digest != first
            count += 1
    if decoder.returncode or required or count != frames or (frames > 1 and not changed):
        raise ValueError(f"invalid, incomplete or frozen LW video ({count}/{frames} frames)")
    with path.open("rb") as stream:
        return video_metadata(offset, fps, count, hashlib.file_digest(stream, "sha256").hexdigest())


class FollowVideo:
    """Attach only for the measured rollout. No warm-up step, extra reset or frame backlog."""

    def __init__(self, raw, path, offset, duration):
        self.recorder = raw.recorder_manager.get_term("transition")
        self.sim = raw.sim
        self.path = Path(path)
        self.offset = check_offset(offset)
        self.duration = duration
        self.fps = 1.0 / raw.step_dt
        self.count = 0
        if raw.num_envs != 1 or len(self.sim.visualizers) != 1 or self.recorder.video is not None:
            raise ValueError("LW follow video requires one environment and one visualizer")
        self.viewer = self.sim.visualizers[0]
        if not self.viewer.cfg.headless or self.viewer.cfg.backend.visualizer_type != "newton":
            raise ValueError("LW video requires a headless Newton GL viewer")

    def __enter__(self):
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(self.path)
        # Stream to the bundled encoder. -n also refuses a file created after the path check.
        command = [encoder_binary(), "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(self.fps), "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-f", "mp4", str(self.path)]
        self.encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.recorder.video = self
        return self

    def capture(self, step, target):
        import numpy as np

        if step != self.count + 1 or step > self.duration or not all(map(math.isfinite, target)):
            raise ValueError("camera transition out of sequence or nonfinite robot position")
        self.sim.set_camera_view([a + b for a, b in zip(target, self.offset, strict=True)], target)
        frame = self.viewer.render_rgb_array()
        if frame is None or frame.shape != (SIZE[1], SIZE[0], 3) or frame.dtype != np.uint8 or not frame.any():
            raise ValueError("missing or invalid Newton RGB frame")
        if self.encoder.stdin.write(frame.tobytes()) != frame.nbytes:
            raise OSError("short write to video encoder")
        self.count = step

    def __exit__(self, exc_type, exc, tb):
        self.recorder.video = None
        try:
            self.encoder.stdin.close()
        finally:
            try:
                code = self.encoder.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.encoder.kill()
                self.encoder.wait()
                raise
        if exc_type is None:
            if code or self.count != self.duration:
                raise ValueError(f"LW encoder exit={code}, recorded {self.count}/{self.duration} frames")
            self.metadata = inspect_video(self.path, self.offset, self.fps, self.duration)
