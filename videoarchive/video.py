"""Video I/O through FFmpeg pipes (raw 8-bit luma frames)."""
from __future__ import annotations

import json
import shutil
import subprocess
from typing import Iterator

import numpy as np


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found in PATH")
    return exe


def probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,r_frame_rate,codec_name,nb_read_packets,pix_fmt:format=duration,size",
         "-of", "json", path], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    st = info["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    return {
        "width": int(st["width"]), "height": int(st["height"]),
        "fps": float(num) / float(den), "codec": st.get("codec_name"),
        "frames": int(st.get("nb_read_packets", 0) or 0), "pix_fmt": st.get("pix_fmt"),
        "duration": float(info.get("format", {}).get("duration", 0) or 0),
        "size": int(info.get("format", {}).get("size", 0) or 0),
    }


CODEC_ARGS = {
    "libx264": lambda crf, preset: ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"],
    "libx265": lambda crf, preset: ["-c:v", "libx265", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"],
    "libvpx-vp9": lambda crf, preset: ["-c:v", "libvpx-vp9", "-crf", str(crf), "-b:v", "0", "-row-mt", "1",
                                       "-deadline", "good", "-cpu-used", "4", "-pix_fmt", "yuv420p"],
    "libsvtav1": lambda crf, preset: ["-c:v", "libsvtav1", "-crf", str(crf), "-preset", "8", "-pix_fmt", "yuv420p"],
    "ffv1": lambda crf, preset: ["-c:v", "ffv1", "-pix_fmt", "gray"],
}


class VideoWriter:
    def __init__(self, path: str, width: int, height: int, fps: int, codec: str = "libx264",
                 crf: int = 16, preset: str = "medium"):
        if codec not in CODEC_ARGS:
            raise ValueError(f"unsupported codec {codec}; choose from {sorted(CODEC_ARGS)}")
        cmd = [_ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               *CODEC_ARGS[codec](crf, preset)]
        if codec == "libx264":
            cmd += ["-g", str(fps * 4), "-movflags", "+faststart"]
        cmd += [path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.shape = (height, width)
        self.frames = 0

    def write(self, frame: np.ndarray, repeat: int = 1) -> None:
        assert frame.shape == self.shape and frame.dtype == np.uint8
        buf = frame.tobytes()
        for _ in range(repeat):
            self.proc.stdin.write(buf)
        self.frames += repeat

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_frames(path: str, max_frames: int | None = None, start: float | None = None,
                duration: float | None = None, info: dict | None = None) -> Iterator[np.ndarray]:
    """Yield luma frames (uint8, HxW) at the file's native resolution.

    ``start``/``duration`` (seconds) select a time segment (accurate seek)."""
    info = info or probe(path)
    w, h = info["width"], info["height"]
    seek = []
    if start:
        seek += ["-ss", f"{start:.6f}"]
    if duration:
        seek += ["-t", f"{duration:.6f}"]
    cmd = [_ffmpeg(), "-v", "error", *seek, "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    # stderr is discarded: stopping early (inspect) makes ffmpeg complain about a broken pipe
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 4)
    size = w * h
    n = 0
    try:
        while max_frames is None or n < max_frames:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
            n += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
