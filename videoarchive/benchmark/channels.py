"""Simulated video channels (FFmpeg transcoding chains).

The YouTube models are *approximations* of the public delivery ladder: the
bitrates below are typical values observed for complex (high-entropy) 30 fps
content and are deliberately on the conservative side.  Real YouTube encodes
use multi-pass rate control and usually give comparable or better quality.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    codec: str                      # libx264 | libvpx-vp9 | libsvtav1
    width: int | None = None
    height: int | None = None
    bitrate_k: int | None = None    # target bitrate (ABR + VBV)
    crf: int | None = None          # or constant quality
    fps: float | None = None
    vf_pre: str = ""                # extra filters before scaling (eq, rotate, crop...)
    preset: str = "medium"
    gop: int = 150
    passes: int = 1

    def args(self, threads: int) -> list[str]:
        vf = []
        if self.vf_pre:
            vf.append(self.vf_pre)
        if self.fps:
            vf.append(f"fps={self.fps}")
        if self.width:
            vf.append(f"scale={self.width}:{self.height}:flags=bicubic")
        a = ["-vf", ",".join(vf)] if vf else []
        a += ["-pix_fmt", "yuv420p", "-threads", str(threads), "-an"]
        if self.codec == "libx264":
            a += ["-c:v", "libx264", "-preset", self.preset, "-g", str(self.gop)]
            if self.bitrate_k:
                a += ["-b:v", f"{self.bitrate_k}k", "-maxrate", f"{int(self.bitrate_k * 1.5)}k",
                      "-bufsize", f"{self.bitrate_k * 2}k"]
            else:
                a += ["-crf", str(self.crf if self.crf is not None else 23)]
        elif self.codec == "libvpx-vp9":
            a += ["-c:v", "libvpx-vp9", "-deadline", "good", "-cpu-used", "4", "-row-mt", "1",
                  "-tile-columns", "2", "-g", str(self.gop)]
            if self.bitrate_k:
                a += ["-b:v", f"{self.bitrate_k}k", "-maxrate", f"{int(self.bitrate_k * 1.5)}k",
                      "-bufsize", f"{self.bitrate_k * 2}k"]
            else:
                a += ["-b:v", "0", "-crf", str(self.crf if self.crf is not None else 35)]
        elif self.codec == "libsvtav1":
            a += ["-c:v", "libsvtav1", "-preset", "8", "-g", str(self.gop)]
            if self.bitrate_k:
                a += ["-b:v", f"{self.bitrate_k}k"]
            else:
                a += ["-crf", str(self.crf if self.crf is not None else 35)]
        else:
            raise ValueError(self.codec)
        return a


def _yt(codec, h, kbps, **kw):
    w = {1080: 1920, 720: 1280, 480: 854, 360: 640}[h]
    return [Stage(codec, w, h, bitrate_k=kbps, **kw)]


CHANNELS: dict[str, list[Stage]] = {
    "identity": [],
    # --- YouTube-like delivery ladder (30 fps) ---------------------------------
    "yt-h264-1080": _yt("libx264", 1080, 3000),
    "yt-vp9-1080": _yt("libvpx-vp9", 1080, 1800),
    "yt-av1-1080": _yt("libsvtav1", 1080, 1500),
    "yt-h264-720": _yt("libx264", 720, 1800),
    "yt-vp9-720": _yt("libvpx-vp9", 720, 1000),
    "yt-av1-720": _yt("libsvtav1", 720, 800),
    # --- two-pass variants (closer to YouTube's offline encoding) --------------------
    "yt2p-h264-1080": _yt("libx264", 1080, 3000, passes=2),
    "yt2p-h264-720": _yt("libx264", 720, 1800, passes=2),
    "yt2p-vp9-720": _yt("libvpx-vp9", 720, 1000, passes=2),
    # --- harsher than YouTube ---------------------------------------------------
    "harsh-h264-1080": _yt("libx264", 1080, 1500),
    "harsh-vp9-1080": _yt("libvpx-vp9", 1080, 900),
    "harsh-vp9-720": _yt("libvpx-vp9", 720, 500),
    "harsh-h264-480": _yt("libx264", 480, 700),
    # --- quality sweeps ------------------------------------------------------------
    **{f"h264-crf{c}": [Stage("libx264", crf=c)] for c in (23, 28, 33, 38)},
    **{f"vp9-{b}k": [Stage("libvpx-vp9", bitrate_k=b)] for b in (4000, 2000, 1000)},
    # --- chained / distorted ----------------------------------------------------------
    "double-h264-vp9-720": [Stage("libx264", 1920, 1080, bitrate_k=3000), Stage("libvpx-vp9", 1280, 720, bitrate_k=1000)],
    "triple-h264": [Stage("libx264", crf=28), Stage("libx264", 1280, 720, crf=28), Stage("libx264", 1920, 1080, crf=28)],
    "eq-vp9-1080": [Stage("libvpx-vp9", 1920, 1080, bitrate_k=1800,
                          vf_pre="eq=brightness=0.06:contrast=0.85:gamma=1.1:saturation=1.3")],
    "geom-h264-1080": [Stage("libx264", 1920, 1080, bitrate_k=3000,
                             vf_pre="rotate=0.4*PI/180:fillcolor=black,crop=iw*0.99:ih*0.99:iw*0.004:ih*0.006")],
    "fps25-h264-1080": [Stage("libx264", 1920, 1080, bitrate_k=3000, fps=25)],
    "fps60-vp9-1080": [Stage("libvpx-vp9", 1920, 1080, bitrate_k=2700, fps=60)],
    "pad-vp9-720": [Stage("libvpx-vp9", 1280, 720, bitrate_k=1000,
                          vf_pre="scale=iw*0.96:ih*0.96,pad=iw/0.96:ih/0.96:(ow-iw)/3:(oh-ih)/2:black")],
}

PROFILES: dict[str, list[str]] = {
    "youtube": ["yt-h264-1080", "yt-vp9-1080", "yt-av1-1080", "yt-h264-720", "yt-vp9-720", "yt-av1-720"],
    "harsh": ["harsh-h264-1080", "harsh-vp9-1080", "harsh-vp9-720", "harsh-h264-480"],
    "sweep": ["h264-crf23", "h264-crf28", "h264-crf33", "h264-crf38", "vp9-4000k", "vp9-2000k", "vp9-1000k"],
    "distort": ["double-h264-vp9-720", "triple-h264", "eq-vp9-1080", "geom-h264-1080", "fps25-h264-1080",
                "fps60-vp9-1080", "pad-vp9-720"],
}
PROFILES["twopass"] = ["yt2p-h264-1080", "yt2p-h264-720", "yt2p-vp9-720"]
PROFILES["full"] = (["identity"] + PROFILES["youtube"] + PROFILES["twopass"] + PROFILES["harsh"] + PROFILES["sweep"]
                    + PROFILES["distort"])


def apply_channel(src: str, dst: str, name: str, threads: int = 2) -> str:
    """Transcode ``src`` through channel ``name`` into ``dst`` (mp4/webm/mkv)."""
    stages = CHANNELS[name]
    if not stages:
        if os.path.abspath(src) != os.path.abspath(dst):
            subprocess.run(["cp", src, dst], check=True)
        return dst
    cur = src
    tmpdir = tempfile.mkdtemp(prefix="va-chan-", dir=os.path.dirname(os.path.abspath(dst)))
    try:
        for i, st in enumerate(stages):
            last = i == len(stages) - 1
            out = dst if last else os.path.join(tmpdir, f"s{i}.mkv")
            if st.passes == 2:
                log = os.path.join(tmpdir, f"pass{i}")
                cmds = [["ffmpeg", "-y", "-v", "error", "-i", cur, *st.args(threads), "-pass", "1",
                         "-passlogfile", log, "-f", "null", "-"],
                        ["ffmpeg", "-y", "-v", "error", "-i", cur, *st.args(threads), "-pass", "2",
                         "-passlogfile", log, out]]
            else:
                cmds = [["ffmpeg", "-y", "-v", "error", "-i", cur, *st.args(threads), out]]
            for cmd in cmds:
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError(f"ffmpeg failed ({name} stage {i}): {r.stderr[-800:]}")
            cur = out
    finally:
        for f in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, f))
        os.rmdir(tmpdir)
    return dst
