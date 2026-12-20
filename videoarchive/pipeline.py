"""High-level encode pipeline: file -> stream -> frames -> video."""
from __future__ import annotations

import math
import os
import secrets
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import protocol as P
from .binary import build_stream
from .encoder import FrameBuilder, render_frame
from .fec import outer
from .video import VideoWriter


@dataclass
class EncodeStats:
    file_size: int
    stream_size: int
    video_size: int
    data_frames: int
    parity_frames: int
    filler_frames: int
    video_frames: int
    n_groups: int
    group_size: int
    parity_per_group: int
    payload_per_frame: int
    raw_bytes_per_frame: int
    cells_per_frame: int
    seconds: float
    duration_s: float
    inner_n: int = 255

    def metrics(self, p: P.Params) -> dict:
        pixels = p.width * p.height
        n_payload_frames = self.data_frames + self.parity_frames
        return {
            "file_size": self.file_size,
            "video_size": self.video_size,
            "expansion": self.video_size / max(1, self.file_size),
            "video_frames": self.video_frames,
            "data_frames": self.data_frames,
            "parity_frames": self.parity_frames,
            "payload_bytes_per_data_frame": self.payload_per_frame,
            "useful_bytes_per_video_frame": self.file_size / max(1, self.video_frames),
            "useful_bits_per_pixel": 8 * self.payload_per_frame / pixels,
            "useful_bits_per_pixel_per_video_frame": 8 * self.file_size / max(1, self.video_frames) / pixels,
            "redundancy_overhead": (self.raw_bytes_per_frame * n_payload_frames) / max(1, self.stream_size) - 1,
            "throughput_Bps": self.file_size / max(1e-9, self.duration_s),
            "encode_seconds": self.seconds,
        }


def plan_groups(stream_len: int, payload_size: int, p: P.Params):
    D = max(1, math.ceil(stream_len / payload_size))
    if p.outer_ratio <= 0:
        return D, 1, 0
    gmax = min(p.group_max, 255 - max(1, math.ceil(p.group_max * p.outer_ratio)))
    NG = math.ceil(D / gmax)
    G = math.ceil(D / NG)
    NP = max(1, math.ceil(G * p.outer_ratio))
    if G + NP > 256:
        raise ValueError("outer group too large")
    return D, NG, NP


class EncodePlan:
    """All frame payloads of one archive (data + cross-frame parity)."""

    def __init__(self, path: str, p: P.Params, stream_id: int | None = None, created: int | None = None):
        self.p = p
        self.stream, self.container = build_stream(path, p.to_dict(), created)
        self.sid = secrets.randbits(32) if stream_id is None else stream_id
        self.fb = FrameBuilder(p, self.sid)
        self.D, self.NG, self.NP = plan_groups(self.stream.size, self.fb.payload_size, p)
        self.G = math.ceil(self.D / self.NG)
        padded = np.zeros(self.D * self.fb.payload_size, dtype=np.uint8)
        padded[: self.stream.size] = self.stream
        self.frames = padded.reshape(self.D, self.fb.payload_size)
        self.parity: dict[tuple[int, int], np.ndarray] = {}
        if self.NP:
            for g in range(self.NG):
                rows = np.zeros((self.G, self.fb.payload_size), dtype=np.uint8)
                for i in range(self.G):
                    d = i * self.NG + g
                    if d < self.D:
                        rows[i] = self.frames[d]
                par = outer.encode_parity(rows, self.NP)
                for j in range(self.NP):
                    self.parity[(g, j)] = par[j]

    @property
    def n_seq(self) -> int:
        return self.D + self.NG * self.NP

    def payload(self, seq: int) -> tuple[int, np.ndarray]:
        if seq < self.D:
            return P.FRAME_DATA, self.frames[seq]
        q = seq - self.D
        return P.FRAME_PARITY, self.parity[(q % self.NG, q // self.NG)]

    def header(self, ftype: int, seq: int, bands: int = 1, phase: int = 0) -> P.FrameHeader:
        p = self.p
        return P.FrameHeader(ftype, self.sid, seq, self.D, self.NG, self.NP, p.width, p.height, p.cell,
                             p.level_bits, p.inner_nsym, self.fb.n, modulation=p.shape, bands=bands, phase=phase)

    def seq_symbols(self, seq: int) -> np.ndarray:
        if 0 <= seq < self.n_seq:
            return self.fb.symbols(seq, self.payload(seq)[1])
        return self.fb.filler_symbols(1_000_000 + seq)

    def rolling_frames(self):
        """Yield video frames of the rolling update: band j of video frame (k, b)
        shows data frame k if j <= b else k-1.  Each band is shown `hold` times."""
        H = self.p.hold
        lay = self.fb.layout
        cut = P.band_rows(lay.rows, H) * lay.cols
        prev = self.seq_symbols(-1)
        for k in range(self.n_seq + 1):
            cur = self.seq_symbols(k)
            ftype = self.payload(k)[0] if k < self.n_seq else P.FRAME_TAIL
            for b in range(H if k < self.n_seq else H - 1):
                mix = prev.copy()
                mix[: cut[b + 1]] = cur[: cut[b + 1]]
                yield render_frame(lay, self.header(ftype, k, H, b), mix, self.p.shape)
            prev = cur

    def raw_frame_bytes(self, seq: int) -> np.ndarray:
        return self.fb.frame_bytes(seq, self.payload(seq)[1])

    def frame_image(self, seq: int) -> np.ndarray:
        ft, pl = self.payload(seq)
        return render_frame(self.fb.layout, self.header(ft, seq), self.fb.symbols(seq, pl), self.p.shape)

    def filler_image(self, i: int) -> np.ndarray:
        return render_frame(self.fb.layout, self.header(P.FRAME_FILLER, 0xFFFFFFFF), self.fb.filler_symbols(i),
                            self.p.shape)


def encode_file(path: str, out_path: str, p: P.Params, stream_id: int | None = None,
                plan: EncodePlan | None = None, created: int | None = None,
                progress: Callable[[int, int], None] | None = None) -> EncodeStats:
    """Encode ``path`` into the video ``out_path``.

    ``progress(frames_written, total_frames)`` is called regularly while frames
    are written; an exception raised by it aborts the encode (the partial video
    is left behind)."""
    t0 = time.time()
    pl = plan or EncodePlan(path, p, stream_id, created)
    lead = int(round(p.lead_seconds * p.fps))
    hold = max(1, p.hold)
    expected = 2 * lead + (pl.n_seq * hold + (hold - 1) if p.rolling and hold > 1 else pl.n_seq * hold)
    step = max(1, p.fps // 2)

    def tick(vw, force=False):
        if progress and (force or vw.frames % step < max(1, hold)):
            progress(vw.frames, expected)

    with VideoWriter(out_path, p.width, p.height, p.fps, p.codec, p.crf, p.preset) as vw:
        tick(vw, True)
        for i in range(lead):
            vw.write(pl.filler_image(i // hold))
        if p.rolling and hold > 1:
            for img in pl.rolling_frames():
                vw.write(img)
                tick(vw)
        else:
            for seq in range(pl.n_seq):
                vw.write(pl.frame_image(seq), repeat=hold)
                tick(vw)
        for i in range(lead):
            vw.write(pl.filler_image(100_000 + i // hold))
        total = vw.frames
    if progress:
        progress(total, total)
    return EncodeStats(
        file_size=pl.container.file_size, stream_size=int(pl.stream.size), video_size=os.path.getsize(out_path),
        data_frames=pl.D, parity_frames=pl.NG * pl.NP, filler_frames=2 * lead, video_frames=total,
        n_groups=pl.NG, group_size=pl.G, parity_per_group=pl.NP, payload_per_frame=pl.fb.payload_size,
        raw_bytes_per_frame=pl.fb.layout.raw_bytes, cells_per_frame=pl.fb.layout.n_cells,
        seconds=time.time() - t0, duration_s=total / p.fps, inner_n=pl.fb.n)
