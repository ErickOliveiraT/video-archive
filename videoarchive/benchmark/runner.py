"""Experiment runner: encode -> channel -> decode, with ground-truth error measurement."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace

import numpy as np

from .. import protocol as P
from ..decoder import DecodeOptions, decode_video
from ..pipeline import EncodePlan, encode_file
from .channels import apply_channel


def make_test_file(path: str, size: int, seed: int = 1234) -> str:
    rng = np.random.default_rng(seed)
    with open(path, "wb") as f:
        f.write(rng.integers(0, 256, size, dtype=np.uint8).tobytes())
    return path


def size_for_frames(p: P.Params, n_frames: int) -> int:
    from ..encoder import FrameBuilder
    fb = FrameBuilder(p, 0)
    return max(1, n_frames * fb.payload_size - 400)


def config_key(p: P.Params) -> str:
    return (f"{p.width}x{p.height}_c{p.cell}_b{p.level_bits}_h{p.hold}_n{p.inner_nsym}"
            f"_o{int(p.outer_ratio * 100)}_crf{p.crf}_s{p.shape}{'_roll' if p.rolling else ''}")


STREAM_ID = 0x1234ABCD


def _encode_task(workdir: str, p: P.Params, n_frames: int, file_size: int | None):
    key = config_key(p)
    src = os.path.join(workdir, f"{key}.bin")
    vid = os.path.join(workdir, f"{key}.mp4")
    size = file_size or size_for_frames(p, n_frames)
    make_test_file(src, size)
    if not os.path.exists(vid):
        st = encode_file(src, vid, p, stream_id=STREAM_ID, created=0)
        return key, st.metrics(p)
    return key, {}


def _channel_task(workdir: str, p: P.Params, channel: str, dopts: dict, keep: bool):
    key = config_key(p)
    src = os.path.join(workdir, f"{key}.bin")
    vid = os.path.join(workdir, f"{key}.mp4")
    out = os.path.join(workdir, f"{key}__{channel}.mkv")
    t0 = time.time()
    try:
        apply_channel(vid, out, channel, threads=2)
    except Exception as e:  # noqa: BLE001
        return {"config": key, "channel": channel, "error": f"channel failed: {e}"}
    t_chan = time.time() - t0
    plan = EncodePlan(src, p, stream_id=STREAM_ID, created=0)
    truth = lambda seq: plan.raw_frame_bytes(seq) if seq < plan.n_seq else None  # noqa: E731
    opts = DecodeOptions(truth=truth, **dopts)
    data, st = decode_video(out, opts)
    original = open(src, "rb").read()
    ok = data == original
    row = {
        "config": key, "channel": channel, "params": p.to_dict(), "decode_opts": dopts,
        "success": bool(ok), "raw_ber": st.raw_ber, "raw_byte_er": st.raw_byte_er,
        "codewords": st.codewords, "cw_failed": st.codewords_failed,
        "cw_corrected": st.codewords_corrected, "cw_erasure_assisted": st.codewords_erasure_assisted,
        "bytes_corrected": st.bytes_corrected, "segments_outer_recovered": st.segments_outer_recovered,
        "segments_unrecoverable": st.segments_unrecoverable, "synced": st.synced_frames,
        "video_frames": st.video_frames, "unique_seqs": st.unique_seqs, "expected_seqs": st.expected_seqs,
        "data_frames_missing": st.data_frames_missing, "error": st.error,
        "decode_s": st.seconds, "channel_s": t_chan, "channel_video_size": os.path.getsize(out),
    }
    if not keep:
        os.remove(out)
    return row


def run_grid(params_list: list[P.Params], channels: list[str], workdir: str, results_path: str,
             n_frames: int = 16, file_size: int | None = None, workers: int = 6,
             dopts: dict | None = None, keep: bool = False, log=print) -> list[dict]:
    os.makedirs(workdir, exist_ok=True)
    dopts = dopts or {}
    metrics = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_encode_task, workdir, p, n_frames, file_size) for p in params_list]
        for f in as_completed(futs):
            k, m = f.result()
            metrics[k] = m
        futs = {ex.submit(_channel_task, workdir, p, ch, dopts, keep): (p, ch) for p in params_list for ch in channels}
        rows = []
        with open(results_path, "a") as fo:
            for f in as_completed(futs):
                row = f.result()
                row["encode_metrics"] = metrics.get(row["config"], {})
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                log(f"{row['config']:<40} {row['channel']:<22} ok={row.get('success')} "
                    f"ber={row.get('raw_ber', float('nan')):.2e} byte_er={row.get('raw_byte_er', float('nan')):.2e} "
                    f"cw_fail={row.get('cw_failed')} {row.get('error', '')}")
    return rows
