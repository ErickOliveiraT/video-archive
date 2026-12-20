"""End-to-end robustness: frame loss, duplication, reordering, corruption, truncation."""
import hashlib
import os

import numpy as np
import pytest

from videoarchive import protocol as P
from videoarchive.decoder import DecodeOptions, StreamDecoder
from videoarchive.pipeline import encode_file
from videoarchive.video import read_frames


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    d = tmp_path_factory.mktemp("rob")
    src = d / "data.bin"
    rng = np.random.default_rng(42)
    src.write_bytes(rng.integers(0, 256, 60_000, dtype=np.uint8).tobytes())
    vid = d / "data.mp4"
    p = P.Params(width=960, height=540, cell=4, hold=2, inner_nsym=32, outer_ratio=0.25, group_max=40,
                 lead_seconds=0.2, crf=12, preset="fast")
    st = encode_file(str(src), str(vid), p)
    frames = list(read_frames(str(vid)))
    # group video frames by sequence number using the decoder's sync
    dec = StreamDecoder()
    seqs = []
    for f in frames:
        h, _ = dec.sync.detect(f)
        seqs.append(None if h is None or h.frame_type == P.FRAME_FILLER else h.seq)
    return {"src": src.read_bytes(), "frames": frames, "seqs": seqs, "stats": st}


def run(frames):
    dec = StreamDecoder(DecodeOptions(batch=8))
    for f in frames:
        dec.feed(f)
    return dec.finish()


def test_clean(archive):
    data, st = run(archive["frames"])
    assert data == archive["src"] and st.success
    assert st.codewords_failed == 0


def test_lost_frames_recovered_by_outer_code(archive):
    st0 = archive["stats"]
    lost = {1, 3}  # whole data frames disappear (all copies)
    assert len(lost) <= st0.parity_per_group
    frames = [f for f, s in zip(archive["frames"], archive["seqs"]) if s not in lost]
    data, st = run(frames)
    assert data == archive["src"]
    assert st.data_frames_missing == 2 and st.segments_outer_recovered > 0


def test_duplicated_and_reordered_frames(archive):
    rng = np.random.default_rng(1)
    blocks = {}
    for f, s in zip(archive["frames"], archive["seqs"]):
        if s is not None:
            blocks.setdefault(s, []).append(f)
    order = list(blocks)
    rng.shuffle(order)
    frames = []
    for s in order:
        frames += blocks[s] * int(rng.integers(1, 4))  # duplicates
    frames += blocks[order[0]]  # late duplicate of an already decoded frame
    data, st = run(frames)
    assert data == archive["src"]


def test_localised_corruption(archive):
    rng = np.random.default_rng(2)
    frames = []
    for f in archive["frames"]:
        g = f.copy()
        h, w = g.shape
        y, x = int(rng.integers(h // 5, h - 120)), int(rng.integers(20, w - 160))
        g[y:y + 60, x:x + 120] = rng.integers(0, 256, (60, 120), dtype=np.uint8)  # noise blotch
        frames.append(g)
    data, st = run(frames)
    assert data == archive["src"]
    assert st.codewords_corrected > 0


def test_truncated_start_and_end(archive):
    seqs = archive["seqs"]
    first_payload = next(i for i, s in enumerate(seqs) if s is not None)
    # drop lead-in plus every copy of data frame 0 (holds the container header!) and the tail
    start = first_payload + sum(1 for s in seqs if s == 0)
    frames = archive["frames"][start:len(seqs) - 6]
    data, st = run(frames)
    assert data == archive["src"]


def test_unrecoverable_fails_cleanly(archive):
    st0 = archive["stats"]
    lost = set(range(0, st0.parity_per_group + 2))
    frames = [f for f, s in zip(archive["frames"], archive["seqs"]) if s not in lost]
    data, st = run(frames)
    assert data is None and not st.success and st.error


def test_brightness_contrast_change(archive):
    frames = [np.clip(f.astype(np.float32) * 0.7 + 40, 0, 255).astype(np.uint8) for f in archive["frames"]]
    data, st = run(frames)
    assert data == archive["src"]


def test_gradient_illumination(archive):
    h, w = archive["frames"][0].shape
    ramp = np.linspace(0.75, 1.1, w)[None, :] * np.linspace(0.9, 1.05, h)[:, None]
    frames = [np.clip(f * ramp + 10, 0, 255).astype(np.uint8) for f in archive["frames"]]
    data, st = run(frames)
    assert data == archive["src"]


def test_rolling_update_roundtrip(tmp_path):
    src = tmp_path / "r.bin"
    rng = np.random.default_rng(7)
    src.write_bytes(rng.integers(0, 256, 30_000, dtype=np.uint8).tobytes())
    vid = tmp_path / "r.mp4"
    p = P.Params(width=960, height=540, cell=4, hold=3, rolling=True, inner_nsym=32, outer_ratio=0.25,
                 lead_seconds=0.2, crf=12, preset="fast")
    encode_file(str(src), str(vid), p)
    frames = list(read_frames(str(vid)))
    data, st = run(frames)
    assert data == src.read_bytes()
    # drop every third video frame (each band is shown 3 times -> still complete)
    data, st = run([f for i, f in enumerate(frames) if i % 3 != 1])
    assert data == src.read_bytes()
