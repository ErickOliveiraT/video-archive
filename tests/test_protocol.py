import hashlib

import numpy as np

from videoarchive import protocol as P
from videoarchive.encoder import bytes_to_symbols, render_frame
from videoarchive.decoder import demodulate, levels_to_bytes
from videoarchive.sync import FrameSync, canvas_homography, sample_grid


def test_frame_header_roundtrip():
    h = P.FrameHeader(P.FRAME_DATA, 0xDEADBEEF, 7, 100, 2, 6, 1920, 1080, 6, 1, 32, 255)
    b = h.pack()
    assert len(b) == P.FRAME_HEADER_SIZE
    assert P.FrameHeader.unpack(b) == h
    bad = bytearray(b); bad[5] ^= 1
    assert P.FrameHeader.unpack(bytes(bad)) is None


def test_container_roundtrip():
    c = P.ContainerHeader(123, hashlib.sha256(b"x").digest(), "näme.zip", "application/zip", 1, {"a": 1})
    blob = c.pack() + b"rest"
    c2, off = P.ContainerHeader.unpack(blob)
    assert c2 == c and blob[off:] == b"rest"


def test_layout_fits_canvas():
    for (w, h) in [(1920, 1080), (1280, 720), (3840, 2160)]:
        for cell in (3, 4, 6, 8):
            L = P.compute_layout(w, h, cell, 1)
            assert L.gx0 + L.cols * cell <= w - L.margin - L.bt_x
            assert L.gy0 + L.rows * cell <= h - L.margin - L.bt_y
            # header band does not overlap the data grid
            assert max(r[3] for r in L.header_cell_rects()) <= L.gy0


def test_symbols_roundtrip_levels():
    rng = np.random.default_rng(1)
    b = rng.integers(0, 256, 1000, dtype=np.uint8)
    for lb in (1, 2):
        lev = bytes_to_symbols(b, lb)
        vals = np.linspace(0, 255, 1 << lb)[lev] + rng.normal(0, 10, lev.size)
        lev2, rel = demodulate(vals.reshape(1, -1), lb)
        out, _ = levels_to_bytes(lev2, rel, lb, b.size)
        assert (out == b).all()


def test_sync_scaled_frame():
    import cv2
    L = P.compute_layout(1920, 1080, 6, 1)
    rng = np.random.default_rng(2)
    sym = rng.integers(0, 2, L.n_cells).astype(np.uint8)
    h = P.FrameHeader(P.FRAME_DATA, 1, 3, 10, 1, 1, 1920, 1080, 6, 1, 32, 255)
    img = render_frame(L, h, sym)
    small = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    hdr, hu = FrameSync().detect(small)
    assert hdr == h
    vals = sample_grid(small, canvas_homography(hu, L), L)
    lev, _ = demodulate(vals, 1)
    assert (lev == sym).mean() > 0.999
