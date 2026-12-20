"""Payload bytes -> visual symbols -> frame images."""
from __future__ import annotations

import numpy as np

from . import protocol as P
from .fec import rs

# Gray-coded intensity levels (adjacent levels differ in one bit)
GRAY = {1: np.array([0, 1]), 2: np.array([0, 1, 3, 2])}
GRAY_INV = {k: np.argsort(v) for k, v in GRAY.items()}


def level_values(level_bits: int, lo: int = 0, hi: int = 255) -> np.ndarray:
    n = 1 << level_bits
    return np.round(np.linspace(lo, hi, n)).astype(np.uint8)


def bytes_to_symbols(b: np.ndarray, level_bits: int) -> np.ndarray:
    """Byte array -> array of symbol *levels* (0..2^lb-1), MSB first, Gray-mapped."""
    bits = np.unpackbits(b)
    if level_bits == 1:
        return bits
    if level_bits == 2:
        vals = bits[0::2] * 2 + bits[1::2]
        return GRAY_INV[2][vals]  # value -> level index s.t. GRAY[level]==value
    raise ValueError("level_bits must be 1 or 2")


def render_header(img: np.ndarray, layout: P.Layout, header: P.FrameHeader) -> None:
    hb = np.frombuffer(header.pack(), dtype=np.uint8)
    cw = rs.encode(hb[None, :], P.HEADER_NSYM)[0] ^ P.HEADER_WHITEN
    bits = np.unpackbits(cw)
    for bit, (x0, y0, x1, y1) in zip(bits, layout.header_cell_rects()):
        img[y0:y1, x0:x1] = 255 if bit else 0


def render_frame(layout: P.Layout, header: P.FrameHeader, symbols: np.ndarray, shape: int = 0) -> np.ndarray:
    """Draw one complete frame: quiet zone, border ring, header band and data grid."""
    h, w = layout.height, layout.width
    img = np.zeros((h, w), dtype=np.uint8)
    m = layout.margin
    img[m:h - m, m:w - m] = 255
    img[m + layout.bt_y:h - m - layout.bt_y, m + layout.bt_x:w - m - layout.bt_x] = 0
    render_header(img, layout, header)
    lv = level_values(layout.level_bits)
    grid = lv[symbols.reshape(layout.rows, layout.cols)]
    c = layout.cell
    block = np.repeat(np.repeat(grid, c, axis=0), c, axis=1)
    if shape and shape > 1:
        # plateau + linear ramp of width `shape` px between neighbouring cells:
        # removes high-frequency energy the codec would otherwise spend bits on
        import cv2
        block = cv2.blur(block, (shape, shape), borderType=cv2.BORDER_REFLECT)
    img[layout.gy0:layout.gy0 + layout.rows * c, layout.gx0:layout.gx0 + layout.cols * c] = block
    return img


class FrameBuilder:
    """Turns frame payloads into symbol grids (inner RS + interleave + whitening)."""

    def __init__(self, params: P.Params, stream_id: int):
        self.params = params
        self.stream_id = stream_id
        self.layout = P.compute_layout(params.width, params.height, params.cell, params.level_bits)
        self.n = P.resolve_inner_n(self.layout, params.inner_n)
        self.nsym = params.inner_nsym
        self.k = self.n - self.nsym
        self.n_cw, self.payload_size = P.frame_payload_layout(self.layout, self.n, self.nsym)
        if self.n_cw < 1:
            raise ValueError("frame too small for one inner codeword; lower the cell size")
        self.raw = self.layout.raw_bytes
        self.perm = interleaver(self.layout, self.n, self.n_cw)

    def frame_bytes(self, seq: int, payload: np.ndarray) -> np.ndarray:
        """Payload -> inner codewords -> interleaved, whitened frame bytes."""
        assert payload.size == self.payload_size
        cw = rs.encode(payload.reshape(self.n_cw, self.k), self.nsym).ravel()
        frame = np.zeros(self.raw, dtype=np.uint8)
        frame[self.perm] = cw
        frame ^= P.frame_whitening(self.stream_id, seq, self.raw)
        return frame

    def symbols(self, seq: int, payload: np.ndarray) -> np.ndarray:
        sym = bytes_to_symbols(self.frame_bytes(seq, payload), self.layout.level_bits)
        n_cells = self.layout.n_cells
        if sym.size < n_cells:  # pad unused trailing cells with pseudo-random levels
            pad = P.keystream(b"pad", n_cells - sym.size) % (1 << self.layout.level_bits)
            sym = np.concatenate([sym, pad])
        return sym

    def filler_symbols(self, seq: int) -> np.ndarray:
        r = P.frame_whitening(self.stream_id ^ 0x5A5A5A5A, seq, self.layout.n_cells)
        return r % (1 << self.layout.level_bits)


def interleaver(layout: P.Layout, n: int, n_cw: int) -> np.ndarray:
    """Slot index (frame byte position) for codeword byte t = cw*n + i.

    A keyed pseudo-random permutation of all frame byte slots: a localised
    blotch of corrupted cells hits many different codewords once each.
    """
    label = b"videoarchive/v1/interleave/%d/%d/%d/%d" % (layout.cols, layout.rows, layout.level_bits, n)
    return P.permutation(label, layout.raw_bytes)[: n * n_cw]
