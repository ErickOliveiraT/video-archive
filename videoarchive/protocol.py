"""VideoArchive on-video format definition (protocol version 1).

See docs/FORMAT.md for the normative description.  Everything that both the
encoder and the decoder must agree on lives here: header structures, frame
geometry and deterministic pseudo-random sequences.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from dataclasses import dataclass, field, asdict

import numpy as np

PROTOCOL_VERSION = 1
FRAME_MAGIC = b"VA"
CONTAINER_MAGIC = b"VARCHIVE"
CONTAINER_VERSION = 1

FRAME_DATA = 0
FRAME_PARITY = 1
FRAME_FILLER = 2  # lead-in / lead-out frames, carry no payload
FRAME_TAIL = 3    # rolling update tail: seq == n_frames, only not-yet-refreshed bands carry data

# ---------------------------------------------------------------------------
# Frame geometry.  Positions are expressed relative to the *outer edge of the
# white border ring* (unit square: u horizontal, v vertical) so the decoder can
# read the frame header before it knows the canvas resolution.
# ---------------------------------------------------------------------------
MARGIN_FRAC = 0.020   # black quiet zone around the border, fraction of canvas height
BORDER_U = 0.008      # border thickness, fraction of border width
BORDER_V = 0.014      # border thickness, fraction of border height
GAP_U = 0.005         # black gap between border and content
GAP_V = 0.010
HEADER_U0 = BORDER_U + GAP_U
HEADER_V0 = BORDER_V + GAP_V
HEADER_V_SIZE = 0.080
HEADER_COLS = 96
HEADER_ROWS = 4
HEADER_BYTES = HEADER_COLS * HEADER_ROWS // 8   # 48 bytes on screen
HEADER_NSYM = 14                                 # RS parity bytes inside those 48 (34 data)
DATA_V0 = HEADER_V0 + HEADER_V_SIZE + GAP_V
DATA_V1 = 1.0 - HEADER_V0
DATA_U0 = HEADER_U0
DATA_U1 = 1.0 - HEADER_U0
GRID_ALIGN_1080 = 48


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    cell: int
    level_bits: int
    margin: int
    bw: int            # border outer width  (px)
    bh: int            # border outer height (px)
    bt_x: int
    bt_y: int
    gx0: int           # data grid origin (px, canvas)
    gy0: int
    cols: int
    rows: int

    @property
    def n_cells(self) -> int:
        return self.cols * self.rows

    @property
    def raw_bytes(self) -> int:
        return self.n_cells * self.level_bits // 8

    def header_cell_rects(self):
        """Pixel rectangles (x0, y0, x1, y1) of the header cells, row-major."""
        rects = []
        for r in range(HEADER_ROWS):
            v0 = HEADER_V0 + HEADER_V_SIZE * r / HEADER_ROWS
            v1 = HEADER_V0 + HEADER_V_SIZE * (r + 1) / HEADER_ROWS
            for c in range(HEADER_COLS):
                u0 = HEADER_U0 + (1 - 2 * HEADER_U0) * c / HEADER_COLS
                u1 = HEADER_U0 + (1 - 2 * HEADER_U0) * (c + 1) / HEADER_COLS
                rects.append((round(self.margin + u0 * self.bw), round(self.margin + v0 * self.bh),
                              round(self.margin + u1 * self.bw), round(self.margin + v1 * self.bh)))
        return rects


def compute_layout(width: int, height: int, cell: int, level_bits: int) -> Layout:
    margin = round(MARGIN_FRAC * height)
    bw = width - 2 * margin
    bh = height - 2 * margin
    bt_x = round(BORDER_U * bw)
    bt_y = round(BORDER_V * bh)
    xs = math.ceil(margin + DATA_U0 * bw)
    xe = math.floor(margin + DATA_U1 * bw)
    ys = math.ceil(margin + DATA_V0 * bh)
    ye = math.floor(margin + DATA_V1 * bh)
    # Align the grid origin to a lattice that is macroblock-aligned both at the
    # native resolution and after YouTube's 2/3 downscale (1080p -> 720p):
    # 48 px at 1080p = 3 macroblocks at 1080p and 2 at 720p.
    al = GRID_ALIGN_1080 * height // 1080 if (GRID_ALIGN_1080 * height) % 1080 == 0 else 16
    gx0 = -(-xs // al) * al
    gy0 = -(-ys // al) * al
    cols = (xe - gx0) // cell
    rows = (ye - gy0) // cell
    return Layout(width, height, cell, level_bits, margin, bw, bh, bt_x, bt_y, gx0, gy0, cols, rows)


def header_cell_centers_unit() -> np.ndarray:
    """(HEADER_ROWS*HEADER_COLS, 2) array of header cell centres in unit coords."""
    r, c = np.meshgrid(np.arange(HEADER_ROWS), np.arange(HEADER_COLS), indexing="ij")
    u = HEADER_U0 + (1 - 2 * HEADER_U0) * (c + 0.5) / HEADER_COLS
    v = HEADER_V0 + HEADER_V_SIZE * (r + 0.5) / HEADER_ROWS
    return np.stack([u.ravel(), v.ravel()], axis=1)


HEADER_CELL_SIZE_UNIT = ((1 - 2 * HEADER_U0) / HEADER_COLS, HEADER_V_SIZE / HEADER_ROWS)


# ---------------------------------------------------------------------------
# Deterministic pseudo-random sequences (SHAKE-256: stable across platforms
# and library versions, unlike numpy's generators).
# ---------------------------------------------------------------------------
def keystream(label: bytes, n: int) -> np.ndarray:
    return np.frombuffer(hashlib.shake_256(label).digest(n), dtype=np.uint8)


def permutation(label: bytes, n: int) -> np.ndarray:
    keys = np.frombuffer(hashlib.shake_256(label).digest(4 * n), dtype=">u4")
    return np.argsort(keys, kind="stable")


HEADER_WHITEN = keystream(b"videoarchive/v1/header-whitening", HEADER_BYTES)


def frame_whitening(stream_id: int, seq: int, n: int) -> np.ndarray:
    return keystream(b"videoarchive/v1/frame/" + struct.pack(">II", stream_id, seq & 0xFFFFFFFF), n)


# ---------------------------------------------------------------------------
# Frame header (32 bytes, RS-protected to 48 bytes, drawn as 4x96 large cells)
# ---------------------------------------------------------------------------
_FH = struct.Struct(">2sBBIIIHBHHBBBBBBB")  # 30 bytes + CRC32 = 34
FRAME_HEADER_SIZE = _FH.size + 4


@dataclass
class FrameHeader:
    frame_type: int
    stream_id: int
    seq: int
    n_data: int
    n_groups: int
    n_parity: int
    width: int
    height: int
    cell: int
    level_bits: int
    inner_nsym: int
    inner_n: int
    modulation: int = 0
    bands: int = 1      # rolling update: number of bands (1 = whole frame changes at once)
    phase: int = 0      # rolling update: index of the band refreshed in this video frame
    version: int = PROTOCOL_VERSION

    def pack(self) -> bytes:
        body = _FH.pack(FRAME_MAGIC, self.version, self.frame_type, self.stream_id, self.seq,
                        self.n_data, self.n_groups, self.n_parity, self.width, self.height,
                        self.cell, self.level_bits, self.inner_nsym, self.inner_n, self.modulation,
                        self.bands, self.phase)
        return body + struct.pack(">I", zlib.crc32(body))

    @classmethod
    def unpack(cls, b: bytes) -> "FrameHeader | None":
        if len(b) != FRAME_HEADER_SIZE:
            return None
        body, crc = b[:-4], struct.unpack(">I", b[-4:])[0]
        if zlib.crc32(body) != crc:
            return None
        (magic, ver, ftype, sid, seq, nd, ng, npar, w, h, cell, lb, nsym, n, mod, bands, phase) = _FH.unpack(body)
        if magic != FRAME_MAGIC or ver != PROTOCOL_VERSION or bands < 1:
            return None
        return cls(ftype, sid, seq, nd, ng, npar, w, h, cell, lb, nsym, n, mod, bands, phase, ver)

    @property
    def group_size(self) -> int:
        return math.ceil(self.n_data / self.n_groups) if self.n_data else 0

    @property
    def n_frames(self) -> int:
        return self.n_data + self.n_groups * self.n_parity


# ---------------------------------------------------------------------------
# Container header: first bytes of the payload stream (protected like data)
# ---------------------------------------------------------------------------
@dataclass
class ContainerHeader:
    file_size: int
    sha256: bytes
    filename: str
    mime: str = ""
    created: int = 0
    params: dict = field(default_factory=dict)

    def pack(self) -> bytes:
        name = self.filename.encode("utf-8")[:1024]
        mime = self.mime.encode("utf-8")[:255]
        params = json.dumps(self.params, sort_keys=True, separators=(",", ":")).encode()
        body = (struct.pack(">HQ32sQ", CONTAINER_VERSION, self.file_size, self.sha256, self.created)
                + struct.pack(">H", len(name)) + name
                + struct.pack(">B", len(mime)) + mime
                + struct.pack(">I", len(params)) + params)
        total = len(CONTAINER_MAGIC) + 4 + len(body) + 4
        out = CONTAINER_MAGIC + struct.pack(">I", total) + body
        return out + struct.pack(">I", zlib.crc32(out))

    @classmethod
    def unpack(cls, stream: bytes) -> tuple["ContainerHeader", int]:
        if stream[:8] != CONTAINER_MAGIC:
            raise ValueError("container magic not found")
        total = struct.unpack(">I", stream[8:12])[0]
        blob = stream[:total]
        if len(blob) < total or zlib.crc32(blob[:-4]) != struct.unpack(">I", blob[-4:])[0]:
            raise ValueError("container header CRC mismatch")
        p = 12
        ver, size, sha, created = struct.unpack(">HQ32sQ", blob[p:p + 50]); p += 50
        if ver != CONTAINER_VERSION:
            raise ValueError(f"unsupported container version {ver}")
        (ln,) = struct.unpack(">H", blob[p:p + 2]); p += 2
        name = blob[p:p + ln].decode("utf-8", "replace"); p += ln
        (lm,) = struct.unpack(">B", blob[p:p + 1]); p += 1
        mime = blob[p:p + lm].decode("utf-8", "replace"); p += lm
        (lp,) = struct.unpack(">I", blob[p:p + 4]); p += 4
        params = json.loads(blob[p:p + lp].decode()); p += lp
        return cls(size, sha, name, mime, created, params), total


# ---------------------------------------------------------------------------
# Encoding parameters / profiles
# ---------------------------------------------------------------------------
@dataclass
class Params:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    cell: int = 6
    level_bits: int = 1
    hold: int = 3              # video frames per data frame
    inner_nsym: int = 32       # RS parity bytes per 255-byte codeword
    inner_n: int = 0           # RS codeword length; 0 = auto (equal shortened codewords filling the frame)
    outer_ratio: float = 0.10  # parity frames per data frame
    group_max: int = 100       # max data frames per outer group
    lead_seconds: float = 1.0  # filler frames at start and end
    shape: int = 0             # pulse shaping: box-blur width (px) applied to cell edges, 0 = hard cells
    rolling: bool = False      # rolling update: refresh 1/hold of the frame per video frame
    codec: str = "libx264"
    crf: int = 16
    preset: str = "medium"

    def to_dict(self) -> dict:
        return asdict(self)


def band_rows(rows: int, bands: int) -> np.ndarray:
    """Row boundaries of the rolling-update bands (len bands+1)."""
    return np.round(np.linspace(0, rows, bands + 1)).astype(int)


def resolve_inner_n(layout: Layout, inner_n: int) -> int:
    """inner_n == 0: split the frame into ceil(raw/255) equal shortened codewords."""
    if inner_n:
        return inner_n
    n_cw = max(1, math.ceil(layout.raw_bytes / 255))
    return min(255, layout.raw_bytes // n_cw)


def frame_payload_layout(layout: Layout, inner_n: int, inner_nsym: int):
    """Return (n_codewords, payload_bytes_per_frame)."""
    n_cw = layout.raw_bytes // inner_n
    return n_cw, n_cw * (inner_n - inner_nsym)
