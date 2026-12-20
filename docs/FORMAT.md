# VideoArchive on-video format — protocol version 1

This document is normative: a decoder written from it alone must be able to
recover files written by `videoarchive`.  All multi-byte integers are
big-endian.  "SHAKE(label, n)" means the first `n` bytes of SHAKE‑256 of the
ASCII `label`.

```
file ─► payload stream ─► data frames ─► + parity frames (outer code)
     ─► per frame: inner RS codewords ─► interleave ─► whiten ─► cells ─► picture ─► video
```

## 1. Video

* Any container/codec FFmpeg can read.  Only the luma plane is used; chroma is
  neutral (grey) and ignored.
* The writer produces `W×H` (default 1920×1080), constant frame rate (default
  30 fps), yuv420p.  Nothing in the format depends on the frame rate, frame
  numbers or timestamps.

## 2. Picture geometry

Values are computed from the canvas size `W×H` (the size the *encoder* used,
which is stored in every frame header; the received video may be scaled).

| symbol | definition |
|---|---|
| margin `m` | `round(0.020·H)` — black quiet zone |
| border outer rect | `[m, W−m) × [m, H−m)`, size `bw = W−2m`, `bh = H−2m` |
| border thickness | `btx = round(0.008·bw)`, `bty = round(0.014·bh)` — solid white |
| unit coordinates | `u = (x−m)/bw`, `v = (y−m)/bh` (continuous pixel coordinates, pixel *i* spans `[i, i+1)`) |
| header band | `u ∈ [U0, 1−U0]`, `v ∈ [V0, V0+0.08]`, `U0 = 0.013`, `V0 = 0.024` |
| data area | `u ∈ [U0, 1−U0]`, `v ∈ [0.114, 0.976]` |

Everything outside the border, between border and content, and unused space
inside is black (0).  The decoder locates the **outer edge of the white
border** (four straight lines → homography), so the header can be read in
unit coordinates before the canvas size is known.

### 2.1 Header band

4 rows × 96 columns of binary cells: cell (r, c) covers
`u ∈ [U0 + (1−2U0)·c/96, U0 + (1−2U0)·(c+1)/96)`,
`v ∈ [V0 + 0.08·r/4, V0 + 0.08·(r+1)/4)`, filled with 255 for bit 1 and 0 for
bit 0.  Bits are read row-major, MSB first, giving 48 bytes.

### 2.2 Data grid

```
xs = ceil(m + U0·bw)       xe = floor(m + (1−U0)·bw)
ys = ceil(m + 0.114·bh)    ye = floor(m + 0.976·bh)
al = 48·H/1080 if 48·H divisible by 1080 else 16
gx0 = ceil(xs/al)·al       gy0 = ceil(ys/al)·al
cols = (xe − gx0) // cell  rows = (ye − gy0) // cell
```

Cell (r, c) is the square `[gx0 + c·cell, +cell) × [gy0 + r·cell, +cell)`.  The
48‑px lattice keeps cells aligned to codec macroblocks at 1080p and, after a
2/3 downscale, at 720p.

Each cell carries `level_bits` (1 or 2) bits as one of `L = 2^level_bits`
intensities `round(i·255/(L−1))`, i = 0..L−1.  Level index → bits uses Gray
code: L=2: `0→0, 1→1`; L=4: `0→00, 1→01, 2→11, 3→10`.  Cells are filled
row-major; bits are taken MSB-first from the frame byte string; cells left
over after the last whole byte hold `SHAKE("pad", n) mod L`.

`raw = floor(rows·cols·level_bits / 8)` bytes per frame.

## 3. Frame header (34 bytes → RS(48,34))

| off | size | field |
|---|---|---|
| 0 | 2 | magic `"VA"` |
| 2 | 1 | protocol version = 1 |
| 3 | 1 | frame type: 0 data, 1 parity, 2 filler, 3 rolling tail |
| 4 | 4 | stream id (random per archive) |
| 8 | 4 | seq — payload frame number (§5) |
| 12 | 4 | D — number of data frames |
| 16 | 2 | NG — number of outer groups |
| 18 | 1 | NP — parity frames per group |
| 19 | 2 | canvas width W |
| 21 | 2 | canvas height H |
| 23 | 1 | cell size (px) |
| 24 | 1 | level_bits |
| 25 | 1 | inner RS parity bytes `nsym` |
| 26 | 1 | inner RS codeword length `n` (255) |
| 27 | 1 | modulation flags (pulse-shaping width, informative only) |
| 28 | 1 | bands (rolling update; 1 = off) |
| 29 | 1 | phase (rolling update) |
| 30 | 4 | CRC‑32 (zlib) of bytes 0..29 |

The 34 bytes are RS-encoded with 14 parity bytes (same RS code as §4.1) and the
48-byte codeword is XORed with `SHAKE("videoarchive/v1/header-whitening", 48)`
before being drawn.

## 4. Frame payload

### 4.1 Inner code

Reed–Solomon over GF(2^8), primitive polynomial 0x11D, generator α = 2,
first consecutive root α^0, systematic, message first (compatible with the
`reedsolo` Python package).  `n_cw = raw // n` codewords per frame, each
carrying `k = n − nsym` payload bytes: `payload_size = n_cw · k`.  Payload byte
`p` belongs to codeword `p // k`, position `p % k`.

### 4.2 Interleaving

`perm = argsort_stable(SHAKE("videoarchive/v1/interleave/{cols}/{rows}/{level_bits}/{n}", 4·raw)`
read as big-endian uint32)`.  Codeword byte `t = cw·n + i` is stored at frame
byte `perm[t]`; frame bytes not covered stay 0.

### 4.3 Whitening

The frame byte string is XORed with
`SHAKE("videoarchive/v1/frame/" ‖ stream_id(4 B) ‖ seq(4 B), raw)`.  This
balances symbol statistics whatever the file content (needed for adaptive
thresholds and codec-friendly pictures).

## 5. Outer code and frame order

The payload stream (§6) is zero-padded to `D·payload_size` and cut into data
frames `d = 0..D−1`.  Data frames are distributed over `NG` groups
*interleaved in time*: frame `d` belongs to group `g = d mod NG` with index
`i = d div NG`; every group has `G = ceil(D/NG)` rows (missing rows are
virtual all-zero frames, never transmitted).  Each group gets `NP` parity
frames (Cauchy MDS code over GF(2^8)):

```
parity_j = XOR_i C[j,i] · data_i,   C[j,i] = 1 / (x_j ⊕ y_i),  x_j = j,  y_i = NP + i
```

Any `G` of the `G+NP` rows of a group rebuild it.  The decoder applies the
outer code per inner-codeword *segment* (k-byte slice), so a frame that lost
only some codewords still contributes its good segments.

`seq` numbering: `0..D−1` data frames, then parity: `seq = D + j·NG + g`.
Frames are written in `seq` order, each repeated `hold` times (or, in rolling
mode, band by band: video frame `(k, phase b)` shows band `j` of data frame `k`
if `j ≤ b` else of `k−1`; bands split the rows at `round(j·rows/bands)`).
Filler frames (type 2, `seq = 0xFFFFFFFF`, random cells) may precede and follow
the payload frames.

## 6. Payload stream (container)

```
"VARCHIVE" | total_len u32 | version u16 (=1) | file_size u64 | sha256[32] |
created u64 (unix s) | name_len u16 | name (UTF-8) | mime_len u8 | mime |
params_len u32 | params (JSON, informative) | crc32 u32 (of everything before)
```

followed immediately by the `file_size` bytes of the file.  The decoder
verifies the CRC, then the SHA‑256 of the reconstructed file; a mismatch is a
decoding failure (no partial output).

## 7. Decoding procedure (reference)

1. For every video frame: binarise, find the largest external contour, fit a
   line to the dark→bright transition on each side of the border (sub-pixel),
   intersect → homography unit square → picture.
2. Sample the 384 header cells (3×3 points in the central 50 %), threshold at
   the midpoint of the 5th/95th percentiles, unwhiten, RS-decode, check CRC,
   magic and version.  Frames without a valid header are skipped.
3. Map the canvas to the picture (`H_unit · N`), sample the central 50 % of every
   data cell, normalise each copy to level centres (k-means) and accumulate
   copies of the same `seq` with weight `1/σ²` (maximal-ratio combining).
4. Demodulate with locally estimated level centres (6×6 tiles, bilinear),
   produce per-byte reliabilities, unwhiten, de-interleave.
5. RS-decode; codewords that fail are retried with the 25/50/75 % least
   reliable bytes marked as erasures (accepted only if `2e + f + 6 ≤ nsym`).
6. Outer-decode each segment, parse the container, verify SHA‑256.

## 8. Versioning

* Frame protocol version (header byte 2) changes whenever any rule in §2–§5
  changes; decoders reject unknown versions.
* Container version (§6) changes independently; it describes only the
  payload stream.
* Fields marked *informative* may be ignored by decoders.
