# VideoArchive — Technical Report

*Binary storage in video that survives YouTube-style lossy transcoding.*

## 1. Problem statement and channel model

A video uploaded to YouTube is decoded and re-encoded into a ladder of
renditions (H.264/AVC, VP9 and, for some videos, AV1; 1080p, 720p and lower),
with 4:2:0 chroma subsampling, lossy quantisation, rate control under a
bitrate cap and resampling.  We treat this as a **noisy, bandwidth-limited
communication channel** whose input is a sequence of pictures and whose output
is a degraded version of them, and design a modem + error-correcting code for it.

Because uploading to a real third-party service is an outward-facing action,
all experiments in this report use **FFmpeg simulations** of the delivery
ladder (`videoarchive/benchmark/channels.py`).  The YouTube-like models use
bitrates typical of complex 30 fps content — 1080p: H.264 3 Mbps, VP9 1.8 Mbps,
AV1 1.5 Mbps; 720p: H.264 1.8 Mbps, VP9 1.0 Mbps, AV1 0.8 Mbps — with VBV
constraints, both one-pass and two-pass rate control, and additional "harsh"
models at half those bitrates, 480p, chained transcodes, colour/brightness
changes, rotation + crop, padding and frame-rate conversion.  A procedure for
validating against real YouTube downloads is given in §9.

Main technical risks identified up front:

| risk | mitigation |
|---|---|
| quantisation destroys fine detail / exact pixel values | large binary cells, central-area sampling, adaptive thresholds |
| bitrate cap: the codec cannot carry high-entropy pictures | *measured* the channel capacity, chose symbol rate below it, temporal hold |
| chroma subsampling | luma only |
| rescaling (1080p → 720p) | resolution-independent sync; cells aligned to codec blocks at both scales |
| brightness / contrast / gamma shifts | per-copy normalisation, locally estimated level centres |
| geometric shifts, crop, small rotation | border detection + sub-pixel line fit + homography |
| frame drops / duplicates / reordering / cuts | self-identifying frames, hold ≥ 2, cross-frame erasure code |
| bursts of errors (codec blocks) | interleaving across the whole frame, RS over bytes |
| silent corruption | CRC on headers, RS with detection margin, SHA-256 of the file |

## 2. Architecture

```
encode: file ─► container (name, size, SHA-256, params) ─► data frames
        ─► outer MDS code across frames (parity frames, time-interleaved groups)
        ─► per frame: inner RS(n,k) codewords ─► pseudo-random byte interleaver
        ─► whitening ─► 1 or 2 bits/cell ─► picture (border + header + grid)
        ─► each picture shown `hold` times ─► FFmpeg (x264 CRF 16, yuv420p)

decode: FFmpeg ─► per frame: find border, fit edges, homography ─► read header
        ─► sample cells ─► normalise + maximal-ratio-combine copies of a frame
        ─► local k-means demodulation with reliabilities ─► de-interleave
        ─► RS errors-only, then errors+erasures (least reliable bytes)
        ─► outer erasure decoding per segment ─► container ─► SHA-256
```

Modules: `binary`, `protocol`, `fec/{gf256,rs,outer}`, `encoder`, `decoder`,
`sync`, `video`, `pipeline`, `profiles`, `cli`, `benchmark/{channels,runner,report}`.
Encoding logic (`EncodePlan`, `FrameBuilder`) never touches FFmpeg; the video
layer only moves raw luma frames.

### 2.1 Picture layout

```
┌──────────────────────────────────────────────── black quiet zone (2 % of H)
│ ┌────────────────────────────────────────────── white border ring
│ │  ███ ░░ ███ ███ ░░ ...  header: 4×96 big binary cells (RS(48,34) + CRC)
│ │  ▪▫▪▪▫▫▪▫▪▪▫▪▫▫▪▪▫▪▫▪▫▫▪▪▫▪▫▪▫▫▪▪▫▪▫▪▪▫▫▪▫▪▪▫▪▫ data grid (cell px),
│ │  ▫▪▫▫▪▪▫▪▫▫▪▫▪▪▫▫▪▫▪▫▪▪▫▫▪▫▪▫▪▪▫▫▪▫▪▫▫▪▪▫▪▫▫▪▫▪ origin on a 48-px lattice
```

* The **outer edge of the white border** is the only geometric reference.  It
  is found by Otsu thresholding + largest external contour, then each side is
  refined by sampling 48 perpendicular intensity profiles, locating the
  dark→bright midpoint crossing with sub-pixel interpolation and fitting a
  robust line (Huber).  The four line intersections define a homography, so
  translation, scaling (any output resolution), crop of the quiet zone and
  small rotations/perspective are handled; no absolute pixel coordinate is
  assumed.
* The **header** lives in unit coordinates of the border rectangle, so it can be
  read before the canvas size is known.  It states protocol version, stream id,
  frame sequence number, totals, canvas size, cell size, levels and FEC
  parameters (34 bytes, CRC‑32, RS(48,34), whitened).  The decoder needs no
  external metadata.
* Orientation: the header is asymmetric and CRC-protected; a mirrored or
  rotated picture fails the CRC and is rejected.  (YouTube never rotates, so
  no rotation search is attempted.)

### 2.2 Error correction

* **Inner code** – RS over GF(256) (0x11D, fcr 0) per frame.  Codewords are
  shortened to fill the frame exactly (`ceil(raw/255)` equal codewords) and
  every codeword byte is scattered by a keyed pseudo-random permutation of all
  frame byte positions: a blotch of damaged cells becomes isolated byte errors
  in many codewords.  Each byte keeps its 8 (or 4) cells adjacent so a cell
  error costs one byte, not eight.
* **Soft decisions** – each cell value yields a reliability (distance to the
  decision threshold over half the level spacing); a byte's reliability is the
  minimum over its cells.  Codewords that fail errors-only decoding are retried
  with the 25 %, 50 %, 75 % least reliable bytes marked as erasures.  A
  **detection margin** (`2e + f + 6 ≤ nsym`) is enforced: without it, erasure
  decoding near capacity happily "corrects" to a wrong codeword (found by the
  test-suite; see §6.1).
* **Outer code** – a systematic Cauchy-matrix MDS code over GF(256): each group
  of G data frames gets P parity frames, any G of G+P rebuild the group.
  Groups are interleaved in time (`group = d mod NG`) so a burst of lost
  frames is spread over groups.  Recovery runs per inner-codeword *segment*: a
  frame that lost one codeword still contributes all its other segments.
* **Integrity** – CRC‑32 on headers and container, SHA‑256 on the file; a
  failure never produces output.

### 2.3 Implementation notes

* The Reed–Solomon codec is written from scratch in **vectorised numpy**
  (batched LFSR encoding, Horner syndromes, Berlekamp–Massey with erasure
  initialisation, Chien search and Forney over thousands of codewords at once):
  ≈ 7 500 codewords/s decoding, bit-compatible with `reedsolo`, no compiled
  extension needed.
* All pseudo-random sequences (whitening, interleaver) are SHAKE‑256 streams —
  stable across platforms and library versions, unlike numpy generators.
* Decoding is parallel: the video is cut into time segments decoded by
  independent processes; partial accumulators of frames cut at the boundary
  are merged before final RS decoding.

## 3. Experimental method

`videoarchive/benchmark/runner.py` encodes a deterministic random file,
transcodes the video through a channel and decodes it while regenerating the
transmitted frame bytes as **ground truth**, so the raw (pre-FEC) byte and bit
error rates are measured exactly, even for frames that fail to decode.
Experiments run in parallel (10 processes).  Every run is appended to a JSONL
file in `experiments/results/`; `experiments/analyze.py` converts a measured
raw error rate into the RS parity needed for a codeword failure probability
< 1e‑7 and the resulting net throughput.

## 4. Results of the experiment series

The complete log with all tables is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
Summary:

| exp | question | result |
|---|---|---|
| E0 | does the pipeline work? | 0 raw errors on the untranscoded master |
| E1 | binary vs 4-level, cell 3–8 px, hold 1–4 | **H.264 at YouTube bitrates is the bottleneck**; data frames alternate between ~15 % and ~99 % byte errors (rate-control starvation at each scene cut); binary beats 4-level; only c6/hold 4 clean everywhere |
| E2 | pulse shaping, block alignment | shaping **rejected** (worse in 21/27 cases); 16-px alignment alone insufficient |
| E3 | rolling band update, 2-pass encoders | rolling update **rejected** (worse in 16/18); 2-pass x264 is *harsher* than 1-pass for this content |
| E4 | cells aligned at 1080p **and** 720p | **breakthrough**: c12 binary hold 1, c12 4-level hold 2 and c6 binary hold 4 all have **zero raw errors on all six rungs**, all at 337 kbit/s raw; the channel behaves like a ~350 kbit/s symbol pipe |
| E5 | margin on harsh/distorted channels | **c12 binary hold 2** survives everything except 480p, incl. H.264 at half bitrate; hold 1 dies on fps conversion |
| E6 | extreme profiles | max-density: c2 binary hold 1 (44 kB/frame); max-reliability: c18 hold 2 survives 480p H.264 at 0.7 Mbps |
| E7 | final validation of the 4 profiles × 29 channels | see §5 |

### 4.1 Why these choices

* **Binary luma cells.** At a fixed codec bit budget, 4 grey levels need finer
  quantisation steps than the codec grants high-entropy content; whenever the
  channel was bandwidth-limited, binary cells carried more net data.  Chroma is
  subsampled and quantised harder, so it is not used.
* **Cells aligned to transform blocks.** A flat cell that coincides with an 8×8
  (or 4×4) transform block is a single DC coefficient — the cheapest structure
  a block codec can represent.  With a 48-px lattice, 12-px cells are 8-px
  aligned blocks at 720p and 12 = 8+4 px at 1080p; misaligned 8- and 9-px cells
  at 720p failed at the same symbol rates.
* **Large cells beat small cells with temporal redundancy** at equal symbol
  rate (E5): c12 h1 vs c6 h4, and c12 4‑level h2 vs c6 h4 — large cells give the
  codec a coarser, cheaper picture *and* larger sampling areas.
* **Hold 2** costs half the rate but makes the system immune to frame-rate
  conversion (dropped video frames only remove copies) and lets the decoder
  combine two observations (maximal-ratio combining, weights 1/σ² estimated
  per copy).
* **Central sampling** of 50 % of each cell avoids edge ringing/blur — the
  "separation border" requested in the brief, without wasting pixels on gaps.

## 5. Final validation (E7/E8)

Each profile encoded a 300 kB random file, which was transcoded through 28
simulated channels and decoded with the CLI's own benchmark
(`videoarchive benchmark --profile full`; reports in
`experiments/results/final/`).  ✅ = byte-exact with SHA‑256 verified;
the number is the raw (pre-FEC) byte error rate.

| channel | youtube-safe | balanced | max-reliability | max-density |
|---|---|---|---|---|
| YT H.264 1080p 3 Mbps | ✅ 0 | ✅ 1.0e‑3 | ✅ 0 | ❌ |
| YT VP9 1080p 1.8 Mbps | ✅ 0 | ✅ 2.3e‑6 | ✅ 0 | ❌ 3.4e‑2 |
| YT AV1 1080p 1.5 Mbps | ✅ 0 | ✅ 0 | ✅ 0 | ✅ 1.8e‑2 |
| YT H.264 720p 1.8 Mbps | ✅ 0 | ✅ 0 | ✅ 0 | ❌ |
| YT VP9 720p 1 Mbps | ✅ 0 | ✅ 0 | ✅ 0 | ❌ |
| YT AV1 720p 0.8 Mbps | ✅ 0 | ✅ 1.2e‑3 | ✅ 0 | ❌ |
| 2-pass H.264 1080p / 720p | ✅ 0 / ✅ 0 | ✅ 1.3e‑2 / ✅ 0 | ✅ / ✅ | ❌ / ❌ |
| 2-pass VP9 720p | ✅ 0 | ✅ 4.5e‑4 | ✅ | ❌ |
| H.264 CRF 23 / 28 / 33 / 38 (1080p) | ✅ all 0 | ✅ all ≤4e‑5 | ✅ all 0 | ✅✅✅❌ |
| VP9 4 / 2 / 1 Mbps (1080p) | ✅ all 0 | ✅ all ≤3e‑6 | ✅ all 0 | ❌❌✅ |
| H.264 → VP9 720p (double) | ✅ 0 | ✅ 6.2e‑3 | ✅ 0 | ❌ |
| 3× H.264 CRF 28 incl. 720p round trip | ✅ 0 | ✅ 0 | ✅ 0 | ✅ 2.2e‑2 |
| brightness/contrast/gamma/saturation + VP9 | ✅ 0 | ✅ 5.4e‑5 | ✅ 0 | ❌ |
| rotation 0.4° + 1 % crop + H.264 | ✅ 0 | ✅ 2.3e‑2 | ✅ 0 | ❌ |
| 4 % shrink + padding + VP9 720p | ✅ 0 | ✅ 8.3e‑3 | ✅ 0 | ❌ |
| 30 → 25 fps + H.264 | ✅ 0 | ✅ 2.9e‑4 | ✅ 0 | ❌ |
| 30 → 60 fps + VP9 | ✅ 0 | ✅ 0 | ✅ 0 | ❌ |
| harsh: H.264 1080p **1.5 Mbps** | ✅ 2.5e‑6 | ❌ 0.56 | ✅ 0 | ❌ |
| harsh: VP9 1080p 0.9 Mbps / 720p 0.5 Mbps | ✅ / ✅ | ✅ / ✅ | ✅ / ✅ | ❌ / ❌ |
| harsh: H.264 **480p** 0.7 Mbps | ❌ 0.41 | ❌ 0.81 | ✅ 0 | ❌ |
| identity (master only) | ✅ | ✅ | ✅ | ✅ |
| **total** | **27/28** | **26/28** | **28/28** | 8/28 |

Large-file reference test (E9): 5 MB → 319 s of video → YouTube-like 720p
H.264 → **0 raw errors in 28 566 codewords**, byte-exact.

Success criteria of the brief:

1. exact reconstruction without transcoding — all profiles, all 12 file types
   and sizes in the test-suite (SHA‑256);
2. recovery after realistic H.264 and VP9 (and AV1) transcoding at 1080p and
   720p — youtube-safe, balanced and maximum-reliability on every YouTube-like
   rung, one- and two-pass;
3. lost frames / blocks recovered — outer code (tests and E5/E7: 23-frame loss
   case analysed, segment-level recovery observed in E7/E8);
4. automatic synchronisation — border/homography/header, no frame numbers or
   timestamps used;
5. no external metadata — everything is in the frame headers and the
   container header inside the payload;
6. versioned, documented format — `docs/FORMAT.md`;
7. reproducible, automated tests — `pytest`, `videoarchive benchmark`,
   `experiments/*.py`.

## 6. Robustness features verified by the automated test-suite

`pytest` (tests/) — 34 tests, all passing:

* FEC: GF arithmetic, RS bit-compatibility with `reedsolo`, random
  errors+erasures up to capacity, **no miscorrection with the detection
  margin**, outer code recovers any P lost rows.
* Protocol: header/container round-trip and CRC rejection, layout fits the
  canvas at 720p/1080p/2160p, demodulation of noisy levels, sync on a
  1080p→720p downscaled frame.
* Robustness (end-to-end, real x264 video): clean decode; whole data frames
  lost → rebuilt by the outer code; random duplication + shuffled order + late
  duplicates; a noise blotch in every frame; start and end cut (including the
  frame carrying the container header); brightness/contrast change; uneven
  illumination gradient; **unrecoverable loss fails cleanly with no output**;
  rolling-update mode incl. dropping a third of the video frames.
* Integrity: empty file, 1 byte, TXT (UTF-8), JSON, ZIP, PNG, JPEG, PDF, ELF
  executable, random small/medium, all-zero file — SHA-256 identical.
* Parallel decoding gives the identical result as sequential decoding.

### 6.1 Failures found and fixed along the way

| failure | cause | fix |
|---|---|---|
| constant error floor in E1 (2.6e‑3 / 4.7e‑3) on every channel | benchmark rebuilt the ground truth with a different container timestamp | pin `created` in benchmarks |
| RS "succeeded" with wrong data in a stress test | erasure decoding with f ≈ nsym has no detection capability | accept only `2e + f + 6 ≤ nsym` |
| H.264 alternating garbage frames | rate-control starvation at every data-frame change | symbol rate below channel capacity, aligned large cells, hold |
| file lost after 30→25 fps with hold 1 | dropped video frames = lost data frames beyond outer parity | hold ≥ 2 in all YouTube profiles |
| alignment silently not applied | grid did not fit once shifted to the lattice | retuned margins so the data area starts exactly at (48, 144) |
| up to 9 % of each frame unused with large cells | fixed 255-byte codewords | shortened equal-length codewords |

## 7. Performance

Steady-state figures (1920×1080, 30 fps; lead-in/lead-out of 1 s each not counted):

| profile | payload / data frame | payload / s of video | useful bits / pixel / video frame | redundancy overhead¹ | master size / file size | max file in a 12 h YouTube video |
|---|---|---|---|---|---|---|
| youtube-safe | 1 212 B | 15.4 KiB/s | 0.0020 | 34 % | ≈ 12 × | ≈ 680 MB |
| balanced | 2 232 B | 28.4 KiB/s | 0.0037 | 47 % | ≈ 18 × | ≈ 1.25 GB |
| maximum-reliability | 474 B | 5.6 KiB/s | 0.0007 | 64 % | ≈ 36 × | ≈ 245 MB |
| maximum-density | 44 178 B | 1.20 MiB/s | 0.16 | 21 % | ≈ 10–60 ײ | – (not for YouTube) |

¹ (channel bytes − file bytes) / file bytes: inner RS + outer parity + container
header; the *hold* factor (2) is temporal redundancy on top.
² x264 CRF 10 master of 2‑px random cells is large; with `--codec ffv1` it is
lossless and larger still.

Speed (12-core desktop, idle): rendering 1.9 ms per frame; master encoding is
dominated by x264 `medium` at ≈ 117 fps (≈ 80 s for a 5 MB file with
youtube-safe; `--preset veryfast` ≈ 190 fps, 50 % larger master).  Decoding with
8 processes ≈ 190 fps (5 MB file in 50 s); the RS decoder handles ≈ 7 500
codewords/s per core, far from being the bottleneck.

### 7.1 Strategy comparison

| strategy | verdict | evidence |
|---|---|---|
| binary luma cells | **adopted** | best rate at every bandwidth-limited channel (E1, E4, E6) |
| 4-level luma cells | adopted only with 12 px aligned cells (`balanced`) | crushed by quantisation otherwise (E1, E2, E6) |
| geometric / shaped symbols (pulse shaping) | rejected | worse in 21/27 cases (E2) |
| cells aligned to transform blocks at two scales | **adopted** | turned 720p failures into zero-error channels (E4) |
| temporal hold + maximal-ratio combining | **adopted** (hold 2) | needed for frame-rate conversion (E5) and codec refinement (E1) |
| rolling (band-wise) refresh | rejected | worse in 16/18 cases (E3) |
| RS inner + soft erasures | **adopted** | vectorised, verified; erasure margin prevents miscorrection |
| Cauchy MDS outer code, time-interleaved groups, per-segment recovery | **adopted** | rebuilds lost frames (tests) and partially damaged frames (E7/E8) |
| LDPC / BCH | not implemented | RS+erasures already leaves the channel errors far below capacity at the chosen rates; would matter only when pushing density (see §9) |

## 8. Recommended YouTube configuration

* Profile **`youtube-safe`** (default): 1920×1080, 30 fps, 12 px binary cells,
  hold 2, RS parity 32 (shortened codewords), 15 % cross-frame parity, master
  x264 CRF 16.
* Use **`balanced`** to double the capacity when you will download the 1080p
  or 720p rendition and do not expect anything worse than YouTube's normal
  ladder.  Use **`maximum-reliability`** if only 480p may be available or the
  video may be re-uploaded/re-encoded several times.
* Upload the generated MP4 unchanged (no editing, no music, no 60 fps
  conversion, no Shorts — Shorts crop to vertical).  Wait for HD processing.
* Download any 1080p or 720p video stream (`yt-dlp -f bv`); VP9/AV1 streams
  have more margin than H.264.  The audio track is irrelevant.
* `videoarchive decode` prints the measured raw error rate; values above ~1e‑2
  mean you are close to the limit for that profile.
* `experiments/youtube_roundtrip.sh` automates a real-upload check over every
  available rendition.

## 9. Limitations and future work

* **No real YouTube upload was performed** (an outward-facing action left to
  the user).  The channel models use typical public bitrates; YouTube's
  encoders and bitrate ladder change over time.  The measured margin is large
  (zero raw errors on every YouTube-like rung, success at half the assumed
  H.264 bitrate for youtube-safe), but the real-world check in §8 should be run
  before relying on it.
* Capacity is low by design: ≈15 KiB per second of video for youtube-safe.
  The limiting factor is the H.264 rung's bit budget (≈ 350 kbit/s of raw
  symbols); VP9/AV1-only downloads would support ~2× more.
* 480p renditions need `maximum-reliability`; 360p and below are not supported.
* Memory: the encoder holds the file (plus parity) in RAM and the decoder holds
  the recovered payload; files larger than RAM are not supported yet.
* Geometry: small rotations/crops/scales are handled; mirrored, strongly
  rotated or cropped-into-the-border videos are not.  Burned-in overlays act as
  localised corruption and are handled only within the FEC budget.
* One archive per video: the first valid header defines the stream; frames of
  other stream ids are ignored.
* Future work: soft-decision LDPC using the MRC reliabilities, a 60 fps
  profile (YouTube grants ~1.5× bitrate at 60 fps), chroma as an extra
  channel for large cells, streaming encode/decode for files larger than RAM,
  and calibration of the channel models from real downloads.
