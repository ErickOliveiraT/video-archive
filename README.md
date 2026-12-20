# VideoArchive

Store any file inside an ordinary MP4 video, so that it can be recovered
**byte for byte** even after the video has been re-encoded by YouTube (or any
lossy H.264 / VP9 / AV1 transcoder, downscaled to 720p, brightness-shifted,
frame-rate converted, …).

The video is treated as a noisy communication channel: big codec-aligned
black/white cells, a self-synchronising frame layout, Reed–Solomon codes inside
each frame, an MDS erasure code across frames, soft-decision decoding and a
SHA‑256 check of the result.  See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)
for the design and the experimental evidence, [`docs/FORMAT.md`](docs/FORMAT.md)
for the on-video format and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for
the full experiment log.

## Install

Requires Python ≥ 3.10 and FFmpeg (with libx264; libvpx/libsvtav1 for the
benchmarks) in `PATH`.

```bash
python -m venv .venv && .venv/bin/pip install -e '.[test]'
```

## Usage

```bash
videoarchive encode archive.zip -o archive.mp4              # profile youtube-safe (default)
videoarchive inspect archive.mp4                            # metadata stored in the video
videoarchive decode archive.mp4 -o recovered.zip            # verifies SHA-256
videoarchive decode downloaded_from_youtube.webm -o out/    # keeps the original file name
videoarchive profiles                                       # list profiles
videoarchive benchmark --profile youtube                    # encode → simulated YouTube → decode
```

Encoding options (override the profile): `--resolution 1080p|720p|WxH`,
`--fps`, `--cell` (density), `--levels-bits 1|2`, `--hold` (temporal
redundancy), `--inner-nsym` (RS parity per codeword), `--redundancy` (cross-frame
parity ratio), `--codec libx264|libx265|libvpx-vp9|libsvtav1|ffv1`, `--crf`,
`--preset`.

### Web interface

```bash
videoarchive gui            # opens http://localhost:8765/ in the browser
videoarchive gui --no-browser --port 9000 --workdir ~/VideoArchive
```

A local page (Portuguese) with three tabs:

* **Codificar** — pick files or whole folders (button or drag-and-drop), name the
  zip, choose a profile (each shows the resulting video length and a warning
  above YouTube's 15-minute limit for unverified accounts), then follow upload →
  zip → FEC → video rendering with a progress bar, ETA and cancel button.
* **Decodificar** — pick the downloaded video (or type its path on disk, which
  avoids copying big files). Shows progress, the recovered zip and its contents,
  and the error margin: Reed-Solomon corrections, raw channel BER, outer-code
  rebuilds, plus the input rendition (resolution, codec, bitrate) and the
  profile detected from the video. Matches the result against zips encoded on
  this machine.
* **Histórico** — every job, kept in `~/VideoArchive/jobs/<id>/` (`job.json`,
  zip, video / recovered file), with download, open-folder and delete.

Jobs run one at a time in the background; the page can be closed and reopened.
The server only listens on loopback, checks the `Host` header and requires a
per-run token, so other web pages cannot drive it.

### Profiles

| profile | cell | levels | hold | inner RS parity | outer parity | payload / s of video | simulated channels recovered |
|---|---|---|---|---|---|---|---|
| `youtube-safe` (default) | 12 px | 2 | 2 | 32 | 15 % | 15.4 KiB | 27/28 — every YouTube-like rung (H.264/VP9/AV1, 1080p/720p, 1- and 2-pass), H.264 at half bitrate, distortions |
| `balanced` | 12 px | 4 | 2 | 48 | 15 % | 28.4 KiB | 26/28 — every YouTube-like rung, less margin |
| `maximum-reliability` | 18 px | 2 | 2 | 48 | 25 % | 5.6 KiB | 28/28 — including 480p H.264 at 0.7 Mbps |
| `maximum-density` | 2 px | 2 | 1 | 32 | 5 % | 1.20 MiB | 8/28 — lossless or moderate re-encodes only; **not** for YouTube |

(All channels are FFmpeg simulations; see the technical report for the per-channel table.)

### Recommended YouTube workflow

1. `videoarchive encode file -o file.mp4` (profile `youtube-safe`).
2. Upload `file.mp4` (unlisted/private is fine).  Wait until HD processing is
   finished.
3. Download the best video stream, e.g. `yt-dlp -f bv <url>` (any of the
   1080p/720p H.264, VP9 or AV1 streams decodes).
4. `videoarchive decode downloaded.webm -o recovered/`.

## Tests and benchmarks

```bash
.venv/bin/python -m pytest              # unit, integrity, robustness and parallel-decoding tests
videoarchive benchmark --profile full   # all profiles × 29 simulated channels → benchmark_results/*.md
python experiments/sweep1_modulation.py # individual research sweeps (see docs/EXPERIMENTS.md)
```

## Layout

```
videoarchive/
  protocol.py    format constants, frame header, container header, geometry
  binary.py      file <-> payload stream (container header, SHA-256)
  fec/           GF(256), vectorised Reed-Solomon (errors+erasures), Cauchy erasure code
  encoder.py     payload -> codewords -> interleave -> whitening -> cells -> frames
  sync.py        border detection, sub-pixel geometry, header reading, grid sampling
  decoder.py     demodulation, copy combining, soft-erasure RS, outer recovery, parallel decode
  video.py       FFmpeg pipes
  pipeline.py    encode plan (data + parity frames) and video writing
  profiles.py    predefined profiles
  cli.py         command line
  gui/           local web interface (stdlib HTTP server + static page)
  benchmark/     simulated channels, experiment runner, report generator
tests/           pytest suite
experiments/     research sweeps + analysis; results/ holds raw JSONL results
docs/            FORMAT.md, EXPERIMENTS.md
```
