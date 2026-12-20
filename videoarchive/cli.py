"""Command line interface: videoarchive encode | decode | inspect | benchmark | profiles | gui."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import protocol as P
from .profiles import DEFAULT_PROFILE, PROFILES, get_profile


def _res(s: str):
    named = {"1080p": (1920, 1080), "720p": (1280, 720), "1440p": (2560, 1440), "2160p": (3840, 2160), "4k": (3840, 2160)}
    if s.lower() in named:
        return named[s.lower()]
    w, h = s.lower().split("x")
    return int(w), int(h)


def cmd_encode(a):
    from .pipeline import encode_file
    over = dict(fps=a.fps, cell=a.cell, level_bits=a.levels_bits, hold=a.hold, inner_nsym=a.inner_nsym,
                outer_ratio=a.redundancy, codec=a.codec, crf=a.crf, preset=a.preset)
    if a.resolution:
        over["width"], over["height"] = _res(a.resolution)
    p = get_profile(a.profile, **over)
    out = a.output or os.path.splitext(a.input)[0] + ".mp4"
    st = encode_file(a.input, out, p)
    m = st.metrics(p)
    print(f"encoded {a.input} -> {out}")
    print(f"  profile {a.profile}: {p.width}x{p.height}@{p.fps} cell={p.cell}px levels={1 << p.level_bits} "
          f"hold={p.hold} RS({st.inner_n},{st.inner_n - p.inner_nsym}) outer={p.outer_ratio:.0%}")
    print(f"  {st.data_frames} data + {st.parity_frames} parity frames ({st.n_groups} group(s) of "
          f"{st.group_size}+{st.parity_per_group}), {st.video_frames} video frames, {st.duration_s:.1f} s")
    print(f"  payload/frame {st.payload_per_frame} B, throughput {m['throughput_Bps'] / 1024:.1f} KiB/s of video, "
          f"video {st.video_size / 1e6:.2f} MB (x{m['expansion']:.1f}), {st.seconds:.1f} s")
    if a.json:
        print(json.dumps(m, indent=2))


def cmd_decode(a):
    from .decoder import DecodeOptions, decode_video
    opts = DecodeOptions(analyze=True)
    data, st = decode_video(a.input, opts, workers=a.workers)
    if data is None:
        print(f"FAILED: {st.error}", file=sys.stderr)
        _print_stats(st)
        return 2
    out = a.output or st.filename or "recovered.bin"
    if os.path.isdir(out):
        out = os.path.join(out, st.filename or "recovered.bin")
    with open(out, "wb") as f:
        f.write(data)
    print(f"recovered {out} ({len(data)} bytes) SHA-256 verified")
    _print_stats(st)
    return 0


def _print_stats(st):
    print(f"  frames: {st.video_frames} read, {st.synced_frames} synced, {st.unique_seqs}/{st.expected_seqs} "
          f"payload frames seen, {st.data_frames_missing} data frames missing")
    print(f"  inner RS: {st.codewords} codewords, {st.codewords_corrected} corrected "
          f"({st.codewords_erasure_assisted} with soft erasures), {st.codewords_failed} failed, "
          f"{st.bytes_corrected} bytes fixed")
    if st.raw_bytes_checked:
        print(f"  raw channel: BER {st.raw_ber:.2e}, byte error rate {st.raw_byte_er:.2e}")
    print(f"  outer code: {st.segments_outer_recovered} segments rebuilt, {st.segments_unrecoverable} unrecoverable")
    print(f"  time {st.seconds:.1f} s")


def cmd_inspect(a):
    from .decoder import DecodeOptions, StreamDecoder
    from .video import probe, read_frames
    info = probe(a.input)
    print(f"video: {info['width']}x{info['height']} {info['fps']:.3f} fps {info['codec']} "
          f"{info['frames']} frames {info['duration']:.1f} s {info['size'] / 1e6:.2f} MB")
    dec = StreamDecoder(DecodeOptions(analyze=False, batch=1))
    for fr in read_frames(a.input, a.max_frames):
        dec.feed(fr)
        if dec.ref is not None and 0 in dec.ok and dec.ok[0].all():
            break
    if dec.ref is None:
        print("no VideoArchive frames found")
        return 2
    h = dec.ref
    print(f"VideoArchive protocol v{h.version}, stream id {h.stream_id:08x}")
    print(f"  canvas {h.width}x{h.height}, cell {h.cell}px, {1 << h.level_bits} levels, "
          f"RS({h.inner_n},{h.inner_n - h.inner_nsym}) x {dec.n_cw} codewords/frame, {dec.payload_size} B/frame")
    print(f"  {h.n_data} data frames, {h.n_groups} outer group(s), {h.n_parity} parity frames per group")
    if 0 in dec.ok and dec.ok[0].all():
        from .protocol import ContainerHeader
        try:
            ch, _ = ContainerHeader.unpack(dec.payload[0].tobytes())
            print(f"  file: {ch.filename!r} {ch.file_size} bytes, {ch.mime}")
            print(f"  sha256: {ch.sha256.hex()}")
            print(f"  created: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(ch.created))} UTC")
            print(f"  params: {json.dumps(ch.params)}")
        except ValueError as e:
            print(f"  container header not readable from first frame: {e}")
    return 0


def cmd_benchmark(a):
    from .benchmark.report import run_benchmark
    return run_benchmark(a)


def cmd_profiles(a):
    for name, p in PROFILES.items():
        print(f"{name:<22} {p.width}x{p.height}@{p.fps} cell={p.cell} levels={1 << p.level_bits} hold={p.hold} "
              f"RS parity={p.inner_nsym} outer={p.outer_ratio:.0%} crf={p.crf}")


def cmd_gui(a):
    from .gui.server import serve
    serve(a.host, a.port, a.workdir, a.workers, open_browser=not a.no_browser)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="videoarchive", description="Store arbitrary files inside videos that survive YouTube re-encoding.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="encode a file into a video")
    e.add_argument("input")
    e.add_argument("-o", "--output")
    e.add_argument("-p", "--profile", default=DEFAULT_PROFILE, choices=list(PROFILES))
    e.add_argument("-r", "--resolution", help="e.g. 1080p, 720p, 1920x1080")
    e.add_argument("--fps", type=int)
    e.add_argument("--cell", type=int, help="data cell size in pixels (density)")
    e.add_argument("--levels-bits", type=int, choices=[1, 2], help="bits per cell (1=binary, 2=4 grey levels)")
    e.add_argument("--hold", type=int, help="video frames per data frame (temporal redundancy)")
    e.add_argument("--inner-nsym", type=int, help="Reed-Solomon parity bytes per 255-byte codeword")
    e.add_argument("--redundancy", type=float, help="cross-frame parity ratio, e.g. 0.15")
    e.add_argument("--codec", choices=["libx264", "libx265", "libvpx-vp9", "libsvtav1", "ffv1"])
    e.add_argument("--crf", type=int)
    e.add_argument("--preset")
    e.add_argument("--json", action="store_true", help="print metrics as JSON")
    e.set_defaults(fn=cmd_encode)

    d = sub.add_parser("decode", help="recover the original file from a video")
    d.add_argument("input")
    d.add_argument("-o", "--output")
    d.add_argument("-j", "--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                   help="parallel decoding processes")
    d.set_defaults(fn=cmd_decode)

    i = sub.add_parser("inspect", help="show the archive metadata stored in a video")
    i.add_argument("input")
    i.add_argument("--max-frames", type=int, default=600)
    i.set_defaults(fn=cmd_inspect)

    b = sub.add_parser("benchmark", help="encode -> simulated channel -> decode experiments")
    b.add_argument("--profile", default="youtube", help="channel set: youtube, harsh, sweep, distort, full or a channel name")
    b.add_argument("--encode-profile", action="append", help="encoding profile(s) to test (default: all)")
    b.add_argument("--size", type=int, default=512 * 1024, help="test file size in bytes")
    b.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    b.add_argument("--workdir", default="benchmark_work")
    b.add_argument("--out", default="benchmark_results")
    b.set_defaults(fn=cmd_benchmark)

    pr = sub.add_parser("profiles", help="list encoding profiles")
    pr.set_defaults(fn=cmd_profiles)

    g = sub.add_parser("gui", help="start the local web interface")
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--host", default="127.0.0.1", help="loopback only (127.0.0.1, localhost or ::1)")
    g.add_argument("--workdir", help="where jobs are stored (default ~/VideoArchive)")
    g.add_argument("-j", "--workers", type=int, help="parallel decoding processes")
    g.add_argument("--no-browser", action="store_true", help="do not open the browser")
    g.set_defaults(fn=cmd_gui)

    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
