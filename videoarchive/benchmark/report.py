"""`videoarchive benchmark`: run encode -> channel -> decode for profiles and write a report."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import replace

from ..profiles import PROFILES as ENC_PROFILES
from .channels import CHANNELS, PROFILES as CHAN_PROFILES
from .runner import config_key, run_grid


def resolve_channels(spec: str) -> list[str]:
    out = []
    for part in spec.split(","):
        if part in CHAN_PROFILES:
            out += CHAN_PROFILES[part]
        elif part in CHANNELS:
            out.append(part)
        else:
            raise SystemExit(f"unknown channel/profile {part!r}")
    return out


def write_report(rows: list[dict], names: dict[str, str], path_md: str, title: str) -> str:
    by = defaultdict(dict)
    for r in rows:
        by[r["config"]][r["channel"]] = r
    chans = sorted({r["channel"] for r in rows})
    lines = [f"# {title}", "", time.strftime("Generated %Y-%m-%d %H:%M:%S"), ""]
    lines.append("## Recovery (✅ = byte-exact, SHA-256 verified)")
    lines.append("")
    lines.append("| profile | " + " | ".join(chans) + " |")
    lines.append("|---|" + "---|" * len(chans))
    for cfg, d in by.items():
        cells = []
        for c in chans:
            r = d.get(c)
            if r is None:
                cells.append("–")
            else:
                cells.append(("✅" if r.get("success") else "❌") + f" {r.get('raw_byte_er', 0):.1e}")
        lines.append(f"| {names.get(cfg, cfg)} | " + " | ".join(cells) + " |")
    lines += ["", "Cell values: recovery status + raw (pre-FEC) byte error rate.", ""]
    lines.append("## Capacity and cost")
    lines.append("")
    lines.append("| profile | file B | video frames | payload B/frame | useful bits/px | KiB/s of video | expansion | overhead | encode s |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for cfg, d in by.items():
        m = next(iter(d.values())).get("encode_metrics", {})
        if not m:
            continue
        lines.append(f"| {names.get(cfg, cfg)} | {m['file_size']} | {m['video_frames']} | {m['payload_bytes_per_data_frame']} | "
                     f"{m['useful_bits_per_pixel_per_video_frame']:.4f} | {m['throughput_Bps'] / 1024:.1f} | "
                     f"{m['expansion']:.1f} | {m['redundancy_overhead']:.0%} | {m['encode_seconds']:.1f} |")
    lines += ["", "## Error correction detail", ""]
    lines.append("| profile | channel | ok | raw BER | codewords | RS-corrected | soft-erasure | RS-failed | outer-rebuilt | unrecoverable | decode s |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for cfg, d in by.items():
        for c in chans:
            r = d.get(c)
            if not r or "codewords" not in r:
                continue
            lines.append(f"| {names.get(cfg, cfg)} | {c} | {'✅' if r['success'] else '❌'} | {r['raw_ber']:.1e} | "
                         f"{r['codewords']} | {r['cw_corrected']} | {r['cw_erasure_assisted']} | {r['cw_failed']} | "
                         f"{r['segments_outer_recovered']} | {r['segments_unrecoverable']} | {r['decode_s']:.1f} |")
    md = "\n".join(lines) + "\n"
    with open(path_md, "w") as f:
        f.write(md)
    return md


def run_benchmark(a) -> int:
    chans = resolve_channels(a.profile)
    profs = a.encode_profile or list(ENC_PROFILES)
    os.makedirs(a.out, exist_ok=True)
    params, names = [], {}
    for name in profs:
        p = replace(ENC_PROFILES[name], lead_seconds=0.5)
        params.append(p)
        names[config_key(p)] = name
    stamp = time.strftime("%Y%m%d-%H%M%S")
    jl = os.path.join(a.out, f"benchmark-{a.profile}-{stamp}.jsonl")
    rows = run_grid(params, chans, a.workdir, jl, file_size=a.size, workers=a.workers)
    md = write_report(rows, names, os.path.join(a.out, f"benchmark-{a.profile}-{stamp}.md"),
                      f"VideoArchive benchmark — channels: {a.profile}")
    print(md)
    ok = all(r.get("success") for r in rows)
    with open(os.path.join(a.out, "latest.json"), "w") as f:
        json.dump({"jsonl": jl, "all_ok": ok}, f)
    return 0 if ok else 1
