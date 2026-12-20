"""Summarise sweep results: raw error rates and the net capacity they allow.

For every (config, channel) we take the measured raw byte error rate p and
compute the smallest inner RS parity `nsym` such that a 255-byte codeword fails
(errors-only decoding, independent byte errors after interleaving) with
probability < 1e-7.  Net throughput = payload bytes per second of video.
"""
import json
import math
import sys
from collections import defaultdict

from scipy_free_binom import binom_tail  # noqa: E402  (local helper below)


def main(path, channels=None, metric="worst"):
    rows = [json.loads(l) for l in open(path)]
    by_cfg = defaultdict(dict)
    for r in rows:
        if "params" not in r:
            continue
        if channels and r["channel"] not in channels:
            continue
        by_cfg[r["config"]][r["channel"]] = r
    chans = sorted({c for d in by_cfg.values() for c in d})
    print(f"{'config':<36}" + "".join(f"{c[-12:]:>13}" for c in chans) + f"{'nsym':>6}{'net KiB/s':>11}{'ok':>5}")
    summary = []
    for cfg in sorted(by_cfg):
        d = by_cfg[cfg]
        p = next(iter(d.values()))["params"]
        line = f"{cfg:<36}"
        worst = 0.0
        allok = True
        for c in chans:
            r = d.get(c)
            if r is None:
                line += f"{'-':>13}"
                continue
            be = r.get("raw_byte_er", 1.0)
            worst = max(worst, be)
            allok &= bool(r.get("success"))
            line += f"{be:>12.1e}{'' if r.get('success') else '!'}" + ("" if not r.get("success") else " ")
        nsym = needed_nsym(worst)
        raw = next(iter(d.values()))["encode_metrics"].get("payload_bytes_per_data_frame")
        from videoarchive.protocol import compute_layout
        lay = compute_layout(p["width"], p["height"], p["cell"], p["level_bits"])
        raw_bytes = (lay.raw_bytes // 255) * 255
        net = (raw_bytes * (255 - nsym) / 255 * p["fps"] / p["hold"] / 1.1 / 1024) if nsym < 255 else 0
        line += f"{nsym if nsym < 255 else 'inf':>6}{net:>11.1f}{'Y' if allok else 'n':>5}"
        print(line)
        summary.append((net, cfg, nsym, worst))
    print("\nbest by net throughput (worst-channel error rate):")
    for net, cfg, nsym, worst in sorted(summary, reverse=True)[:12]:
        print(f"  {cfg:<36} worst byte_er={worst:.2e} nsym={nsym} net={net:.1f} KiB/s")


def needed_nsym(p, target=1e-7, n=255):
    if p <= 0:
        return 8
    for nsym in range(2, 200, 2):
        t = nsym // 2
        if binom_tail(n, p, t + 1) < target:
            return max(nsym, 8)
    return 255


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else None)
