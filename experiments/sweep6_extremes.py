"""Sweep 6: candidates for the maximum-density and maximum-reliability profiles."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive import protocol as P
from videoarchive.benchmark.runner import run_grid
from videoarchive.benchmark.channels import PROFILES

if __name__ == "__main__":
    base = P.Params(lead_seconds=0.5)
    dens = [replace(base, cell=c, level_bits=b, hold=1, crf=crf)
            for (c, b, crf) in ((2, 1, 10), (3, 1, 10), (3, 2, 10), (4, 2, 10), (6, 2, 12))]
    run_grid(dens, ["identity", "h264-crf23", "vp9-4000k", "yt-vp9-1080", "yt-av1-1080"],
             "/tmp/claude-1000/s/903511876313/scratchpad/sweep6", "experiments/results/sweep6_density.jsonl",
             file_size=300_000, workers=10)
    rel = [replace(base, cell=12, hold=3), replace(base, cell=18, hold=2), replace(base, cell=24, hold=2),
           replace(base, cell=18, hold=3)]
    run_grid(rel, PROFILES["harsh"] + ["yt2p-h264-1080", "geom-h264-1080", "fps25-h264-1080"],
             "/tmp/claude-1000/s/903511876313/scratchpad/sweep6", "experiments/results/sweep6_reliability.jsonl",
             file_size=60_000, workers=10)
