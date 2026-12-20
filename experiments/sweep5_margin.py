"""Sweep 5: robustness margin of the zero-error candidates from E4 on harsh / distorted / 2-pass channels."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive import protocol as P
from videoarchive.benchmark.runner import run_grid
from videoarchive.benchmark.channels import PROFILES

if __name__ == "__main__":
    base = P.Params(lead_seconds=0.5)
    grid = [
        replace(base, cell=6, hold=4),
        replace(base, cell=12, hold=1),
        replace(base, cell=12, hold=2, level_bits=2),
        replace(base, cell=12, hold=2),
        replace(base, cell=8, hold=3),
    ]
    chans = PROFILES["harsh"] + PROFILES["distort"] + ["yt2p-h264-1080", "yt2p-h264-720", "yt2p-vp9-720"]
    run_grid(grid, chans, "/tmp/claude-1000/s/903511876313/scratchpad/sweep5",
             "experiments/results/sweep5_margin.jsonl", file_size=150_000, workers=10)
