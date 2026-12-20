"""Sweep 4: cells aligned to codec blocks at both 1080p and 720p (48-px lattice), YouTube ladder."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive import protocol as P
from videoarchive.benchmark.runner import run_grid
from videoarchive.benchmark.channels import PROFILES

if __name__ == "__main__":
    base = P.Params(lead_seconds=0.5)
    grid = []
    for c, holds in ((6, (2, 3, 4)), (8, (1, 2, 3)), (9, (1, 2)), (12, (1, 2))):
        grid += [replace(base, cell=c, hold=h) for h in holds]
    for c, holds in ((9, (2, 3)), (12, (1, 2, 3))):
        grid += [replace(base, cell=c, hold=h, level_bits=2) for h in holds]
    run_grid(grid, PROFILES["youtube"], "/tmp/claude-1000/s/903511876313/scratchpad/sweep4",
             "experiments/results/sweep4_aligned.jsonl", n_frames=12, workers=10)
