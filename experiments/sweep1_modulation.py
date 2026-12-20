"""Sweep 1: raw error rate of binary / 4-level luma cells vs cell size and hold, over the YouTube ladder."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive import protocol as P
from videoarchive.benchmark.runner import run_grid
from videoarchive.benchmark.channels import PROFILES

if __name__ == "__main__":
    base = P.Params(lead_seconds=0.5)
    grid = []
    for lb in (1, 2):
        for cell in (3, 4, 5, 6, 8):
            for hold in (1, 2, 4):
                grid.append(replace(base, cell=cell, level_bits=lb, hold=hold))
    run_grid(grid, PROFILES["youtube"], "/tmp/claude-1000/s/903511876313/scratchpad/sweep1",
             "experiments/results/sweep1_modulation.jsonl", n_frames=12, workers=10)
