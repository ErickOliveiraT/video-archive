"""Sweep 2: pulse shaping + grid alignment vs cell size / hold on the hardest YouTube-like channels."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive import protocol as P
from videoarchive.benchmark.runner import run_grid

if __name__ == "__main__":
    base = P.Params(lead_seconds=0.5)
    grid = []
    for cell in (4, 5, 6):
        for hold in (2, 3, 4):
            for shape in (0, 2, 3):
                grid.append(replace(base, cell=cell, level_bits=1, hold=hold, shape=shape))
    for cell in (6, 8):
        for hold in (2, 4):
            for shape in (0, 3):
                grid.append(replace(base, cell=cell, level_bits=2, hold=hold, shape=shape))
    run_grid(grid, ["yt-h264-1080", "yt-h264-720", "yt-vp9-720", "yt-av1-720"],
             "/tmp/claude-1000/s/903511876313/scratchpad/sweep2",
             "experiments/results/sweep2_shaping.jsonl", n_frames=12, workers=10)
