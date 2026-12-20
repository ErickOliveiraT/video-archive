"""Sweep 3: rolling (band-wise) update vs whole-frame hold, 1-pass and 2-pass H.264."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive import protocol as P
from videoarchive.benchmark.runner import run_grid

if __name__ == "__main__":
    base = P.Params(lead_seconds=0.5)
    grid = [replace(base, cell=c, hold=h, rolling=r) for c in (4, 5, 6) for h in (2, 3, 4) for r in (False, True)]
    run_grid(grid, ["yt-h264-1080", "yt-h264-720", "yt2p-h264-1080", "yt2p-h264-720", "yt-vp9-720"],
             "/tmp/claude-1000/s/903511876313/scratchpad/sweep3",
             "experiments/results/sweep3_rolling.jsonl", n_frames=12, workers=10)
