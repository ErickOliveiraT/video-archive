"""Sweep 7: more redundancy for the balanced profile on its weakest channels."""
import sys
from dataclasses import replace
sys.path.insert(0, ".")
from videoarchive.benchmark.runner import run_grid
from videoarchive.profiles import PROFILES

if __name__ == "__main__":
    b = replace(PROFILES["balanced"], lead_seconds=0.5)
    grid = [replace(b, inner_nsym=40, outer_ratio=0.2), replace(b, inner_nsym=48, outer_ratio=0.15)]
    run_grid(grid, ["geom-h264-1080", "yt2p-h264-1080", "double-h264-vp9-720", "pad-vp9-720", "yt-h264-1080"],
             "/tmp/claude-1000/s/903511876313/scratchpad/sweep7", "experiments/results/sweep7_balanced.jsonl",
             file_size=300_000, workers=4)
