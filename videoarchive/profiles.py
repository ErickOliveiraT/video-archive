"""Predefined encoding profiles.

Every value is backed by experiments E1–E7 (docs/EXPERIMENTS.md).  All profiles
use 1920x1080 @ 30 fps and a grid aligned to codec blocks at 1080p *and* 720p.

* youtube-safe        12 px binary cells, every data frame shown twice.  Zero raw
                      errors on all YouTube-like rungs (H.264/VP9/AV1, 1080p and
                      720p), 2-pass encoders, double transcoding, geometry, fps
                      changes and H.264 at half the assumed YouTube bitrate.
* balanced            12 px cells with 4 grey levels, hold 2: twice the
                      capacity, survives every YouTube-like rung but has no
                      margin below ~3 Mbps H.264 at 1080p.
* maximum-density     2 px binary cells, no hold: ~44 kB per frame.  For local
                      archival or platforms that keep a high-quality copy; does
                      NOT survive YouTube's H.264 rung.
* maximum-reliability 18 px binary cells, hold 2, heavy FEC: survives even a
                      480p H.264 rung at 0.7 Mbps.
"""
from __future__ import annotations

from dataclasses import replace

from .protocol import Params

PROFILES: dict[str, Params] = {
    "youtube-safe": Params(cell=12, level_bits=1, hold=2, inner_nsym=32, outer_ratio=0.15),
    "balanced": Params(cell=12, level_bits=2, hold=2, inner_nsym=48, outer_ratio=0.15),
    "maximum-density": Params(cell=2, level_bits=1, hold=1, inner_nsym=32, outer_ratio=0.05, crf=10),
    "maximum-reliability": Params(cell=18, level_bits=1, hold=2, inner_nsym=48, outer_ratio=0.25),
}

DEFAULT_PROFILE = "youtube-safe"


def get_profile(name: str, **overrides) -> Params:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; available: {', '.join(PROFILES)}")
    over = {k: v for k, v in overrides.items() if v is not None}
    return replace(PROFILES[name], **over)
