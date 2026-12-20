import numpy as np

from videoarchive import protocol as P
from videoarchive.decoder import decode_video
from videoarchive.pipeline import encode_file


def test_parallel_decode_matches(tmp_path):
    src = tmp_path / "p.bin"
    rng = np.random.default_rng(3)
    src.write_bytes(rng.integers(0, 256, 150_000, dtype=np.uint8).tobytes())
    vid = tmp_path / "p.mp4"
    # hold 3 at 30 fps: segment boundaries will cut through held frames
    p = P.Params(width=640, height=360, cell=4, hold=3, lead_seconds=0.5, preset="ultrafast", crf=12)
    st = encode_file(str(src), str(vid), p)
    assert st.duration_s > 12
    d1, s1 = decode_video(str(vid))
    d3, s3 = decode_video(str(vid), workers=3)
    assert d1 == src.read_bytes() and d3 == d1
    assert s3.synced_frames == s1.synced_frames
