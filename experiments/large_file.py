"""Large-file reference test: encode -> YouTube-like channel -> parallel decode, with timings."""
import json
import os
import sys
import time

sys.path.insert(0, ".")
from videoarchive.benchmark.channels import apply_channel
from videoarchive.benchmark.runner import make_test_file
from videoarchive.decoder import DecodeOptions, decode_video
from videoarchive.pipeline import encode_file
from videoarchive.profiles import get_profile

if __name__ == "__main__":
    work, size, profile, channel = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    src = make_test_file(os.path.join(work, f"large_{size}.bin"), size, seed=99)
    vid = os.path.join(work, f"large_{size}_{profile}.mp4")
    p = get_profile(profile)
    st = encode_file(src, vid, p)
    t = time.time()
    out = os.path.join(work, f"large_{size}_{profile}__{channel}.mkv")
    apply_channel(vid, out, channel, threads=8)
    t_chan = time.time() - t
    data, ds = decode_video(out, DecodeOptions(), workers=workers)
    ok = data == open(src, "rb").read()
    res = {"profile": profile, "channel": channel, "size": size, "ok": ok, "encode": st.metrics(p),
           "video_frames": st.video_frames, "duration_s": st.duration_s, "channel_s": t_chan,
           "decode_s": ds.seconds, "decode_workers": workers, "raw_ber": ds.raw_ber,
           "cw": ds.codewords, "cw_failed": ds.codewords_failed, "outer_rebuilt": ds.segments_outer_recovered,
           "channel_video_size": os.path.getsize(out), "error": ds.error}
    print(json.dumps(res, indent=1))
    with open("experiments/results/large_file.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
