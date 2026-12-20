"""Integrity: many file types and sizes, byte-exact (SHA-256) round trip without transcoding."""
import hashlib

import pytest

from videoarchive import protocol as P
from videoarchive.decoder import decode_video
from videoarchive.pipeline import encode_file

from .samples import make_samples


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    return make_samples(str(tmp_path_factory.mktemp("samples")))


FAST = P.Params(width=1280, height=720, cell=4, hold=1, lead_seconds=0.1, preset="ultrafast", crf=14)


@pytest.mark.parametrize("name", ["empty.bin", "one_byte.bin", "notes.txt", "data.json", "bundle.zip", "image.png",
                                  "photo.jpg", "doc.pdf", "program.elf", "random_small.bin",
                                  "random_medium.bin", "zeros.bin"])
def test_roundtrip(samples, tmp_path, name):
    src = samples[name]
    vid = tmp_path / (name + ".mp4")
    encode_file(src, str(vid), FAST)
    data, st = decode_video(str(vid))
    orig = open(src, "rb").read()
    assert data is not None, st.error
    assert hashlib.sha256(data).digest() == hashlib.sha256(orig).digest()
    assert st.filename == name
