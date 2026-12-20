"""File <-> payload stream serialisation."""
from __future__ import annotations

import hashlib
import mimetypes
import os
import time

import numpy as np

from .protocol import ContainerHeader


def build_stream(path: str, params: dict | None = None, created: int | None = None) -> tuple[np.ndarray, ContainerHeader]:
    with open(path, "rb") as f:
        data = f.read()
    name = os.path.basename(path)
    hdr = ContainerHeader(
        file_size=len(data),
        sha256=hashlib.sha256(data).digest(),
        filename=name,
        mime=mimetypes.guess_type(name)[0] or "application/octet-stream",
        created=int(time.time()) if created is None else created,
        params=params or {},
    )
    blob = hdr.pack() + data
    return np.frombuffer(blob, dtype=np.uint8), hdr


def parse_stream(stream: bytes) -> tuple[ContainerHeader, bytes]:
    hdr, off = ContainerHeader.unpack(stream)
    data = stream[off:off + hdr.file_size]
    if len(data) != hdr.file_size:
        raise ValueError("stream shorter than declared file size")
    return hdr, data


def verify(hdr: ContainerHeader, data: bytes) -> bool:
    return hashlib.sha256(data).digest() == hdr.sha256
