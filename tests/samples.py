"""Generators for test files of many types and sizes (deterministic)."""
import io
import json
import os
import shutil
import zipfile

import numpy as np


def _png_jpeg(rng, size):
    import cv2
    img = (rng.random((size, size, 3)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.imencode(".png", img)[1].tobytes(), cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def _pdf(text: str) -> bytes:
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"]
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(out.tell())
        out.write(b"%d 0 obj\n" % i + o + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for o in offs:
        out.write(b"%010d 00000 n \n" % o)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def make_samples(directory: str, scale: int = 1) -> dict[str, str]:
    """Create sample files; ``scale`` multiplies the size of the scalable ones."""
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(2024)
    files = {}

    def put(name, data: bytes):
        path = os.path.join(directory, name)
        with open(path, "wb") as f:
            f.write(data)
        files[name] = path

    put("empty.bin", b"")
    put("one_byte.bin", b"\x00")
    words = ["video", "archive", "reed", "solomon", "frame", "codec", "luma", "parity", "ação", "日本"]
    text = " ".join(words[i] for i in rng.integers(0, len(words), 4000 * scale))
    put("notes.txt", text.encode("utf-8"))
    put("data.json", json.dumps({"items": [{"id": i, "v": float(rng.random()), "tag": words[i % 10]}
                                            for i in range(1500 * scale)]}, ensure_ascii=False).encode())
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("notes.txt", text)
        z.writestr("random.bin", rng.integers(0, 256, 20000 * scale, dtype=np.uint8).tobytes())
    put("bundle.zip", buf.getvalue())
    png, jpg = _png_jpeg(rng, 160 * scale)
    put("image.png", png)
    put("photo.jpg", jpg)
    put("doc.pdf", _pdf("VideoArchive test document"))
    exe = shutil.which("ls") or "/bin/ls"
    with open(exe, "rb") as f:
        put("program.elf", f.read())
    put("random_small.bin", rng.integers(0, 256, 3000, dtype=np.uint8).tobytes())
    put("random_medium.bin", rng.integers(0, 256, 250_000 * scale, dtype=np.uint8).tobytes())
    put("zeros.bin", bytes(100_000 * scale))  # worst case for whitening / codec statistics
    return files
