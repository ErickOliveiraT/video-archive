"""GF(2^8) arithmetic with numpy lookup tables.

Field: GF(256) with primitive polynomial x^8+x^4+x^3+x^2+1 (0x11d), generator 2.
This is the same field used by QR codes, CDs/DVDs and the `reedsolo` package.
"""
from __future__ import annotations

import numpy as np

PRIM = 0x11D

EXP = np.zeros(512, dtype=np.uint8)
LOG = np.zeros(256, dtype=np.int32)
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= PRIM
EXP[255:510] = EXP[0:255]
LOG[0] = 0  # undefined; never used for 0 thanks to masking

# Full multiplication table: MUL[a, b] = a*b in GF(256).  64 KiB.
_a = np.arange(256)
_la = LOG[_a][:, None] + LOG[_a][None, :]
MUL = EXP[_la % 255].astype(np.uint8)
MUL[0, :] = 0
MUL[:, 0] = 0

INV = np.zeros(256, dtype=np.uint8)
INV[1:] = EXP[(255 - LOG[np.arange(1, 256)]) % 255]


def gf_pow(a: int, n: int) -> int:
    if a == 0:
        return 0 if n else 1
    return int(EXP[(LOG[a] * n) % 255])


def gf_mul(a: int, b: int) -> int:
    return int(MUL[a, b])


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("inverse of 0 in GF(256)")
    return int(INV[a])


def mat_inv(m: np.ndarray) -> np.ndarray:
    """Invert a square matrix over GF(256) by Gauss-Jordan elimination."""
    n = m.shape[0]
    a = np.concatenate([m.astype(np.uint8), np.eye(n, dtype=np.uint8)], axis=1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if a[r, col]:
                piv = r
                break
        if piv is None:
            raise np.linalg.LinAlgError("singular matrix over GF(256)")
        if piv != col:
            a[[col, piv]] = a[[piv, col]]
        a[col] = MUL[INV[a[col, col]], a[col]]
        for r in range(n):
            if r != col and a[r, col]:
                a[r] ^= MUL[a[r, col], a[col]]
    return a[:, n:]


def mat_vec_combine(coefs: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Compute XOR_i coefs[i] * rows[i] for a 1-D coefficient vector and a 2-D byte array."""
    out = np.zeros(rows.shape[1:], dtype=np.uint8)
    for c, row in zip(coefs, rows):
        if c:
            out ^= MUL[c][row]
    return out
