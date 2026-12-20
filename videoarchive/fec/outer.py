"""Cross-frame erasure code (systematic MDS code built from a Cauchy matrix).

A *group* has G data rows and P parity rows (G + P <= 256).  Parity row j is
    parity_j = XOR_i C[j, i] * data_i,   C[j, i] = 1 / (x_j + y_i)
with distinct field elements x_j = j and y_i = P + i.  Every square sub-matrix
of a Cauchy matrix is invertible, therefore *any* G of the G+P rows suffice to
rebuild the group: up to P lost/corrupted rows per group are recoverable.
Rows are byte vectors (one frame payload or one segment of it).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .gf256 import INV, MUL, mat_inv


@lru_cache(maxsize=256)
def cauchy_matrix(n_parity: int, n_data: int) -> np.ndarray:
    if n_parity + n_data > 256:
        raise ValueError("group too large for GF(256)")
    x = np.arange(n_parity, dtype=np.int32)
    y = n_parity + np.arange(n_data, dtype=np.int32)
    return INV[(x[:, None] ^ y[None, :]).astype(np.uint8)]


def generator_row(index: int, n_data: int, n_parity: int) -> np.ndarray:
    """Row ``index`` of the (G+P) x G generator matrix [I; C]."""
    if index < n_data:
        r = np.zeros(n_data, dtype=np.uint8)
        r[index] = 1
        return r
    return cauchy_matrix(n_parity, n_data)[index - n_data]


def encode_parity(data_rows: np.ndarray, n_parity: int) -> np.ndarray:
    """data_rows: (G, L) uint8 -> parity rows (P, L)."""
    g, length = data_rows.shape
    c = cauchy_matrix(n_parity, g)
    out = np.zeros((n_parity, length), dtype=np.uint8)
    for i in range(g):
        row = data_rows[i]
        if not row.any():
            continue
        for j in range(n_parity):
            out[j] ^= MUL[c[j, i]][row]
    return out


def recover(rows: dict[int, np.ndarray], n_data: int, n_parity: int, want: list[int]) -> dict[int, np.ndarray]:
    """Rebuild data rows ``want`` from any ``n_data`` available rows.

    rows: mapping row-index (0..G+P-1) -> byte vector.  Raises ValueError if
    fewer than ``n_data`` rows are available.
    """
    if not want:
        return {}
    avail = sorted(rows)
    if len(avail) < n_data:
        raise ValueError(f"need {n_data} rows, have {len(avail)}")
    # prefer data rows (identity rows make the system cheaper/better conditioned)
    chosen = [i for i in avail if i < n_data] + [i for i in avail if i >= n_data]
    chosen = chosen[:n_data]
    a = np.stack([generator_row(i, n_data, n_parity) for i in chosen])
    ainv = _cached_inv(tuple(chosen), n_data, n_parity) if len(chosen) < 64 else mat_inv(a)
    src = np.stack([rows[i] for i in chosen])
    out = {}
    for w in want:
        coefs = ainv[w]
        acc = np.zeros(src.shape[1], dtype=np.uint8)
        for c, row in zip(coefs, src):
            if c:
                acc ^= MUL[c][row]
        out[w] = acc
    return out


@lru_cache(maxsize=1024)
def _cached_inv(chosen: tuple, n_data: int, n_parity: int) -> np.ndarray:
    a = np.stack([generator_row(i, n_data, n_parity) for i in chosen])
    return mat_inv(a)
