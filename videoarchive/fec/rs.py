"""Vectorised Reed-Solomon codec over GF(256).

All operations work on *batches* of codewords at once (numpy arrays of shape
``(m, n)``), so decoding thousands of codewords costs a few hundred numpy calls
instead of millions of Python-level operations.

Conventions (compatible with the ``reedsolo`` package, fcr=0, generator 2):
  * codeword byte ``p`` is the coefficient of ``x^(n-1-p)`` (index 0 = highest degree);
  * the first ``k`` bytes are the message (systematic code), the last ``nsym`` the parity;
  * shortened codes (``n < 255``) are supported transparently.

The decoder corrects any combination of ``e`` errors and ``f`` erasures with
``2e + f <= nsym`` (Berlekamp-Massey with erasure initialisation, Chien search,
Forney algorithm) and verifies every correction by recomputing the syndromes.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .gf256 import EXP, INV, LOG, MUL

_CHUNK = 4096


@lru_cache(maxsize=None)
def generator_poly(nsym: int) -> np.ndarray:
    """g(x) = prod_{i<nsym} (x - a^i), returned high-degree first, monic (len nsym+1)."""
    g = np.array([1], dtype=np.uint8)
    for i in range(nsym):
        root = EXP[i]
        ng = np.zeros(len(g) + 1, dtype=np.uint8)
        ng[:-1] ^= g
        ng[1:] ^= MUL[root][g]
        g = ng
    return g


def encode(msgs: np.ndarray, nsym: int) -> np.ndarray:
    """Systematically encode a batch of messages ``(m, k)`` -> codewords ``(m, k+nsym)``."""
    msgs = np.ascontiguousarray(msgs, dtype=np.uint8)
    m, k = msgs.shape
    if k + nsym > 255:
        raise ValueError("codeword longer than 255 bytes")
    g = generator_poly(nsym)[1:]  # drop leading 1
    rem = np.zeros((m, nsym), dtype=np.uint8)
    for i in range(k):
        coef = msgs[:, i] ^ rem[:, 0]
        rem[:, :-1] = rem[:, 1:]
        rem[:, -1] = 0
        rem ^= MUL[coef[:, None], g[None, :]]
    return np.concatenate([msgs, rem], axis=1)


def syndromes(cw: np.ndarray, nsym: int) -> np.ndarray:
    """S_j = c(a^j), j=0..nsym-1, for a batch ``(m, n)`` -> ``(m, nsym)`` (Horner)."""
    m, n = cw.shape
    alphas = EXP[np.arange(nsym)][None, :]
    s = np.zeros((m, nsym), dtype=np.uint8)
    for p in range(n):
        s = MUL[s, alphas] ^ cw[:, p : p + 1]
    return s


def _poly_eval_all(poly: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Evaluate low-first polynomials ``(m, d)`` at points ``xs`` (n,) -> ``(m, n)``."""
    m, d = poly.shape
    v = np.zeros((m, xs.shape[0]), dtype=np.uint8)
    xs_b = xs[None, :]
    for j in range(d - 1, -1, -1):
        v = MUL[v, xs_b] ^ poly[:, j : j + 1]
    return v


@dataclass
class DecodeResult:
    data: np.ndarray        # corrected codewords (m, n)
    ok: np.ndarray          # bool (m,)  codeword verified
    n_corrected: np.ndarray  # int (m,)  number of symbols changed


def decode(cw: np.ndarray, nsym: int, erasures: np.ndarray | None = None, margin: int = 0) -> DecodeResult:
    """Decode a batch of codewords.  ``erasures`` is an optional bool mask ``(m, n)``.

    ``margin`` keeps spare syndromes for error *detection*: a correction with
    ``e`` errors and ``f`` erasures is accepted only if ``2e + f + margin <= nsym``.
    Without a margin, decoding with ``f`` close to ``nsym`` almost always
    "succeeds" -- often onto a wrong codeword (miscorrection).
    """
    cw = np.ascontiguousarray(cw, dtype=np.uint8)
    m, n = cw.shape
    out = cw.copy()
    ok = np.zeros(m, dtype=bool)
    ncorr = np.zeros(m, dtype=np.int32)
    if m == 0:
        return DecodeResult(out, ok, ncorr)
    for start in range(0, m, _CHUNK):
        sl = slice(start, min(m, start + _CHUNK))
        er = None if erasures is None else erasures[sl]
        d, o, c = _decode_chunk(cw[sl], nsym, er, margin)
        out[sl], ok[sl], ncorr[sl] = d, o, c
    return DecodeResult(out, ok, ncorr)


def _decode_chunk(cw: np.ndarray, nsym: int, erasures: np.ndarray | None, margin: int = 0):
    m, n = cw.shape
    out = cw.copy()
    ok = np.zeros(m, dtype=bool)
    ncorr = np.zeros(m, dtype=np.int32)

    s = syndromes(cw, nsym)
    clean = ~s.any(axis=1)
    ok[clean] = True
    bad = np.nonzero(~clean)[0]
    if bad.size == 0 or nsym == 0:
        return out, ok, ncorr

    s = s[bad]
    mb = bad.size
    # locator of position p:  X_p = a^(n-1-p)
    pos_exp = (n - 1 - np.arange(n)) % 255
    X = EXP[pos_exp]
    Xinv = EXP[(255 - pos_exp) % 255]

    # --- erasure locator Gamma(x) = prod (1 + X_i x), low-first -------------
    rho = np.zeros(mb, dtype=np.int32)
    gamma = np.zeros((mb, nsym + 1), dtype=np.uint8)
    gamma[:, 0] = 1
    if erasures is not None:
        er = erasures[bad]
        rho = er.sum(axis=1).astype(np.int32)
        too_many = rho > nsym
        er[too_many] = False
        rho[too_many] = 0
        maxr = int(rho.max()) if rho.size else 0
        if maxr:
            # erasure locators, padded with 0 (multiplying by 1 + 0x is a no-op)
            order = np.argsort(~er, axis=1, kind="stable")[:, :maxr]
            valid = np.take_along_axis(er, order, axis=1)
            locs = np.where(valid, X[order], 0).astype(np.uint8)
            for e in range(maxr):
                xe = locs[:, e : e + 1]
                shifted = np.zeros_like(gamma)
                shifted[:, 1:] = gamma[:, :-1]
                gamma = gamma ^ MUL[xe, shifted]
    else:
        too_many = np.zeros(mb, dtype=bool)

    # --- Berlekamp-Massey with erasures -------------------------------------
    lam = gamma.copy()
    B = gamma.copy()
    L = rho.copy()
    for r in range(1, nsym + 1):
        active = r > rho
        if not active.any():
            continue
        # delta = sum_j lam_j * S_{r-1-j}
        jmax = min(r, nsym + 1)
        delta = np.zeros(mb, dtype=np.uint8)
        for j in range(jmax):
            delta ^= MUL[lam[:, j], s[:, r - 1 - j]]
        xB = np.zeros_like(B)
        xB[:, 1:] = B[:, :-1]
        nz = active & (delta != 0)
        T = lam ^ MUL[delta[:, None], xB]
        upd = nz & (2 * L <= r + rho - 1)
        newB = np.where(upd[:, None], MUL[INV[delta][:, None], lam], xB)
        lam = np.where(nz[:, None], T, lam)
        L = np.where(upd, r + rho - L, L)
        B = np.where(active[:, None], newB, B)

    deg = np.where(lam.any(axis=1), nsym - np.argmax(lam[:, ::-1] != 0, axis=1), 0)
    feasible = (deg == L) & (2 * L - rho + margin <= nsym) & ~too_many

    # --- Chien search --------------------------------------------------------
    vals = _poly_eval_all(lam, Xinv)
    roots = vals == 0
    nroots = roots.sum(axis=1)
    feasible &= nroots == L

    # --- Forney ---------------------------------------------------------------
    omega = np.zeros((mb, nsym), dtype=np.uint8)
    for j in range(nsym):
        omega[:, j:] ^= MUL[lam[:, j : j + 1], s[:, : nsym - j]]
    dlam = np.zeros((mb, nsym), dtype=np.uint8)
    dlam[:, 0::2] = lam[:, 1::2][:, : dlam[:, 0::2].shape[1]]
    om_v = _poly_eval_all(omega, Xinv)
    dl_v = _poly_eval_all(dlam, Xinv)
    feasible &= ~(roots & (dl_v == 0)).any(axis=1)
    mag = MUL[MUL[X[None, :], om_v], INV[dl_v]]
    err = np.where(roots & feasible[:, None], mag, 0).astype(np.uint8)

    corrected = cw[bad] ^ err
    # verify
    good = feasible & ~syndromes(corrected, nsym).any(axis=1)
    idx = bad[good]
    out[idx] = corrected[good]
    ok[idx] = True
    ncorr[idx] = (err[good] != 0).sum(axis=1)
    return out, ok, ncorr
