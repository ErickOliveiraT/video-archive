import numpy as np
import pytest

from videoarchive.fec import gf256, outer, rs


def test_gf_inverse():
    for a in range(1, 256):
        assert gf256.MUL[a, gf256.INV[a]] == 1


def test_rs_matches_reedsolo():
    reedsolo = pytest.importorskip("reedsolo")
    rng = np.random.default_rng(0)
    msg = rng.integers(0, 256, (4, 223), dtype=np.uint8)
    cw = rs.encode(msg, 32)
    codec = reedsolo.RSCodec(32)
    for i in range(4):
        assert bytes(codec.encode(bytearray(msg[i]))) == cw[i].tobytes()


@pytest.mark.parametrize("n,nsym", [(255, 32), (255, 64), (100, 20), (48, 16)])
def test_rs_errors_and_erasures(n, nsym):
    rng = np.random.default_rng(n + nsym)
    m = 400
    msg = rng.integers(0, 256, (m, n - nsym), dtype=np.uint8)
    cw = rs.encode(msg, nsym)
    rx = cw.copy()
    er = np.zeros_like(cw, dtype=bool)
    correctable = np.zeros(m, dtype=bool)
    for i in range(m):
        e = int(rng.integers(0, nsym // 2 + 4))
        f = int(rng.integers(0, nsym))
        pos = rng.choice(n, min(n, e + f), replace=False)
        rx[i, pos] ^= rng.integers(1, 256, pos.size, dtype=np.uint8)
        er[i, pos[e:]] = True
        correctable[i] = 2 * e + (pos.size - e) <= nsym
    res = rs.decode(rx, nsym, er)
    exact = (res.data == cw).all(1)
    assert (res.ok[correctable] & exact[correctable]).all()
    # with a detection margin, beyond-capacity patterns must not be miscorrected
    margin = 6
    res = rs.decode(rx, nsym, er, margin=margin)
    exact = (res.data == cw).all(1)
    nf = er.sum(1)
    ne = (rx != cw).sum(1) - nf
    within = 2 * ne + nf + margin <= nsym
    assert (res.ok[within] & exact[within]).all()
    assert not (res.ok & ~exact).any()


def test_outer_any_g_of_g_plus_p():
    rng = np.random.default_rng(5)
    G, Pn, L = 20, 5, 300
    data = rng.integers(0, 256, (G, L), dtype=np.uint8)
    par = outer.encode_parity(data, Pn)
    allrows = {i: data[i] for i in range(G)} | {G + j: par[j] for j in range(Pn)}
    for trial in range(20):
        lost = rng.choice(G + Pn, Pn, replace=False)
        rows = {k: v for k, v in allrows.items() if k not in lost}
        want = [i for i in lost if i < G]
        rec = outer.recover(rows, G, Pn, want)
        for i in want:
            assert (rec[i] == data[i]).all()
    with pytest.raises(ValueError):
        outer.recover({0: data[0]}, G, Pn, [1])
