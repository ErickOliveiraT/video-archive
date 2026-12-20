"""Video -> soft symbols -> bytes -> error correction -> original file."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import protocol as P
from .binary import parse_stream, verify
from .encoder import GRAY, interleaver
from .fec import outer, rs
from .sync import FrameSync, canvas_homography, sample_grid
from .video import read_frames


# ---------------------------------------------------------------------------
# Demodulation
# ---------------------------------------------------------------------------
def kmeans1d(v: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    c = np.percentile(v, 100 * (np.arange(k) + 0.5) / k).astype(np.float64)
    for _ in range(iters):
        b = 0.5 * (c[1:] + c[:-1])
        lab = np.digitize(v, b)
        sums = np.bincount(lab, weights=v, minlength=k)
        cnt = np.bincount(lab, minlength=k)
        newc = np.where(cnt > 0, sums / np.maximum(cnt, 1), c)
        if np.allclose(newc, c, atol=1e-3):
            c = newc
            break
        c = newc
    return np.sort(c)


def local_centers(values: np.ndarray, k: int, tiles: int) -> np.ndarray:
    """Per-cell level centres estimated on a coarse tile grid and bilinearly interpolated."""
    rows, cols = values.shape
    ty = np.linspace(0, rows, tiles + 1).astype(int)
    tx = np.linspace(0, cols, tiles + 1).astype(int)
    glob = kmeans1d(values.ravel(), k)
    cen = np.zeros((tiles, tiles, k))
    for i in range(tiles):
        for j in range(tiles):
            t = values[ty[i]:ty[i + 1], tx[j]:tx[j + 1]].ravel()
            c = kmeans1d(t, k, iters=8) if t.size >= 16 * k else glob
            # guard against a collapsed tile (should be balanced thanks to whitening)
            if np.min(np.diff(c)) < 0.3 * np.min(np.diff(glob)):
                c = glob
            cen[i, j] = c
    yc = (ty[:-1] + ty[1:]) / 2 - 0.5
    xc = (tx[:-1] + tx[1:]) / 2 - 0.5
    yy = np.clip(np.interp(np.arange(rows), yc, np.arange(tiles)), 0, tiles - 1)
    xx = np.clip(np.interp(np.arange(cols), xc, np.arange(tiles)), 0, tiles - 1)
    y0 = np.floor(yy).astype(int); y1 = np.minimum(y0 + 1, tiles - 1); fy = (yy - y0)[:, None, None]
    x0 = np.floor(xx).astype(int); x1 = np.minimum(x0 + 1, tiles - 1); fx = (xx - x0)[None, :, None]
    c00 = cen[y0][:, x0]; c01 = cen[y0][:, x1]; c10 = cen[y1][:, x0]; c11 = cen[y1][:, x1]
    return (c00 * (1 - fy) * (1 - fx) + c01 * (1 - fy) * fx + c10 * fy * (1 - fx) + c11 * fy * fx)


def demodulate(values: np.ndarray, level_bits: int, tiles: int = 0):
    """Soft cell values (rows, cols) -> (level indices, reliability in [0, 1+])."""
    k = 1 << level_bits
    if tiles and tiles > 1:
        cen = local_centers(values, k, tiles).reshape(-1, k)
        v = values.ravel()[:, None]
        bnd = 0.5 * (cen[:, 1:] + cen[:, :-1])
        lev = (v > bnd).sum(1)
        half = 0.5 * np.diff(cen, axis=1).mean(1)
        rel = np.abs(v - bnd).min(1) / np.maximum(half, 1e-3)
        return lev.astype(np.uint8), rel.astype(np.float32)
    v = values.ravel()
    c = kmeans1d(v, k)
    b = 0.5 * (c[1:] + c[:-1])
    lev = np.digitize(v, b).astype(np.uint8)
    half = 0.5 * np.mean(np.diff(c))
    rel = np.abs(v[:, None] - b[None, :]).min(1) / max(half, 1e-3)
    return lev, rel.astype(np.float32)


def normalise_copy(values: np.ndarray, level_bits: int):
    """Map a copy to level centres 0..1 and estimate its combining weight 1/sigma^2."""
    k = 1 << level_bits
    c = kmeans1d(values.ravel()[::7], k, iters=8)
    span = c[-1] - c[0]
    if span < 8:
        return np.zeros_like(values), 1e-6
    x = (values - c[0]) / span
    cn = (c - c[0]) / span
    b = 0.5 * (cn[1:] + cn[:-1])
    sub = x.ravel()[::7]
    resid = sub - cn[np.digitize(sub, b)]
    var = float(np.mean(resid * resid)) + 1e-4
    return x.astype(np.float32), 1.0 / var


def levels_to_bytes(lev: np.ndarray, rel: np.ndarray, level_bits: int, n_bytes: int):
    per = 8 // level_bits
    lev = lev[: n_bytes * per]
    if level_bits == 1:
        bits = lev
    else:
        val = GRAY[2][lev]
        bits = np.empty(lev.size * 2, dtype=np.uint8)
        bits[0::2] = val >> 1
        bits[1::2] = val & 1
    b = np.packbits(bits)
    r = rel[: n_bytes * per].reshape(n_bytes, per).min(1)
    return b, r


# ---------------------------------------------------------------------------
# Result / statistics
# ---------------------------------------------------------------------------
@dataclass
class DecodeStats:
    video_frames: int = 0
    synced_frames: int = 0
    filler_frames: int = 0
    unique_seqs: int = 0
    expected_seqs: int = 0
    codewords: int = 0
    codewords_clean: int = 0
    codewords_corrected: int = 0
    codewords_erasure_assisted: int = 0
    codewords_failed: int = 0
    bytes_corrected: int = 0
    raw_byte_errors: int = 0      # measured on fully decoded frames
    raw_bit_errors: int = 0
    raw_bytes_checked: int = 0
    data_frames_missing: int = 0
    segments_outer_recovered: int = 0
    segments_unrecoverable: int = 0
    success: bool = False
    sha256_ok: bool = False
    error: str = ""
    seconds: float = 0.0
    filename: str = ""
    file_size: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def raw_ber(self) -> float:
        return self.raw_bit_errors / max(1, 8 * self.raw_bytes_checked)

    @property
    def raw_byte_er(self) -> float:
        return self.raw_byte_errors / max(1, self.raw_bytes_checked)


@dataclass
class DecodeOptions:
    tiles: int = 6               # local level estimation grid (0 = global)
    inner: float = 0.5           # fraction of each cell used for sampling
    batch: int = 48
    erasure_steps: tuple = (0.25, 0.5, 0.75)
    erasure_margin: int = 6      # spare syndromes kept for miscorrection detection
    max_frames: int | None = None
    analyze: bool = True
    truth: object = None         # optional callable seq -> expected raw frame bytes (benchmarks)
    combining: str = "mrc"       # "mrc" (noise-weighted) or "mean" for repeated copies of a frame


class StreamDecoder:
    """Incremental decoder: feed frames, then call finish()."""

    def __init__(self, opts: DecodeOptions | None = None):
        self.opts = opts or DecodeOptions()
        self.sync = FrameSync()
        self.stats = DecodeStats()
        self.ref: P.FrameHeader | None = None
        self.acc: dict[int, list] = {}           # seq -> [sum, count]
        self.ready: list[int] = []
        self.payload: dict[int, np.ndarray] = {}  # seq -> (n_cw, k)
        self.ok: dict[int, np.ndarray] = {}       # seq -> (n_cw,) bool
        self.stream_votes: Counter = Counter()
        self.attempted: dict[int, int] = {}       # seq -> copy count at last attempt

    # -- setup once the first header is known ------------------------------
    def _init_ref(self, hdr: P.FrameHeader):
        self.ref = hdr
        self.layout = P.compute_layout(hdr.width, hdr.height, hdr.cell, hdr.level_bits)
        self.n, self.nsym = hdr.inner_n, hdr.inner_nsym
        self.k = self.n - self.nsym
        self.n_cw, self.payload_size = P.frame_payload_layout(self.layout, self.n, self.nsym)
        self.perm = interleaver(self.layout, self.n, self.n_cw)

    def _compatible(self, h: P.FrameHeader) -> bool:
        r = self.ref
        return (h.stream_id == r.stream_id and h.width == r.width and h.height == r.height and h.cell == r.cell
                and h.level_bits == r.level_bits and h.n_data == r.n_data and h.inner_nsym == r.inner_nsym)

    def feed(self, gray: np.ndarray) -> None:
        self.stats.video_frames += 1
        hdr, hu = self.sync.detect(gray)
        if hdr is None:
            return
        self.stats.synced_frames += 1
        if hdr.frame_type == P.FRAME_FILLER:
            self.stats.filler_frames += 1
            return
        if self.ref is None:
            self._init_ref(hdr)
        if not self._compatible(hdr):
            return
        k, nb = hdr.seq, max(1, hdr.bands)
        if k > hdr.n_frames or (nb == 1 and k == hdr.n_frames) or hdr.phase >= nb:
            return
        # owner data frame of every band in this video frame
        owners = [k if j <= hdr.phase else k - 1 for j in range(nb)]
        todo = [j for j, o in enumerate(owners)
                if 0 <= o < hdr.n_frames and not (o in self.ok and self.ok[o].all())]
        if todo:
            hc = canvas_homography(hu, self.layout)
            vals = sample_grid(gray, hc, self.layout, self.opts.inner)
            cut = P.band_rows(self.layout.rows, nb)
            for j in todo:
                o = owners[j]
                r0, r1 = cut[j], cut[j + 1]
                if r1 <= r0:
                    continue
                v = vals[r0:r1]
                if self.opts.combining == "mrc":
                    # maximal-ratio combining: normalise the copy to level centres
                    # 0..1 and weight it by the inverse of its noise variance
                    v, w = normalise_copy(v, self.layout.level_bits)
                    v = v * w
                else:
                    w = 1.0
                a = self.acc.get(o)
                if a is None:
                    a = self.acc[o] = [np.zeros((self.layout.rows, self.layout.cols), np.float32),
                                       np.zeros(self.layout.rows, np.float64), 0]
                a[0][r0:r1] += v
                a[1][r0:r1] += w
                a[2] += 1
        self._advance(k, 1 if nb > 1 else 0)

    def _advance(self, k: int, lag: int):
        for s in list(self.acc):
            if (s < k - lag or s > k + lag) and s not in self.ready and self.attempted.get(s) != self.acc[s][2]:
                self.ready.append(s)
        if len(self.ready) >= self.opts.batch:
            self._process(self.ready)
            self.ready = []

    # -- inner decoding ------------------------------------------------------
    def _demod(self, seq: int):
        s, wsum, _ = self.acc[seq]
        seen = wsum > 0
        vals = np.where(seen[:, None], s / np.maximum(wsum, 1e-12)[:, None].astype(np.float32), np.float32(np.nan))
        if not seen.all():  # rows never received: neutral value, zero reliability (-> erasures)
            fill = np.nanmedian(vals) if seen.any() else 0.0
            vals = np.where(seen[:, None], vals, fill)
        lev, rel = demodulate(vals, self.layout.level_bits, self.opts.tiles)
        if not seen.all():
            rel = rel.reshape(self.layout.rows, self.layout.cols)
            rel[~seen] = 0
            rel = rel.ravel()
        raw_b, raw_r = levels_to_bytes(lev, rel, self.layout.level_bits, self.layout.raw_bytes)
        wh = P.frame_whitening(self.ref.stream_id, seq, self.layout.raw_bytes)
        b = raw_b ^ wh
        cw = b[self.perm].reshape(self.n_cw, self.n)
        r = raw_r[self.perm].reshape(self.n_cw, self.n)
        return cw, r, raw_b, wh

    def _process(self, seqs: list[int]):
        seqs = [s for s in seqs if s in self.acc and self.attempted.get(s) != self.acc[s][2]]
        if not seqs:
            return
        for s in seqs:
            self.attempted[s] = self.acc[s][2]
        demods = [self._demod(s) for s in seqs]
        cws = np.concatenate([d[0] for d in demods])
        rels = np.concatenate([d[1] for d in demods])
        res = rs.decode(cws, self.nsym)
        data, ok, ncorr = res.data, res.ok.copy(), res.n_corrected.copy()
        assisted = np.zeros_like(ok)
        for frac in self.opts.erasure_steps:
            bad = np.nonzero(~ok)[0]
            if bad.size == 0:
                break
            f = min(int(round(frac * self.nsym)), self.nsym - self.opts.erasure_margin)
            if f <= 0:
                continue
            order = np.argsort(rels[bad], axis=1)[:, :f]
            er = np.zeros((bad.size, self.n), dtype=bool)
            np.put_along_axis(er, order, True, axis=1)
            r2 = rs.decode(cws[bad], self.nsym, er, margin=self.opts.erasure_margin)
            got = r2.ok
            data[bad[got]] = r2.data[got]
            ok[bad[got]] = True
            ncorr[bad[got]] = r2.n_corrected[got]
            assisted[bad[got]] = True

        st = self.stats
        if self.opts.truth is not None:
            for i, seq in enumerate(seqs):
                exp = self.opts.truth(seq)
                if exp is not None:
                    diff = exp ^ demods[i][2]
                    st.raw_byte_errors += int(np.count_nonzero(diff))
                    st.raw_bit_errors += int(np.unpackbits(diff).sum())
                    st.raw_bytes_checked += diff.size
        for i, seq in enumerate(seqs):
            sl = slice(i * self.n_cw, (i + 1) * self.n_cw)
            prev_ok = self.ok.get(seq)
            fok = ok[sl]
            if prev_ok is not None:  # keep segments decoded in an earlier attempt
                merged = self.payload[seq].copy()
                merged[fok] = data[sl][fok, : self.k]
                self.payload[seq] = merged
                self.ok[seq] = prev_ok | fok
            else:
                self.payload[seq] = data[sl][:, : self.k].copy()
                self.ok[seq] = fok.copy()
            if self.ok[seq].all():
                if self.opts.analyze and self.opts.truth is None and fok.all():
                    self._analyze(seq, data[sl], demods[i][2], demods[i][3])
                del self.acc[seq]
        st.codewords += ok.size
        st.codewords_clean += int((ok & (ncorr == 0)).sum())
        st.codewords_corrected += int((ok & (ncorr > 0)).sum())
        st.codewords_erasure_assisted += int(assisted.sum())
        st.codewords_failed += int((~ok).sum())
        st.bytes_corrected += int(ncorr[ok].sum())

    def _analyze(self, seq, cw_full, raw_b, wh):
        exp = np.zeros(self.layout.raw_bytes, dtype=np.uint8)
        # slots not covered by codewords carry pure whitening (zero payload)
        exp[self.perm] = cw_full.ravel()
        exp ^= wh
        diff = exp ^ raw_b
        self.stats.raw_byte_errors += int(np.count_nonzero(diff))
        self.stats.raw_bit_errors += int(np.unpackbits(diff).sum())
        self.stats.raw_bytes_checked += diff.size

    # -- outer decoding / reconstruction ---------------------------------------
    # -- parallel decoding support ---------------------------------------------
    def flush(self) -> None:
        pending = list(self.acc.keys())
        if pending:
            self._process(pending)
        self.ready = []

    _SUMMED = ("video_frames", "synced_frames", "filler_frames", "codewords", "codewords_clean",
               "codewords_corrected", "codewords_erasure_assisted", "codewords_failed", "bytes_corrected",
               "raw_byte_errors", "raw_bit_errors", "raw_bytes_checked")

    def export_state(self) -> dict:
        """Everything another StreamDecoder needs to merge this one's work."""
        self.flush()
        return {"ref": self.ref, "payload": self.payload, "ok": self.ok,
                "acc": {s: a for s, a in self.acc.items() if not self.ok.get(s, np.zeros(1, bool)).all()},
                "stats": {f: getattr(self.stats, f) for f in self._SUMMED}}

    def merge_state(self, other: dict) -> None:
        for f, v in other["stats"].items():
            setattr(self.stats, f, getattr(self.stats, f) + v)
        if other["ref"] is None:
            return
        if self.ref is None:
            self._init_ref(other["ref"])
        if not self._compatible(other["ref"]):
            return
        for s, ok in other["ok"].items():
            if s in self.ok:
                merged = self.payload[s].copy()
                merged[ok] = other["payload"][s][ok]
                self.payload[s] = merged
                self.ok[s] = self.ok[s] | ok
            else:
                self.ok[s], self.payload[s] = ok, other["payload"][s]
        for s, a in other["acc"].items():
            if s in self.ok and self.ok[s].all():
                continue
            mine = self.acc.get(s)
            if mine is None:
                self.acc[s] = [a[0].copy(), a[1].copy(), a[2]]
            else:
                mine[0] += a[0]; mine[1] += a[1]; mine[2] += a[2]
            self.attempted.pop(s, None)

    def finish(self) -> tuple[bytes | None, DecodeStats]:
        st = self.stats
        self.flush()
        if self.ref is None:
            st.error = "no valid VideoArchive frames found"
            return None, st
        h = self.ref
        D, NG, NP = h.n_data, h.n_groups, h.n_parity
        G = h.group_size
        st.expected_seqs = h.n_frames
        st.unique_seqs = len(self.ok)
        st.data_frames_missing = sum(1 for d in range(D) if d not in self.ok)
        zero_seg = np.zeros(self.k, dtype=np.uint8)
        out = np.zeros((D, self.n_cw, self.k), dtype=np.uint8)
        failed = False
        for g in range(NG):
            for c in range(self.n_cw):
                rows: dict[int, np.ndarray] = {}
                want = []
                for i in range(G):
                    d = i * NG + g
                    if d >= D:
                        rows[i] = zero_seg
                    elif d in self.ok and self.ok[d][c]:
                        rows[i] = self.payload[d][c]
                    else:
                        want.append(i)
                if not want:
                    for i in range(G):
                        d = i * NG + g
                        if d < D:
                            out[d, c] = rows[i]
                    continue
                for j in range(NP):
                    s = D + j * NG + g
                    if s in self.ok and self.ok[s][c]:
                        rows[G + j] = self.payload[s][c]
                if len(rows) < G:
                    st.segments_unrecoverable += len(want)
                    failed = True
                    continue
                rec = outer.recover(rows, G, NP, want)
                st.segments_outer_recovered += len(want)
                rows.update(rec)
                for i in range(G):
                    d = i * NG + g
                    if d < D:
                        out[d, c] = rows[i]
        if failed:
            st.error = f"{st.segments_unrecoverable} payload segments unrecoverable"
        stream = out.tobytes()
        try:
            chdr, data = parse_stream(stream)
        except ValueError as e:
            st.error = st.error or f"container: {e}"
            return None, st
        st.filename, st.file_size = chdr.filename, chdr.file_size
        st.extra["container"] = chdr
        st.sha256_ok = verify(chdr, data)
        st.success = st.sha256_ok and not failed
        if not st.sha256_ok and not st.error:
            st.error = "SHA-256 mismatch"
        return (data if st.sha256_ok else None), st


def _decode_segment(path: str, start: float, duration: float, opts: DecodeOptions, info: dict,
                    counter=None, key: int = 0) -> dict:
    dec = StreamDecoder(opts)
    for n, fr in enumerate(read_frames(path, start=start, duration=duration, info=info), 1):
        dec.feed(fr)
        if counter is not None and n % 30 == 0:
            counter[key] = n
    if counter is not None:
        counter[key] = dec.stats.video_frames
    return dec.export_state()


def decode_video(path: str, opts: DecodeOptions | None = None, workers: int = 1,
                 progress: Callable[[str, int, int], None] | None = None):
    """Decode a video.  ``workers > 1`` splits it into time segments decoded in
    parallel (frames are self-identifying, so segment boundaries need no care:
    partial accumulators of frames cut in two are merged before decoding).

    ``progress(phase, done, total)`` is called with phase ``"read"`` (video
    frames demodulated so far / frames in the file) and finally ``"fec"`` while
    error correction runs; an exception raised by it aborts decoding."""
    from .video import probe
    t0 = time.time()
    opts = opts or DecodeOptions()
    dec = StreamDecoder(opts)
    info = probe(path)
    total = info["frames"] or int(round(info["duration"] * info["fps"]))
    if workers > 1 and opts.truth is None and opts.max_frames is None and info["duration"] > 4 * workers:
        from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
        seg = info["duration"] / workers
        manager = None
        counter = None
        if progress:
            import multiprocessing
            manager = multiprocessing.Manager()
            counter = manager.dict()
        ex = ProcessPoolExecutor(workers)
        try:
            futs = [ex.submit(_decode_segment, path, i * seg, seg if i < workers - 1 else seg + 10, opts, info,
                              counter, i) for i in range(workers)]
            pending = set(futs)
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_EXCEPTION)
                if progress:
                    progress("read", sum(counter.values()), total)
                for f in done:
                    f.result()  # re-raise worker errors early
            for f in futs:
                dec.merge_state(f.result())
        except BaseException:
            for proc in list(getattr(ex, "_processes", {}).values()):
                proc.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown()
        finally:
            if manager is not None:
                manager.shutdown()
    else:
        for n, fr in enumerate(read_frames(path, opts.max_frames, info=info), 1):
            dec.feed(fr)
            if progress and n % 30 == 0:
                progress("read", n, total)
    if progress:
        progress("fec", dec.stats.video_frames, dec.stats.video_frames)
    data, st = dec.finish()
    st.seconds = time.time() - t0
    return data, st
