"""Frame synchronisation: locate the border ring, estimate the geometry, read the header.

Coordinates are *continuous*: pixel (i, j) covers [j, j+1) x [i, i+1), so its
centre is (j+0.5, i+0.5).  This keeps sub-pixel geometry exact when the
observed frame has a different resolution than the encoder canvas.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import protocol as P
from .fec import rs


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(-1, 2).astype(np.float64)
    s = pts.sum(1)
    d = pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]])


def coarse_quad(gray: np.ndarray) -> np.ndarray | None:
    """Approximate border outer corners (TL, TR, BR, BL) in continuous coordinates."""
    h, w = gray.shape
    scale = 480.0 / max(w, h)
    small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.25 * small.shape[0] * small.shape[1]:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float64)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    # contour points are pixel indices of the outermost bright pixels; the edge
    # lies roughly half a pixel outside them -- refined later anyway.
    quad = _order_corners(quad)
    centre = quad.mean(0)
    quad = quad + 0.5 + 0.5 * np.sign(quad - centre)
    return quad / scale


def sample_bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample at continuous coordinates (pixel centres at +0.5)."""
    mx = (xs - 0.5).astype(np.float32)
    my = (ys - 0.5).astype(np.float32)
    shape = mx.shape
    out = cv2.remap(img, mx.reshape(1, -1), my.reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(shape).astype(np.float32)


def _line_intersect(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    a = np.array([[vx1, -vx2], [vy1, -vy2]])
    b = np.array([x2 - x1, y2 - y1])
    t = np.linalg.solve(a, b)
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def refine_quad(gray: np.ndarray, quad: np.ndarray, n_prof: int = 48) -> np.ndarray:
    """Sub-pixel refinement: fit a line to the dark->bright transition of every side."""
    lines = []
    centre = quad.mean(0)
    side_len = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    bh_obs = 0.5 * (side_len[1] + side_len[3])
    bw_obs = 0.5 * (side_len[0] + side_len[2])
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        if np.dot(centre - a, nrm) < 0:
            nrm = -nrm  # point inwards
        horizontal = i in (0, 2)
        bt = (P.BORDER_V * bh_obs) if horizontal else (P.BORDER_U * bw_obs)
        outside = 0.6 * P.MARGIN_FRAC / (1 - 2 * P.MARGIN_FRAC) * bh_obs
        inside = 0.8 * bt
        ts = np.linspace(0.08, 0.92, n_prof)
        offs = np.linspace(-outside, inside, 40)
        base = a[None, :] + ts[:, None] * (b - a)[None, :]
        pts = base[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        prof = sample_bilinear(gray, pts[..., 0], pts[..., 1])  # (n_prof, 40)
        lo = np.percentile(prof, 10, axis=1, keepdims=True)
        hi = np.percentile(prof, 95, axis=1, keepdims=True)
        thr = 0.5 * (lo + hi)
        good = (hi - lo)[:, 0] > 30
        edge_pts = []
        for k in np.nonzero(good)[0]:
            p = prof[k]
            above = np.nonzero(p >= thr[k, 0])[0]
            if above.size == 0 or above[0] == 0:
                continue
            j = above[0]
            frac = (thr[k, 0] - p[j - 1]) / max(p[j] - p[j - 1], 1e-6)
            o = offs[j - 1] + frac * (offs[j] - offs[j - 1])
            edge_pts.append(base[k] + o * nrm)
        if len(edge_pts) < 6:
            return quad
        ep = np.array(edge_pts, dtype=np.float32)
        line = cv2.fitLine(ep, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(line)
    corners = np.array([_line_intersect(lines[(i - 1) % 4], lines[i]) for i in range(4)])
    if np.abs(corners - quad).max() > 0.05 * max(bw_obs, bh_obs):
        return quad
    return corners


def unit_homography(quad: np.ndarray) -> np.ndarray:
    """Homography mapping unit square (u, v) -> observed continuous coordinates."""
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    return cv2.getPerspectiveTransform(src.astype(np.float32), quad.astype(np.float32)).astype(np.float64)


def _apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1) @ h.T
    return p[:, :2] / p[:, 2:3]


_HDR_CENTERS = P.header_cell_centers_unit()
_HDR_OFFS = np.array([(dx, dy) for dx in (-0.25, 0.0, 0.25) for dy in (-0.25, 0.0, 0.25)])


def header_soft(gray: np.ndarray, hu: np.ndarray) -> np.ndarray:
    cu, cv_ = P.HEADER_CELL_SIZE_UNIT
    pts = (_HDR_CENTERS[:, None, :] + _HDR_OFFS[None, :, :] * np.array([cu, cv_])).reshape(-1, 2)
    obs = _apply_h(hu, pts)
    vals = sample_bilinear(gray, obs[:, 0], obs[:, 1]).reshape(len(_HDR_CENTERS), -1)
    return vals.mean(1)


def decode_header_soft(vals: np.ndarray) -> P.FrameHeader | None:
    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    if hi - lo < 30:
        return None
    thr = 0.5 * (lo + hi)
    bits = (vals > thr).astype(np.uint8)
    cw = np.packbits(bits) ^ P.HEADER_WHITEN
    res = rs.decode(cw[None, :], P.HEADER_NSYM)
    if not res.ok[0]:
        return None
    return P.FrameHeader.unpack(res.data[0, :P.FRAME_HEADER_SIZE].tobytes())


def canvas_homography(hu: np.ndarray, layout: P.Layout) -> np.ndarray:
    """Homography mapping canvas continuous coords -> observed continuous coords."""
    m = layout.margin
    n = np.array([[1 / layout.bw, 0, -m / layout.bw], [0, 1 / layout.bh, -m / layout.bh], [0, 0, 1]])
    return hu @ n


def sample_grid(gray: np.ndarray, hc: np.ndarray, layout: P.Layout, inner: float = 0.5) -> np.ndarray:
    """Mean intensity of the central part of every data cell -> (rows, cols) float32."""
    c = layout.cell
    gw, gh = layout.cols * c, layout.rows * c
    t_in = np.array([[1, 0, layout.gx0 + 0.5], [0, 1, layout.gy0 + 0.5], [0, 0, 1]])
    t_out = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]])
    m = t_out @ hc @ t_in  # dst index -> src index
    warped = cv2.warpPerspective(gray, m, (gw, gh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
    a = int(round(c * (1 - inner) / 2))
    b = c - a
    if b <= a:
        a, b = c // 2, c // 2 + 1
    blk = warped.reshape(layout.rows, c, layout.cols, c)[:, a:b, :, a:b]
    return blk.mean(axis=(1, 3), dtype=np.float32)


class FrameSync:
    """Per-frame geometry + header detection."""

    def detect(self, gray: np.ndarray):
        quad = coarse_quad(gray)
        if quad is None:
            return None, None
        quad = refine_quad(gray, quad)
        hu = unit_homography(quad)
        hdr = decode_header_soft(header_soft(gray, hu))
        return hdr, hu
