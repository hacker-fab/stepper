# Hacker Fab
# Finding the layer-alignment markers (operations.chip_z_leveling.generate_marker_pattern: two triangles that
# meet at the marker centre, the marker number in the other two quadrants) in camera photos and camera maps.
#
# A developed marker does not look like the projected one: resist or etched silicon can come out lighter or
# darker than the chip, edges are rounded and grown or shrunk by the etch bias.  So it is found by its edges, not
# its brightness: the photo's edges, split by direction and each weighted alike (a faint marker next to a deep
# scratch), are compared with the expected marker's edges (lighter or darker gives the same edges); the score
# is the share of the marker's edges found.  The centre is then refined to the point where the two
# triangle tips meet.  That point is a checkerboard-like saddle, which stays put when the etch grows or shrinks
# both triangles alike.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass
class MarkerFind:
    ok: bool
    center_px: Point  # marker centre in the searched image (px, sub-pixel)
    score: float  # share of the expected marker's edges found there, 0..1
    angle_deg: float  # rotation of the found marker vs the expected one (photo px, x towards y), template step
    refined: bool  # moved to the triangle meeting point
    reason: str = ""


def marker_legs(marker_proj: np.ndarray, proj_to_photo: Sequence[float]) -> Tuple[np.ndarray, float]:
    """(photo px per projector px as a 2x2 matrix, triangle leg length in projector px) for refine_legs."""
    ph, pw = marker_proj.shape[:2]
    a = np.array(proj_to_photo, float).reshape(2, 2) @ np.diag([1.0 / pw, 1.0 / ph])
    return a, 0.28 * min(pw, ph)  # generate_marker_pattern: R = 0.28 x the short side


def marker_template(
    marker_proj: np.ndarray, proj_to_photo: Sequence[float], margin: float = 0.15
) -> Tuple[np.ndarray, Point]:
    """The marker as the camera expects to see it (float32 0..1) and the template px of the marker centre.

    ``marker_proj`` is the projector image (marker centred, any size); ``proj_to_photo`` the linear part
    (a00, a01, a10, a11) of projector-frame fraction -> photo px (ProjectorCalibration.a)."""
    g = marker_proj if marker_proj.ndim == 2 else cv2.cvtColor(marker_proj, cv2.COLOR_BGR2GRAY)
    ph, pw = g.shape
    a = np.array(proj_to_photo, float).reshape(2, 2) @ np.diag([1.0 / pw, 1.0 / ph])  # photo px per projector px
    ys, xs = np.nonzero(g > 0)
    if xs.size == 0:
        raise ValueError("the marker image is empty")
    r = max(np.abs(xs - pw / 2.0).max(), np.abs(ys - ph / 2.0).max()) * (1.0 + margin)
    corners = a @ np.array([[-r, r, r, -r], [-r, -r, r, r]])
    half = np.abs(corners).max(axis=1)
    size = (int(math.ceil(2 * half[0])) | 1, int(math.ceil(2 * half[1])) | 1)
    c = ((size[0] - 1) / 2.0, (size[1] - 1) / 2.0)
    m = np.hstack([a, (np.array(c) - a @ np.array([pw / 2.0, ph / 2.0]))[:, None]])
    out = cv2.warpAffine(g.astype(np.float32) / 255.0, m, size, flags=cv2.INTER_AREA)
    return out, c


def oriented_edges(img: np.ndarray, sigma: float = 2.0, k: float = 3.0, spread: float = 1.5, bins: int = 4) -> List[np.ndarray]:
    """Edge maps by edge direction (``bins`` channels over 0..180 deg, so light-on-dark and dark-on-light give
    the same), every edge weighted alike: a faint developed marker counts as much as a deep scratch."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    nz = mag[mag > 1e-7]
    noise = float(np.median(nz)) if nz.size > mag.size * 0.2 else 0.05 * float(mag.max())  # sensor/texture level
    lo = max(k * noise, 1e-6) * 1000.0
    e = cv2.Canny((gx * 1000).astype(np.int16), (gy * 1000).astype(np.int16), lo, 2 * lo, L2gradient=True) > 0
    pos = (np.arctan2(gy, gx) % math.pi) / math.pi * bins
    out = []
    for i in range(bins):
        d = np.abs(((pos - i + bins / 2.0) % bins) - bins / 2.0)  # circular distance to this bin
        out.append(cv2.GaussianBlur((np.clip(1.0 - d, 0.0, 1.0) * e).astype(np.float32), (0, 0), spread))
    return out


def _rotate(t: np.ndarray, c: Point, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-9:
        return t
    m = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    return cv2.warpAffine(t, m, (t.shape[1], t.shape[0]), flags=cv2.INTER_LINEAR)


def _coverage(img_ch: List[np.ndarray], t_ch: List[np.ndarray]) -> np.ndarray:
    """For every template position: how much of the template's edges the image has there, with the same
    direction (0..1).  Extra image edges (scratches, dust, other features) cost nothing."""
    acc = None
    tsum = 0.0
    for im, tm in zip(img_ch, t_ch):
        r = cv2.matchTemplate(im, tm, cv2.TM_CCORR)
        acc = r if acc is None else acc + r
        tsum += float((tm * tm).sum())
    return acc / max(tsum, 1e-9)


def refine_saddle(img: np.ndarray, guess: Point, half_window: int) -> Optional[Point]:
    """Sub-pixel position of the triangle meeting point near ``guess`` (None if it does not settle there)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    h, w = g.shape
    hw = int(max(3, half_window))
    if not (hw + 2 <= guess[0] < w - hw - 2 and hw + 2 <= guess[1] < h - hw - 2):
        return None
    pts = np.array([[guess]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.005)
    cv2.cornerSubPix(g, pts, (hw, hw), (-1, -1), crit)
    p = (float(pts[0, 0, 0]), float(pts[0, 0, 1]))
    return p if math.hypot(p[0] - guess[0], p[1] - guess[1]) <= 0.6 * hw else None


def _leg_edges(
    g: np.ndarray, c: np.ndarray, axis: np.ndarray, normal: np.ndarray, ts: np.ndarray, ks: np.ndarray, thr: float,
    sign: float,
):
    """Edge offsets (px along ``normal``) at points c + t * axis, for edges that rise along ``normal`` when
    sign = +1 (fall when -1); NaN where that edge is weaker than ``thr``.  A scratch next to the leg has an edge
    of each sign, the marker's leg only one."""
    pts = c[None, :] + ts[:, None] * axis[None, :]
    mx = (pts[:, 0:1] + ks[None, :] * normal[0]).astype(np.float32)
    my = (pts[:, 1:2] + ks[None, :] * normal[1]).astype(np.float32)
    prof = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.clip(sign * np.gradient(prof, axis=1), 0.0, None)
    i = np.clip(np.argmax(grad, axis=1), 1, len(ks) - 2)
    rows = np.arange(len(i))
    l, m, r = grad[rows, i - 1], grad[rows, i], grad[rows, i + 1]
    d = l - 2 * m + r
    safe = np.where(np.abs(d) > 1e-9, d, 1.0)
    pos = ks[i] + np.where(np.abs(d) > 1e-9, 0.5 * (l - r) / safe, 0.0)
    return np.where(m > thr, pos, np.nan)


def refine_legs(
    img: np.ndarray, guess: Point, ex: np.ndarray, ey: np.ndarray, r_proj: float, polarity: float = 1.0,
    half_px: int = 20, n: int = 96,
) -> Optional[Point]:
    """Sub-pixel marker centre from the four straight triangle legs, which lie on the two lines through the centre.

    ``ex``/``ey``: photo px per projector px along the projector x/y axes (turned to the matched angle);
    ``r_proj``: triangle leg length in projector px.  Each line has one leg of each triangle, on opposite sides of
    the centre and of the line, so an etch bias (both edges move outward or inward) and a small turn cancel in
    their mean; the median over many profiles ignores scratches crossing a leg, and after the first pass only a
    few px around the leg are looked at.  ``polarity``: +1 if the triangles are brighter than the chip."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.2)
    c = np.array(guess, float)
    ex, ey = np.array(ex, float), np.array(ey, float)
    gy_, gx_ = np.gradient(g)
    span = int(np.linalg.norm(ex) * r_proj * 1.2)
    x0, y0 = int(max(0, c[0] - span)), int(max(0, c[1] - span))
    local = np.hypot(gx_, gy_)[y0:int(c[1] + span), x0:int(c[0] + span)]
    thr = 2.0 * float(np.median(local)) if local.size else 0.0  # above the chip's texture / noise
    for it in range(4):
        ks = np.arange(-(half_px if it == 0 else 5), (half_px if it == 0 else 5) + 1, dtype=np.float32)
        lines = []
        for axis, other in ((ey, ex), (ex, ey)):  # the line along the projector y axis, then along x
            normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
            legs = []
            for sgn in (-1.0, 1.0):  # -1: the top-left triangle's leg, +1: the bottom-right one's
                ts = sgn * np.linspace(0.15, 0.85, n) * r_proj
                # the triangle lies on the sgn * other side of this leg: the edge rises along the normal towards it
                rising = polarity * (1.0 if normal @ (sgn * other) > 0 else -1.0)
                pos = _leg_edges(g, c, axis, normal, ts, ks, thr, rising)
                if np.isfinite(pos).sum() < n // 4:
                    return None
                legs.append(float(np.nanmedian(pos)))
            lines.append((normal, 0.5 * (legs[0] + legs[1])))
        (n1, d1), (n2, d2) = lines
        try:
            step = np.linalg.solve(np.array([n1, n2]), np.array([d1, d2]))
        except np.linalg.LinAlgError:
            return None
        c = c + step
        if np.hypot(*step) < 0.03 and it > 0:
            break
    if np.hypot(*(c - np.array(guess))) > half_px:
        return None
    return (float(c[0]), float(c[1]))


def marker_contrast(img: np.ndarray, centre: Point, ex: np.ndarray, ey: np.ndarray, r_proj: float) -> Tuple[float, float]:
    """Brightness of each triangle minus the empty quadrants beside them (grey levels).  A real marker has two
    triangles that differ from the chip the same way; a look-alike made of scratches does not."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    uv = np.array([(u, v) for u in np.linspace(0.12, 0.8, 9) for v in np.linspace(0.12, 0.8, 9) if u + v < 0.85])

    def sample(su: float, sv: float, avoid_numeral: bool) -> np.ndarray:
        pts = uv
        if avoid_numeral:  # the numeral sits at (0.5, 0.5) of its quadrant
            pts = pts[np.hypot(pts[:, 0] - 0.5, pts[:, 1] - 0.5) > 0.3]
        xy = np.array(centre)[None, :] + (su * pts[:, 0:1] * ex[None, :] + sv * pts[:, 1:2] * ey[None, :]) * r_proj
        mx, my = xy[:, 0:1].astype(np.float32), xy[:, 1:2].astype(np.float32)
        return cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()

    tl, br = sample(-1, -1, False), sample(1, 1, False)
    empty = np.concatenate([sample(1, -1, True), sample(-1, 1, True)])
    bg = float(np.median(empty))
    return float(np.median(tl) - bg), float(np.median(br) - bg)


def find_marker(
    img: np.ndarray,
    template: np.ndarray,
    template_center: Point,
    expected_px: Optional[Point] = None,
    search_px: Optional[float] = None,
    angles_deg: Sequence[float] = (-3.0, -1.5, 0.0, 1.5, 3.0),
    min_coverage: float = 0.22,
    min_gap: float = 0.08,
    down: int = 2,
    legs: Optional[Tuple[np.ndarray, float]] = None,
) -> MarkerFind:
    """Where the marker is in ``img`` (a photo or a stitched map), searching ``search_px`` around ``expected_px``
    (the whole image when not given).  Score: the share of the expected marker's edges found (see _coverage);
    it must also beat the best other place by ``min_gap``.  ``legs``: (photo px per projector px, 2x2; triangle
    leg length in projector px) from marker_template, for the sub-pixel centre from the triangle legs."""
    h, w = img.shape[:2]
    th, tw = template.shape
    x0, y0, x1, y1 = 0, 0, w, h
    if expected_px is not None and search_px is not None:
        x0 = int(max(0, expected_px[0] - search_px - template_center[0]))
        y0 = int(max(0, expected_px[1] - search_px - template_center[1]))
        x1 = int(min(w, expected_px[0] + search_px + (tw - template_center[0])))
        y1 = int(min(h, expected_px[1] + search_px + (th - template_center[1])))
    if x1 - x0 < tw or y1 - y0 < th:
        return MarkerFind(False, expected_px or (w / 2.0, h / 2.0), 0.0, 0.0, False, "the marker does not fit in the search area")
    roi = img[y0:y1, x0:x1]
    full = oriented_edges(roi)
    small = [cv2.resize(c, None, fx=1.0 / down, fy=1.0 / down, interpolation=cv2.INTER_AREA) for c in full]
    best = (-1.0, 0.0, (0, 0), None, None)
    for ang in angles_deg:
        t_ch = oriented_edges(_rotate(template, template_center, ang))
        t_small = [cv2.resize(c, None, fx=1.0 / down, fy=1.0 / down, interpolation=cv2.INTER_AREA) for c in t_ch]
        cov = _coverage(small, t_small)
        _, peak, _, loc = cv2.minMaxLoc(cov)
        if peak > best[0]:
            best = (float(peak), float(ang), loc, t_ch, cov)
    _, ang, loc, t_ch, cov = best
    # the best other place (outside the peak's own lobe): a marker must stand out from the clutter
    lobe = max(2, int(0.08 * min(tw, th) / down))
    masked = cov.copy()
    cv2.rectangle(masked, (loc[0] - lobe, loc[1] - lobe), (loc[0] + lobe, loc[1] + lobe), -1.0, -1)
    second = float(masked.max()) if masked.size else 0.0
    # full resolution around the coarse peak, with a parabolic sub-pixel peak
    cx, cy = loc[0] * down, loc[1] * down
    fx0, fy0 = max(0, cx - 2 * down), max(0, cy - 2 * down)
    fx1, fy1 = min(full[0].shape[1], cx + tw + 2 * down), min(full[0].shape[0], cy + th + 2 * down)
    res = _coverage([c[fy0:fy1, fx0:fx1] for c in full], t_ch)
    _, score, _, (lx, ly) = cv2.minMaxLoc(res)
    sx = sy = 0.0
    if 0 < lx < res.shape[1] - 1:
        l, c, r = res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]
        d = l - 2 * c + r
        sx = 0.5 * (l - r) / d if abs(d) > 1e-12 else 0.0
    if 0 < ly < res.shape[0] - 1:
        u, c, dn = res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]
        d = u - 2 * c + dn
        sy = 0.5 * (u - dn) / d if abs(d) > 1e-12 else 0.0
    centre = (x0 + fx0 + lx + sx + template_center[0], y0 + fy0 + ly + sy + template_center[1])
    score = float(score)
    if score < min_coverage:
        return MarkerFind(False, centre, score, -ang, False, f"no marker found ({score:.2f} of its edges seen, need {min_coverage:.2f})")
    if best[0] - second < min_gap:
        return MarkerFind(False, centre, score, -ang, False, f"ambiguous: another place matches almost as well ({best[0]:.2f} vs {second:.2f})")
    if legs is not None:
        a_lin, r_proj = legs
        rot = cv2.getRotationMatrix2D((0.0, 0.0), ang, 1.0)[:, :2]  # the template turn that matched
        ex, ey = rot @ a_lin[:, 0], rot @ a_lin[:, 1]
        c1, c2 = marker_contrast(img, centre, ex, ey, r_proj)
        if c1 * c2 <= 0 or min(abs(c1), abs(c2)) < max(2.0, 0.4 * max(abs(c1), abs(c2))):
            return MarkerFind(
                False, centre, score, -ang, False,
                f"edges match ({score:.2f}) but the two triangles do not differ from the chip alike ({c1:+.1f}, {c2:+.1f} grey levels)",
            )
        fine = refine_legs(img, centre, ex, ey, r_proj, polarity=1.0 if c1 > 0 else -1.0)
        if fine is not None:
            return MarkerFind(True, fine, score, -ang, True, f"{score:.2f} of its edges seen, centre from the triangle legs")
    return MarkerFind(True, centre, score, -ang, False, f"{score:.2f} of its edges seen (centre from the edges only)")


def draw_marker_find(img: np.ndarray, f: MarkerFind, label: str = "") -> np.ndarray:
    """A copy of the photo (RGB/grey) with the found centre marked, for the run folder."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    x, y = int(round(f.center_px[0])), int(round(f.center_px[1]))
    col = (0, 200, 0) if f.ok else (220, 0, 0)
    cv2.drawMarker(out, (x, y), col, cv2.MARKER_CROSS, 60, 2)
    cv2.putText(out, f"{label} {f.reason}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
    return out
