# Hacker Fab
# Image helpers for the camera map and tile placement (numpy / OpenCV): file I/O that works with non-ASCII
# Windows paths, pattern masks, camera-frame crops, and finding the projected ArUco grid in a photo.

from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np

from lib.ar_tag import detect_ar_tags
from lib.projector_camera_transform import generate_calibration_tag_grid_with_coords


def load_image(path: str) -> np.ndarray:
    """cv2.imread that also works with non-ASCII Windows paths."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def save_png(path: str, img: np.ndarray) -> None:
    """Write a PNG (also to non-ASCII Windows paths).  3-channel input is RGB, the camera's order."""
    save_png_bgr(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 and img.shape[2] == 3 else img)


def save_png_bgr(path: str, img_bgr: np.ndarray) -> None:
    """Write a PNG that is already in OpenCV's BGR order (drawings made with cv2)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError(f"could not encode {path}")
    buf.tofile(path)


def crop_center(img: np.ndarray, fraction: float) -> np.ndarray:
    """The middle ``fraction`` of a frame in both directions (no resampling, so um per px is unchanged)."""
    h, w = img.shape[:2]
    cw, ch = int(round(w * fraction)), int(round(h * fraction))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img[y0 : y0 + ch, x0 : x0 + cw]


def exposure_mask(img: np.ndarray) -> np.ndarray:
    """True where the pattern exposes (any colour channel bright). Patterns are blue on black."""
    a = np.asarray(img)
    if a.dtype == bool:
        return a
    if a.ndim == 3:
        a = a[..., :3].max(axis=2)
    return a > 127


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute grey difference (0-255) between two camera frames, on a quarter-size image."""
    def small(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        return cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)

    sa, sb = small(a), small(b)
    if sa.shape != sb.shape:
        return float("inf")
    return float(np.abs(sa - sb).mean())


def find_projected_grid(photo: np.ndarray, grid_n: int, canvas_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Corners of the projected ArUco grid (generate_calibration_tag_grid_with_coords) found in a camera photo.

    Returns (frame, photo): matching corners as fractions of the projected frame (0..1, x right, y down) and in
    photo px (N x 2 each).  A camera that sees the projector mirrored sees mirrored (invalid) markers, so the
    photo is also tried flipped left-right, with the corners mapped back."""
    _, coords = generate_calibration_tag_grid_with_coords(grid_n, canvas_size)
    w, h = canvas_size
    best: Tuple[list, list] = ([], [])
    for flip in (False, True):
        img = np.ascontiguousarray(photo[:, ::-1]) if flip else photo
        _, corners, ids = detect_ar_tags(img)
        frame_pts, photo_pts = [], []
        for c, i in zip(corners, ids.ravel() if ids is not None else []):
            if int(i) not in coords:
                continue
            for (fx, fy), (px, py) in zip(np.asarray(coords[int(i)]["corners"], float), c.reshape(4, 2)):
                frame_pts.append((fx / w, fy / h))
                photo_pts.append((float(photo.shape[1] - 1 - px) if flip else float(px), float(py)))
        if len(frame_pts) > len(best[0]):
            best = (frame_pts, photo_pts)
    return np.array(best[0], float).reshape(-1, 2), np.array(best[1], float).reshape(-1, 2)
