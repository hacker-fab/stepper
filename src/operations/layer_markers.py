# Hacker Fab
# Layer-alignment markers, automatic: expose both markers of the first layer and find both on the next layer.
#
# The engine aligns a later layer with two markers (chip_progress.marker1/2): the first layer records where each
# marker was exposed, the next layer measures where it is now, and the two-point transform between them moves
# every tile.  What a marker record is worth decides the layer-to-layer error, so here both ends are measured:
#
# * recording (layer 1): the marker centre is the projected frame centre.  It is placed through the measured
#   projector -> camera mapping and the camera-vs-stage matrix the camera map measured (rotation and per-axis
#   scale), not a nominal pixel size; with the latent vision model it is also photographed right after the
#   exposure (before developing) and the record is where it really landed.
# * finding (later layers): the developed marker is found in a photo by its edges (lib/markers.py), wherever it
#   is in the view; if it is not in view a small camera map around the expected place is searched.  Then the
#   stage is moved until the marker sits at the photo centre ("last stretch"), so the final number depends on
#   the camera matrix only through a sub-pixel residual.

from __future__ import annotations

import dataclasses
import math
import os
from datetime import datetime
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.events import Event
from core.operation import ExecutionContext, sub_progress
from lib.alignment import FeatureMeasurer, align_to_target
from lib.img import save_png
from lib.mapping import MapConfig, map_area, status
from lib.markers import MarkerFind, draw_marker_find, find_marker, marker_legs, marker_template
from lib.run_folder import RunRecorder, save_calibration

from .camera_map import (
    CameraMapSession,
    EngineRig,
    _CameraMapOperation,
    camera_stage_matrix,
    camera_um_per_px,
    engine_sign,
    measure_stage_px_quick,
    px_to_stage_delta,
    stage_frame,
)
from .chip_z_leveling import generate_marker_pattern

Point = Tuple[float, float]

MARKER_PHOTO_FRAMES = 4  # averaged per marker photo (developed markers are clear; this only lowers the noise)
LATENT_FRAMES = 30  # averaged before the latent vision model (as its training data was taken)
CENTRE_TOL_PX = 0.7  # "last stretch": stop once the marker is this close to the photo centre
MAX_SPACING_ERR_UM = 6.0  # the two markers' spacing must agree with the recorded one within this


# ---- where the markers go ----


def placement_marker_offsets_um(placement, clearance_um: float = 150.0) -> Optional[List[Point]]:
    """Marker offsets (um, picture directions: x right, y down) from the area centre: marker 1 left of the tile
    block's top row, marker 2 right of its bottom row, clear of every tile's exposed footprint.
    ``placement``: a PlacementMap or a CameraMapSession (its approved placement)."""
    pm = getattr(placement, "placement", placement)
    if pm is None:
        return None
    ux, uy = pm.um_per_px
    x0 = y0 = math.inf
    x1 = y1 = -math.inf
    for t in pm.tiles:
        cx0, cy0, cx1, cy1 = t.crop
        fx, fy = pm.geo.frame_w / 2.0, pm.geo.frame_h / 2.0
        x0 = min(x0, t.center_um[0] + (cx0 - fx) * ux)
        x1 = max(x1, t.center_um[0] + (cx1 - fx) * ux)
        y0 = min(y0, t.center_um[1] + (cy0 - fy) * uy)
        y1 = max(y1, t.center_um[1] + (cy1 - fy) * uy)
    r = marker_radius_um()
    dx = (x1 - x0) / 2.0 + r + clearance_um
    dy = max(0.0, (y1 - y0) / 2.0 - r)
    mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return [(mx - dx, my - dy), (mx + dx, my + dy)]


def marker_radius_um(proj_um: Tuple[float, float] = (1037.0, 583.0)) -> float:
    """generate_marker_pattern draws within 0.28 x the short projector side of the centre (plus the numeral)."""
    return 0.28 * min(proj_um) * 1.15


def marker_stage_positions(
    center_um: Point, offsets_um: Sequence[Point], m: Tuple[float, float, float, float], um_per_px: float
) -> List[Point]:
    """Stage positions for marker offsets given in picture directions (x right, y down, um), through the
    camera-vs-stage matrix, so 'left' and 'up' mean what the camera shows whatever the stage axes do."""
    out = []
    for ox, oy in offsets_um:
        d = px_to_stage_delta(m, ox / um_per_px, oy / um_per_px)
        out.append((center_um[0] + d[0], center_um[1] + d[1]))
    return out


def positions_from_offsets(
    rig: EngineRig, session: CameraMapSession, context: ExecutionContext, center_um: Optional[Point], offsets_um: Sequence[Point]
) -> List[Point]:
    """Stage positions of markers at picture-direction offsets from ``center_um`` (current position if None)."""
    cam = rig.cam_size()
    m, _ = camera_stage_matrix(session, context, cam)
    um = 1.0 / math.sqrt(abs(np.linalg.det(np.array(m, float).reshape(2, 2))))
    c = center_um if center_um is not None else tuple(rig._pos()[:2])
    return marker_stage_positions(c, offsets_um, m, um)


# ---- latent vision (optional): the exposed marker before developing ----


class LatentVision:
    """The engine's latent vision model (camera frame under red light -> where the resist was exposed, 0..1).
    Loaded on first use; unavailable without PyTorch or the checkpoint (checkpoints/latent_vision)."""

    def __init__(self, checkpoint: Optional[str] = None):
        self.checkpoint = checkpoint
        self._model = None
        self._tried = False

    def available(self) -> bool:
        try:
            from lib.latent_vision_model import DEFAULT_LATENT_VISION_CHECKPOINT, resolve_checkpoint_path
        except Exception:  # noqa: BLE001 (PyTorch missing)
            return False
        return resolve_checkpoint_path(self.checkpoint or DEFAULT_LATENT_VISION_CHECKPOINT).is_file()

    def mask(self, photo_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Exposed-resist probability (uint8 0..255) for an averaged red photo, None if the model is unavailable."""
        if not self._tried:
            self._tried = True
            try:
                from lib.latent_vision_model import DEFAULT_LATENT_VISION_CHECKPOINT, load_latent_vision_model

                self._model = load_latent_vision_model(self.checkpoint or DEFAULT_LATENT_VISION_CHECKPOINT, device="cpu")
            except Exception as e:  # noqa: BLE001
                status(f"latent vision unavailable: {e}")
        if self._model is None:
            return None
        import torch

        h, w = photo_rgb.shape[:2]
        small = cv2.resize(photo_rgb, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)  # as trained
        x = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        out = self._model.predict(x).squeeze().cpu().numpy()
        return np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype(np.uint8)


# ---- shared steps ----


class _MarkerTools:
    def __init__(self, rig: EngineRig, session: CameraMapSession, context: ExecutionContext):
        self.rig, self.session, self.ctx = rig, session, context
        self.cam = rig.cam_size()
        self.m, self.m_source = camera_stage_matrix(session, context, self.cam)
        if self.m_source.startswith("nominal"):
            # nothing measured yet: a wrong direction or scale here would land in the marker record, so measure it
            measured = measure_stage_px_quick(rig)
            if measured is not None:
                self.m, self.m_source = measured, "measured now from two small steps"
                save_calibration(stage_px=list(measured), stage_px_cam_size=list(self.cam), stage_px_frame=stage_frame(context))
            else:
                status("camera vs stage could not be measured here (too little to see); using the nominal pixel size")
        self.proj = rig.projector_calibration()
        if self.proj is None:
            raise RuntimeError("no projector -> camera calibration (run Projector-Camera Calibration once)")
        self.proj_size = tuple(context.projector.projector_size())
        self.templates = {i: marker_template(generate_marker_pattern(i, self.proj_size), self.proj.a) for i in (1, 2)}
        self.legs = marker_legs(generate_marker_pattern(1, self.proj_size), self.proj.a)
        self.centre = (self.cam[0] / 2.0, self.cam[1] / 2.0)

    def go(self, pos: Point, settle_s: float) -> None:
        self.rig.move_to(*pos)
        self.rig.settle(settle_s)
        self.rig.autofocus()  # skipped on a leveled chip in quick mode

    def find(self, img: np.ndarray, idx: int, expected: Optional[Point] = None, search: Optional[float] = None) -> MarkerFind:
        t, c = self.templates[idx]
        return find_marker(img, t, c, expected, search, legs=self.legs)

    def stage_of_photo_px(self, stage: Point, px: Point) -> Point:
        d = px_to_stage_delta(self.m, px[0] - self.centre[0], px[1] - self.centre[1])
        return (stage[0] + d[0], stage[1] + d[1])


def _save(recorder: Optional[RunRecorder], name: str, img: np.ndarray, f: Optional[MarkerFind] = None, label: str = "") -> None:
    if recorder is None:
        return
    root = os.path.join(recorder.dir, "markers")
    os.makedirs(root, exist_ok=True)
    save_png(os.path.join(root, name), draw_marker_find(img, f, label) if f is not None else img)


def _inside_map(session: CameraMapSession, pos: Point) -> bool:
    """Whether ``pos`` is inside the mapped area, where a marker can be aligned to the camera map like a tile."""
    if session.center_um is None or session.mapped_um is None:
        return False
    return (abs(pos[0] - session.center_um[0]) <= session.mapped_um[0] / 2.0
            and abs(pos[1] - session.center_um[1]) <= session.mapped_um[1] / 2.0)


def expose_markers(
    rig: EngineRig,
    session: CameraMapSession,
    context: ExecutionContext,
    positions: Sequence[Point],
    exposure_ms: float,
    settle_s: float,
    report: Callable[[float, str], None],
    latent: Optional[LatentVision] = None,
) -> List[str]:
    """Expose marker 1 and 2 at the given stage positions and record them in chip_progress (first layer)."""
    cp = context.project.chip_progress
    if cp.marker1_chip is not None or cp.marker2_chip is not None:
        raise RuntimeError("markers are already recorded for this chip (reset the chip progress for a new first layer)")
    tools = _MarkerTools(rig, session, context)
    off = tools.proj.frame_centre_offset_px()
    lines = [f"camera vs stage: {tools.m_source}", f"projected frame centre {off[0]:+.1f}, {off[1]:+.1f} px from the photo centre"]
    recorder = session.recorder or RunRecorder(label="markers")
    session.recorder = recorder
    for k, (idx, pos) in enumerate(zip((1, 2), positions)):
        report(k / 2.0, f"Marker {idx}: moving to ({pos[0]:.0f}, {pos[1]:.0f}) um")
        tools.go(pos, settle_s)
        where = pos
        how = "open loop (no camera map here)"
        mr = session.map_result
        if mr is not None and mr.ok and mr.mosaic is not None and not _inside_map(session, pos):
            how = "open loop, outside the camera map (Toby style)"
        elif mr is not None and mr.ok and mr.mosaic is not None:
            # closed loop, like the tiles: the stage does not always stop where it is sent (backlash)
            al = align_to_target(
                rig, pos, [FeatureMeasurer(mr)], dataclasses.replace(mr.cfg, t_settle_s=settle_s), autofocus=False,
            )
            if al.ok:
                where = pos  # the map now sees the camera on the target, in the map's (= the tiles') stage frame
                how = f"aligned to the camera map ({al.message})"
            else:
                tools.go(pos, settle_s)
                how = f"open loop: alignment to the map failed ({al.message})"
        stage = rig._pos()[:2]
        rig.expose_frame(generate_marker_pattern(idx, tools.proj_size), f"marker{idx}", exposure_ms)
        planned = tools.stage_of_photo_px(where, tools.proj.to_px(0.5, 0.5))
        record = planned
        if latent is not None:
            report(k / 2.0 + 0.4, f"Marker {idx}: checking where it landed (latent vision)")
            photo = rig.grab_average(LATENT_FRAMES)
            mask = latent.mask(photo)
            if mask is not None:
                f = tools.find(mask, idx, tools.proj.to_px(0.5, 0.5), 120.0)
                _save(recorder, f"marker{idx}_latent.png", mask, f, f"marker {idx} latent")
                if f.ok:
                    # the UV image is not always where the red projector-camera calibration puts it (UV and red
                    # focus differently; the calibration can be old): use where it was really exposed
                    landed = tools.stage_of_photo_px(where, f.center_px)
                    miss = math.hypot(landed[0] - planned[0], landed[1] - planned[1])
                    record = landed
                    how += f"; seen before developing (latent vision), {miss:.2f} um from the projector calibration"
                else:
                    how += f"; latent vision did not find it ({f.reason})"
        msg = cp.locate_marker(idx, record)
        _add_exposure_record(context, cp, stage, rig._pos()[2], exposure_ms, kind="marker")
        lines.append(f"marker {idx}: recorded at ({record[0]:.2f}, {record[1]:.2f}) um, {how}")
        status(msg)
    context.project.invalidate_all_tile_caches()
    if context.event_bus is not None:
        context.event_bus.emit(Event.CHIP_PROGRESS_CHANGED, cp)
    report(1.0, "Markers exposed and recorded")
    return lines


def _add_exposure_record(
    context: ExecutionContext, cp, stage: Point, z: float, duration_ms: float, kind: Optional[str] = None,
    crop: Optional[Tuple[float, float, float, float]] = None, tile_index: Optional[int] = None,
) -> None:
    """Add an exposure to the chip's history (the stage map draws it).  ``crop``: the part of the projector frame
    that was lit (projector px, x0, y0, x1, y1); the footprint is that part, else the whole frame."""
    from core.chip_project import ExposureRecord
    from core.coordinate_system import apply_homography_2d, build_projector_to_chip_matrix

    mc = context.machine_config
    try:
        proj_size = tuple(context.projector.projector_size())
        m = build_projector_to_chip_matrix(
            stage_xy_corr=stage,
            projector_size=proj_size,
            camera_size=context.project.camera_size,
            projector_pixel_size=float(mc.optics.projector_pixel_size) if mc else 1.0,
            camera_pixel_size=float(mc.stage_calibration.camera_pixel_size) if mc else 1.0,
            proj_to_cam_matrix=mc.optics.proj_to_cam_matrix if mc else None,
            corr_to_chip_matrix=cp.get_corr_to_chip_matrix(),
        )
        x0, y0, x1, y1 = crop if crop is not None else (0.0, 0.0, float(proj_size[0]), float(proj_size[1]))
        corners = apply_homography_2d(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), m)
        footprint = [(float(c[0]), float(c[1])) for c in corners]
    except Exception:  # noqa: BLE001 (the record is for the history view only)
        footprint = None
    cp.add_exposure_record(
        ExposureRecord(
            coords=(stage[0], stage[1], float(z)), time=datetime.now(), duration=float(duration_ms),
            tile_index=tile_index, footprint_chip_corners=footprint, kind=kind,
        )
    )


def locate_marker(
    tools: _MarkerTools,
    idx: int,
    guess: Point,
    search_um: float,
    settle_s: float,
    report: Callable[[float, str], None],
    should_abort: Callable[[], bool],
    recorder: Optional[RunRecorder],
) -> Tuple[Point, List[str]]:
    """Stage position (corrected um) at which marker ``idx`` sits at the photo centre."""
    rig, lines = tools.rig, []
    tools.go(guess, settle_s)
    pos = guess
    photo = rig.grab_average(MARKER_PHOTO_FRAMES)
    f = tools.find(photo, idx)
    if not f.ok:
        report(0.1, f"Marker {idx} is not in view: mapping {2 * search_um:.0f} um around the expected place")
        cfg = MapConfig(
            um_per_px=camera_um_per_px(tools.ctx), cam_size=tools.cam, stage_px=tools.m, sign=engine_sign(tools.ctx),
            t_settle_s=settle_s, autofocus=not (rig.quick and rig.leveled), label=f"marker {idx} search",
        )
        mr = map_area(rig, cfg, (2 * search_um, 2 * search_um), guess, sub_progress(report, 0.1, 0.6), should_abort)
        if should_abort():
            raise RuntimeError("aborted")
        if mr.mosaic is None:
            raise RuntimeError(f"marker {idx}: the search map failed ({mr.message})")
        f = tools.find(mr.mosaic, idx)
        _save(recorder, f"marker{idx}_search_map.png", mr.mosaic, f, f"marker {idx}")
        if not f.ok:
            raise RuntimeError(
                f"marker {idx} not found within {search_um:.0f} um of ({guess[0]:.0f}, {guess[1]:.0f}) um ({f.reason}); "
                "jog onto it and use 'start at the current position'"
            )
        pos = mr.px_to_stage(*f.center_px)
        lines.append(f"marker {idx}: found on the search map, {math.hypot(pos[0] - guess[0], pos[1] - guess[1]):.0f} um from the guess")
        tools.go(pos, settle_s)
        photo = rig.grab_average(MARKER_PHOTO_FRAMES)
        f = tools.find(photo, idx)
        if not f.ok:
            raise RuntimeError(f"marker {idx}: on the map but not in the photo there ({f.reason})")
    first_miss = math.hypot(*(np.array(tools.stage_of_photo_px(pos, f.center_px)) - np.array(guess)))
    # last stretch: bring the marker to the photo centre, so the camera matrix only scales a sub-pixel residual
    for it in range(4):
        d = (f.center_px[0] - tools.centre[0], f.center_px[1] - tools.centre[1])
        if math.hypot(*d) <= CENTRE_TOL_PX:
            break
        pos = tools.stage_of_photo_px(pos, f.center_px)
        report(0.7 + 0.07 * it, f"Marker {idx}: centring ({math.hypot(*d):.1f} px off)")
        tools.go(pos, settle_s)
        photo = rig.grab_average(MARKER_PHOTO_FRAMES)
        f = tools.find(photo, idx, tools.centre, 150.0)
        if not f.ok:
            raise RuntimeError(f"marker {idx} lost while centring ({f.reason})")
    found = tools.stage_of_photo_px(pos, f.center_px)
    other = tools.find(photo, 3 - idx, f.center_px, 6.0)
    _save(recorder, f"marker{idx}_found.png", photo, f, f"marker {idx}")
    lines.append(
        f"marker {idx}: at ({found[0]:.2f}, {found[1]:.2f}) um, {first_miss:.1f} um from where it was expected; "
        f"{f.reason}, rotated {f.angle_deg:+.1f} deg (template step)"
    )
    if other.ok and other.score > f.score + 0.05:
        lines.append(f"WARNING: this looks more like marker {3 - idx} ({other.score:.2f} vs {f.score:.2f})")
    return found, lines


def find_markers(
    rig: EngineRig,
    session: CameraMapSession,
    context: ExecutionContext,
    start_here: bool,
    search_um: float,
    settle_s: float,
    report: Callable[[float, str], None],
    should_abort: Callable[[], bool],
) -> List[str]:
    """Find both developed markers (a later layer) and update chip_progress' corrected-stage marker positions."""
    cp = context.project.chip_progress
    if not cp.has_reference_markers():
        raise RuntimeError("no markers recorded for this chip (expose them with the first layer)")
    tools = _MarkerTools(rig, session, context)
    recorder = RunRecorder(label="markers")
    ref1, ref2 = np.array(cp.marker1_chip, float), np.array(cp.marker2_chip, float)
    last1 = np.array(cp.marker1_corr or cp.marker1_chip, float)
    last2 = np.array(cp.marker2_corr or cp.marker2_chip, float)
    guess1 = tuple(rig._pos()[:2]) if start_here else tuple(last1)
    lines = [f"camera vs stage: {tools.m_source}"]
    f1, l1 = locate_marker(tools, 1, guess1, search_um, settle_s, sub_progress(report, 0.0, 0.5), should_abort, recorder)
    lines += l1
    shift = np.array(f1) - (np.array(guess1) if start_here else last1)
    guess2 = tuple(np.array(f1) + (ref2 - ref1)) if start_here else tuple(last2 + shift)
    f2, l2 = locate_marker(tools, 2, guess2, search_um, settle_s, sub_progress(report, 0.5, 0.95), should_abort, recorder)
    lines += l2
    spacing_ref = float(np.linalg.norm(ref2 - ref1))
    spacing = float(np.linalg.norm(np.array(f2) - np.array(f1)))
    err = spacing - spacing_ref
    lines.append(f"marker spacing {spacing:.2f} um vs {spacing_ref:.2f} um recorded ({err:+.2f} um)")
    if abs(err) > MAX_SPACING_ERR_UM:
        raise RuntimeError(
            "\n".join(lines) + f"\nthe spacing differs by more than {MAX_SPACING_ERR_UM:.0f} um: a marker was misfound; nothing changed"
        )
    cp.locate_marker(1, f1)
    msg = cp.locate_marker(2, f2)
    context.project.invalidate_all_tile_caches()
    lines.append(msg)
    lines.append(f"photos: {os.path.join(recorder.dir, 'markers')}")
    report(1.0, "Markers found; the next layer follows them")
    return lines


# ---- operations ----


class ExposeMarkersOperation(_CameraMapOperation):
    """First layer: expose marker 1 and 2 at the given stage positions and record them."""

    def __init__(
        self, session: CameraMapSession, offsets_um: Sequence[Point], exposure_ms: float, settle_s: float = 0.5,
        latent: Optional[LatentVision] = None, center_um: Optional[Point] = None,
    ):
        super().__init__("Expose Layer Markers", session)
        self.offsets_um, self.exposure_ms, self.settle_s = list(offsets_um), float(exposure_ms), float(settle_s)
        self.latent, self.center_um = latent, center_um

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        rig = self.session.rig_for(context, self, report_progress)
        rig.light_red()
        positions = positions_from_offsets(rig, self.session, context, self.center_um, self.offsets_um)
        self.session.last_lines = expose_markers(
            rig, self.session, context, positions, self.exposure_ms, self.settle_s, report_progress, self.latent
        )
        print("\n".join(self.session.last_lines), flush=True)
        return "Expose Layer Markers aborted" if self.is_aborted else None


class FindMarkersOperation(_CameraMapOperation):
    """Later layer: find both developed markers and update the chip transform."""

    def __init__(self, session: CameraMapSession, start_here: bool = False, search_um: float = 800.0, settle_s: float = 0.5):
        super().__init__("Find Layer Markers", session)
        self.start_here, self.search_um, self.settle_s = bool(start_here), float(search_um), float(settle_s)

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        rig = self.session.rig_for(context, self, report_progress)
        rig.light_red()
        try:
            self.session.last_lines = find_markers(
                rig, self.session, context, self.start_here, self.search_um, self.settle_s, report_progress, lambda: self.is_aborted
            )
        except RuntimeError as e:
            self.session.last_lines = str(e).splitlines()
            raise
        print("\n".join(self.session.last_lines), flush=True)
        return None
