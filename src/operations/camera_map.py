# Hacker Fab
# Camera map -> tile placement -> closed-loop patterning -> finished-piece map, on the engine's hardware.
#
# The algorithms live in lib/ (mapping, placement, alignment, run_folder); this file connects them to the
# engine: EngineRig drives the stage, camera and projector through the ExecutionContext, and three operations
# run the steps from the "Map + Tiling" tab.  Reused from the engine: AutofocusOperation (and the machine
# config's autofocus stages / settle delay), optics.uv_z_offset (Optics Calibration tab), optics.proj_to_cam_matrix
# (projector-camera calibration), the stage calibration's chip Z leveling plane, and projector.wait_for_display.

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from core.operation import ExecutionContext, Operation, sub_progress
from lib.alignment import pattern_tiles
from lib.img import crop_center, find_projected_grid, frame_difference, load_image
from lib.mapping import (
    CAMERA_DEAD_S,
    CAMERA_LIT_FRACTION,
    DEFAULT_CAM_UM_PER_PX,
    PROJ_CHANGE_MAX_FRAMES,
    PROJ_CHANGE_MIN_DN,
    PROJ_CHANGE_NOISE_FACTOR,
    MapConfig,
    MapResult,
    ProjectorCalibration,
    fit_projector_calibration,
    map_area,
    predict_focus_z,
    scan_area_um,
    status,
)
from lib.placement import PlacementMap, area_for_tiles, tile_pattern
from lib.projector_camera_transform import generate_calibration_tag_grid_with_coords
from lib.run_folder import RunRecorder, load_calibration, map_finished_piece, save_calibration
from projector import ColorMode, ProjectorImageSource

from .autofocus import AutofocusOperation


class EngineRig:
    """The map / alignment ``Rig`` on the engine's stage, camera and projector.

    * Photos are the lit middle of the camera frame (CAMERA_LIT_FRACTION) and always a frame taken after the
      call (never the one that was already there); projector changes are confirmed by the camera.
    * Quick mode: when the chip has been leveled (Manual Control -> Chip Z Leveling), the stage calibration adds
      the chip's focal height to every move, so no autofocus runs per photo or per tile.  Otherwise the first
      photo gets the full autofocus, later ones the fine stage only, starting at the z the chip's tilt predicts.
    """

    def __init__(self, context: ExecutionContext, quick: bool = True):
        self.ctx = context
        self.quick = quick
        self.owner: Optional[Operation] = None  # the running operation (for abort and sub-operations)
        self.focus_points: List[Tuple[float, float, float]] = []
        self._focused_once = False
        self._proj_cal: Optional[ProjectorCalibration] = None
        self._full_size: Optional[Tuple[int, int]] = None  # camera frame size before the crop
        self.pattern_dir: Optional[str] = None
        self.exposure_ms: float = 8000.0
        self.report: Callable[[float, str], None] = lambda f, m: None
        # tile exposures for the chip's history: recorded at once, or (a list) kept to record later, e.g. while the
        # stage calibration is off and the positions are not in the chip's (corrected) stage coordinates
        self.deferred_records: Optional[List[dict]] = None

    # ---- state ----
    @property
    def leveled(self) -> bool:
        cal = self.ctx.stage.get_calibration() if self.ctx.stage is not None else None
        return cal is not None and getattr(cal, "enabled", True) and cal.get_chip_z_plane() is not None

    def _aborted(self) -> bool:
        return self.owner is not None and self.owner.is_aborted

    def _pos(self) -> Tuple[float, float, float]:
        p = self.ctx.stage.get_position()
        return float(p[0]), float(p[1]), float(p[2])

    # ---- Rig protocol ----
    def move_to(self, x_um: float, y_um: float) -> None:
        target = {"x": x_um, "y": y_um}
        if not (self.quick and self.leveled):
            z = predict_focus_z(self.focus_points, x_um, y_um)  # arrive near focus after a big move
            if z is not None:
                target["z"] = z
        if self.ctx.stage.move_absolute(target) is False:
            raise RuntimeError(f"stage refused the move to ({x_um:.0f}, {y_um:.0f}) um (out of bounds?)")

    def settle(self, seconds: float) -> None:
        self.ctx.delay_func(seconds)

    def _next_frame(self, skip: int = 0) -> np.ndarray:
        """The next frame the camera delivers after this call (RGB), never the one that was already there.

        ``skip`` more frames are dropped first: the first new frame may have been exposed before the call (while
        the stage was still moving), so photos skip it."""
        cam = self.ctx.camera
        for _ in range(skip):
            self._wait_new_frame(cam)
        self._wait_new_frame(cam)
        frame = cam.get_latest_frame()
        if frame is None:
            raise RuntimeError("no camera frame")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        self._full_size = (frame.shape[1], frame.shape[0])
        return np.ascontiguousarray(frame[..., ::-1])  # camera frames are BGR; the map code works in RGB

    def _wait_new_frame(self, cam) -> None:
        ref = getattr(cam, "_latest_frame", None)
        old = cam.get_latest_frame() if not hasattr(cam, "_latest_frame") else None
        t0 = time.monotonic()
        while True:
            if self._aborted():
                raise RuntimeError("aborted")
            if hasattr(cam, "_latest_frame"):
                cur = getattr(cam, "_latest_frame", None)
                if cur is not None and cur is not ref:
                    break
            else:  # cameras without the attribute: wait for the content to change (sensor noise always does)
                cur = cam.get_latest_frame()
                if cur is not None and (old is None or cur.shape != old.shape or frame_difference(cur, old) > 0.0):
                    break
            if time.monotonic() - t0 > CAMERA_DEAD_S:
                raise RuntimeError(f"camera delivered no new frame in {CAMERA_DEAD_S:.0f} s (stopped?)")
            time.sleep(0.005)

    def grab(self) -> np.ndarray:
        """The lit middle of the next camera frame (the dark edge outside the projector light is cut off)."""
        return crop_center(self._next_frame(skip=1), CAMERA_LIT_FRACTION)

    def grab_average(self, n: int) -> np.ndarray:
        """The mean of the next ``n`` photos (sensor noise down by sqrt(n); faint features show)."""
        acc = self.grab().astype(np.float32)
        for _ in range(max(1, int(n)) - 1):
            acc += self.grab()
        return np.clip(acc / max(1, int(n)) + 0.5, 0, 255).astype(np.uint8)

    def cam_size(self) -> Tuple[int, int]:
        f = self.grab()
        return (f.shape[1], f.shape[0])

    def project_and_confirm(self, change: Callable[[], None], what: str) -> np.ndarray:
        """Make a projector change and return once the camera shows it has finished (see the old UI's ModelRig)."""
        old_a, old = self._next_frame(), self._next_frame()
        change()
        self.ctx.projector.wait_for_display(timeout=2.0)
        noise = frame_difference(old_a, old)
        limit = max(PROJ_CHANGE_NOISE_FACTOR * noise, PROJ_CHANGE_MIN_DN)
        prev: Optional[np.ndarray] = None
        for _ in range(PROJ_CHANGE_MAX_FRAMES):
            frame = self._next_frame()
            if prev is not None and frame_difference(frame, old) > limit and frame_difference(frame, prev) <= limit:
                return frame
            prev = frame
        status(f"{what}: the camera picture did not settle within {PROJ_CHANGE_MAX_FRAMES} frames; carrying on")
        return prev if prev is not None else old

    def light_red(self) -> None:
        """Plain red light for photos: red does not expose the resist, and a projected red pattern would sit still
        in every photo and pull the matching."""
        p = self.ctx.projector
        if p.is_on and p.color_mode == ColorMode.RED and p.image_source == ProjectorImageSource.SOLID:
            return

        def change() -> None:
            p.set_on(False)
            p.set_image_source(ProjectorImageSource.SOLID)
            p.set_color_mode(ColorMode.RED)
            p.set_on(True)

        self.project_and_confirm(change, "solid red on")

    def autofocus(self) -> None:
        """The engine's AutofocusOperation (machine config stages), without its UV offset (photos are taken in red).
        Skipped in quick mode on a leveled chip."""
        if self.quick and self.leveled:
            return
        stages = list(self.ctx.machine_config.autofocus.stages) if self.ctx.machine_config is not None else None
        x, y, z0 = self._pos()

        def run(st) -> Optional[float]:
            op = AutofocusOperation(uv_z_offset=0.0, stages=st)
            if self.owner is not None:
                self.owner._current_sub_op = op
            try:
                err = op.execute(self.ctx, lambda f, m: None)
            finally:
                if self.owner is not None:
                    self.owner._current_sub_op = None
            if err:
                raise RuntimeError(f"autofocus: {err}")
            return op.best_red_z

        if self._focused_once and stages and len(stages) > 1:
            fine = stages[-1]
            z = run([fine])
            if z is None or abs(z - z0) >= fine.sweep_range - 2 * fine.threshold:
                status("autofocus: the fine search ended on the edge of its range, running all stages")
                z = run(stages)
        else:
            z = run(stages)
        if z is not None:
            self._focused_once = True
            self.focus_points.append((x, y, float(z)))
        self.light_red()  # the autofocus leaves the projector off

    def projector_calibration(self) -> Optional[ProjectorCalibration]:
        """Where the projector puts its frame in the photo: the machine config's proj_to_cam_matrix if it has one
        (projector-camera calibration), else measured once here from the projected 4x4 ArUco grid."""
        if self._proj_cal is not None:
            return self._proj_cal
        cam = self.grab()
        cs = (cam.shape[1], cam.shape[0])
        full = self._full_size or cs
        off = ((full[0] - cs[0]) / 2.0, (full[1] - cs[1]) / 2.0)  # the crop removed this much on the left / top
        proj_size = tuple(self.ctx.projector.projector_size())
        h = getattr(self.ctx.machine_config.optics, "proj_to_cam_matrix", None) if self.ctx.machine_config else None
        if h is not None:
            H = np.array(h, float)

            def to_cam(u: float, v: float) -> np.ndarray:
                p = H @ np.array([u * proj_size[0], v * proj_size[1], 1.0])
                return p[:2] / p[2] - np.array(off)

            c0, c1 = to_cam(1.0, 0.5) - to_cam(0.0, 0.5), to_cam(0.5, 1.0) - to_cam(0.5, 0.0)
            centre = to_cam(0.5, 0.5)
            a = (float(c0[0]), float(c1[0]), float(c0[1]), float(c1[1]))
            b = (float(centre[0] - 0.5 * (a[0] + a[1])), float(centre[1] - 0.5 * (a[2] + a[3])))
            self._proj_cal = ProjectorCalibration(a, b, cs)
            status(f"projector -> camera from the machine config: {self._proj_cal.describe()}")
            return self._proj_cal
        grid, _ = generate_calibration_tag_grid_with_coords(4, proj_size)
        p = self.ctx.projector

        def show_grid() -> None:
            p.set_on(False)
            p.set_image_source(ProjectorImageSource.GENERATED)
            p.set_generated_image(grid)
            p.set_color_mode(ColorMode.RED)
            p.set_on(True)

        photo = crop_center(self.project_and_confirm(show_grid, "calibration grid on"), CAMERA_LIT_FRACTION)
        cal = fit_projector_calibration(*find_projected_grid(photo[..., ::-1], 4, proj_size), cs)
        p.set_generated_image(None)
        self.light_red()
        if cal is None:
            status("projector -> camera: the grid markers were not found well enough; tiles use the placement")
            return None
        self._proj_cal = cal
        status(f"projector -> camera, measured: {cal.describe()}")
        return cal

    def expose(
        self, pattern: np.ndarray, proj_um_per_px: Tuple[float, float], crop: Tuple[int, int, int, int], name: str = "tile"
    ) -> None:
        """Expose one tile here: its pattern (footprint only) in UV at red focus + optics.uv_z_offset."""
        self.expose_frame(tile_pattern(pattern, crop), name)
        self.record_tile_exposure(pattern.shape[:2], crop, name)

    def record_tile_exposure(self, pattern_hw: Tuple[int, int], crop: Tuple[int, int, int, int], name: str) -> None:
        """Add the tile just exposed to the chip's exposure history (the stage map shades its lit footprint)."""
        project = getattr(self.ctx, "project", None)
        if project is None or self.ctx.projector is None:
            return
        pw, ph = (float(v) for v in self.ctx.projector.projector_size())
        sx, sy = pw / float(pattern_hw[1]), ph / float(pattern_hw[0])  # the pattern is resized to the frame
        lit = (crop[0] * sx, crop[1] * sy, crop[2] * sx, crop[3] * sy)
        m = re.fullmatch(r"tile(\d+)", name)
        rec = dict(pos=self._pos(), crop=lit, tile_index=int(m.group(1)) if m else None, duration_ms=self.exposure_ms)
        if self.deferred_records is not None:
            self.deferred_records.append(rec)
        else:
            add_tile_record(self.ctx, rec)

    def expose_frame(self, img: np.ndarray, name: str, exposure_ms: Optional[float] = None) -> None:
        """Expose a whole projector frame (black = unexposed) here in UV at red focus + optics.uv_z_offset, timed
        like ExposureOperation (wait_for_display before the timer starts, projector off at the end)."""
        ctx, p = self.ctx, self.ctx.projector
        proj_size = tuple(p.projector_size())
        exposure_ms = self.exposure_ms if exposure_ms is None else float(exposure_ms)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = np.ascontiguousarray(img[..., :3])
        if (img.shape[1], img.shape[0]) != proj_size:
            img = cv2.resize(img, proj_size, interpolation=cv2.INTER_AREA)
        if self.pattern_dir:
            os.makedirs(self.pattern_dir, exist_ok=True)
            cv2.imwrite(os.path.join(self.pattern_dir, f"{name}_exposed_pattern.png"), img)
        _, _, z_red = self._pos()
        uv = float(ctx.machine_config.optics.uv_z_offset) if ctx.machine_config is not None else 0.0
        status(f"{name}: exposing {exposure_ms:.0f} ms at red focus z {z_red:.1f} {uv:+.1f} um (optics UV offset)")
        if abs(uv) > 1e-6 and ctx.stage.move_absolute({"z": z_red + uv}) is False:
            raise RuntimeError(f"stage refused the UV focus height {z_red + uv:.1f} um")
        try:
            p.set_on(False)
            p.set_image_source(ProjectorImageSource.GENERATED)
            p.set_generated_image(img)  # BGR: the UV colour mode keeps the blue channel
            p.set_color_mode(ColorMode.UV)
            ctx.delay_func(0.5)
            p.set_on(True)
            p.wait_for_display(timeout=2.0)
            t_end = time.time() + exposure_ms / 1000.0
            while time.time() < t_end and not self._aborted():
                ctx.delay_func(min(0.1, max(0.0, t_end - time.time())))
        finally:
            p.set_on(False)
            p.wait_for_display(timeout=1.0)
            p.set_color_mode(ColorMode.RED)
            p.set_generated_image(None)
            ctx.stage.move_absolute({"z": z_red})
        if self._aborted():
            raise RuntimeError("aborted during the exposure")
        self.light_red()


def add_tile_record(context: ExecutionContext, rec: dict, pos: Optional[Tuple[float, float, float]] = None) -> None:
    """Record one tile exposure (see EngineRig.record_tile_exposure); ``pos`` replaces the recorded position."""
    from .layer_markers import _add_exposure_record

    x, y, z = pos if pos is not None else rec["pos"]
    _add_exposure_record(
        context, context.project.chip_progress, (x, y), z, rec["duration_ms"], kind="tile", crop=rec["crop"],
        tile_index=rec["tile_index"],
    )


@dataclass
class CameraMapSession:
    """What the Map + Tiling tab keeps between its steps (map -> placement -> patterning -> finished piece)."""

    rig: Optional[EngineRig] = None
    recorder: Optional[RunRecorder] = None
    map_result: Optional[MapResult] = None
    center_um: Optional[Tuple[float, float]] = None
    placement: Optional[PlacementMap] = None
    images: List[np.ndarray] = field(default_factory=list)
    paths: List[str] = field(default_factory=list)
    last_lines: List[str] = field(default_factory=list)  # the last operation's report, for the tab
    finished: Optional[MapResult] = None
    mapped_um: Optional[Tuple[float, float]] = None
    quick: bool = True

    def rig_for(self, context: ExecutionContext, owner: Operation, report: Callable[[float, str], None]) -> EngineRig:
        if self.rig is None or self.rig.ctx is not context:
            self.rig = EngineRig(context, quick=self.quick)
        self.rig.quick = self.quick
        self.rig.owner = owner
        self.rig.report = report
        return self.rig

    def set_patterns(self, paths: List[str]) -> None:
        self.paths = list(paths)
        self.images = [load_image(q) for q in paths]


def camera_um_per_px(context: ExecutionContext) -> float:
    """The stage calibration's camera pixel size if it has been set (not the 1.0 default), else 0.678."""
    mc = context.machine_config
    px = float(mc.stage_calibration.camera_pixel_size) if mc is not None else 1.0
    return px if abs(px - 1.0) > 1e-9 and px > 0 else DEFAULT_CAM_UM_PER_PX


def engine_sign(context: Optional[ExecutionContext] = None) -> Tuple[int, int]:
    """Stage +x / +y in picture directions (x right, y down), from machine_config.stage_calibration
    .stage_y_up_in_camera: (1, -1) when stage +y moves the view up the chip (the default: up-right = +x, +y).
    Only the starting guess: every map measures the real camera-vs-stage matrix (turn, per-axis scale, sign)."""
    mc = context.machine_config if context is not None else None
    y_up = bool(getattr(mc.stage_calibration, "stage_y_up_in_camera", True)) if mc is not None else True
    sx, sy = (1, -1) if y_up else (1, 1)
    if mc is not None and context.stage is not None and stage_frame(context) == "raw":
        # without the stage calibration the raw axes follow the camera as mounted; a flipped picture
        # (optics.camera_flip_mode, e.g. "vertical" on the stepper) turns them around in the picture
        flip = str(getattr(mc.optics, "camera_flip_mode", "none") or "none").lower()
        if flip in ("vertical", "rotate_180"):
            sy = -sy
        if flip in ("horizontal", "rotate_180"):
            sx = -sx
    return sx, sy


def camera_stage_matrix(
    session: "CameraMapSession", context: ExecutionContext, cam_size: Tuple[int, int]
) -> Tuple[Tuple[float, float, float, float], str]:
    """Photo px per stage um (2x2, row major) and where it comes from: this session's map, the last consistent
    map, else the machine config's camera pixel size with no rotation."""
    mr = session.map_result
    if mr is not None and mr.stage_px is not None and tuple(mr.cfg.cam_size) == tuple(cam_size):
        return tuple(float(v) for v in mr.stage_px), "this session's map"  # type: ignore[return-value]
    stored = stored_stage_px(cam_size, stage_frame(context))
    if stored is not None:
        return stored, "the last consistent camera map"
    s = camera_um_per_px(context)
    sg = engine_sign(context)
    return (sg[0] / s, 0.0, 0.0, sg[1] / s), f"nominal ({s:.3f} um/px, no rotation; map once to measure)"


def measure_stage_px_quick(rig: "EngineRig", step_um: float = 200.0) -> Optional[Tuple[float, float, float, float]]:
    """Camera px per stage um from three photos (here, +x, +y), by phase correlation: no direction or scale is
    assumed.  None on a chip with too little to see (or if the two steps disagree with each other)."""
    x0, y0, _ = rig._pos()

    def photo_at(x: float, y: float) -> np.ndarray:
        rig.move_to(x, y)
        rig.settle(0.3)
        g = cv2.cvtColor(rig.grab(), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 25)  # flatten the illumination

    base = photo_at(x0, y0)
    win = cv2.createHanningWindow((base.shape[1], base.shape[0]), cv2.CV_32F)
    cols = []
    for dx, dy in ((step_um, 0.0), (0.0, step_um)):
        img = photo_at(x0 + dx, y0 + dy)
        (u, v), resp = cv2.phaseCorrelate(img, base, win)  # the view moves by (u, v) px for this stage step
        if resp < 0.05:
            rig.move_to(x0, y0)
            return None
        cols.append((u / step_um, v / step_um))
    rig.move_to(x0, y0)
    m = (cols[0][0], cols[1][0], cols[0][1], cols[1][1])
    sx, sy = math.hypot(cols[0][0], cols[0][1]), math.hypot(cols[1][0], cols[1][1])
    if sx <= 0 or sy <= 0 or not 0.8 < sx / sy < 1.25 or abs(np.linalg.det(np.array(m).reshape(2, 2))) < 1e-9:
        return None
    return m


def px_to_stage_delta(m: Tuple[float, float, float, float], du: float, dv: float) -> Tuple[float, float]:
    d = np.linalg.inv(np.array(m, float).reshape(2, 2)) @ np.array([du, dv], float)
    return (float(d[0]), float(d[1]))


def fill_camera_pixel_size(context: ExecutionContext, result: MapResult) -> Optional[str]:
    """The engine converts camera px to um with stage_calibration.camera_pixel_size (default 1.0, i.e. unset).
    When it is still unset, use what a consistent map measured (in memory; save it in the Machine Config tab)."""
    mc = context.machine_config
    if mc is None or not result.calibration_trusted() or abs(float(mc.stage_calibration.camera_pixel_size) - 1.0) > 1e-9:
        return None
    mc.stage_calibration.camera_pixel_size = float(result.um_per_px())
    return f"camera pixel size was unset: now {result.um_per_px():.4f} um/px from this map (save it in Machine Config)"


def stage_frame(context: ExecutionContext) -> str:
    """Which stage coordinates the moves are in: 'corrected' when the stage calibration is on, else 'raw'.
    A camera-vs-stage matrix measured in one does not hold in the other."""
    cal = context.stage.get_calibration() if context.stage is not None else None
    return "corrected" if cal is not None and getattr(cal, "enabled", True) else "raw"


def stored_stage_px(cam_size: Tuple[int, int], frame: str) -> Optional[Tuple[float, float, float, float]]:
    """The camera-vs-stage matrix a previous consistent map measured (same crop and stage coordinates)."""
    cal = load_calibration()
    if (
        cal.get("stage_px")
        and tuple(cal.get("stage_px_cam_size", ())) == tuple(cam_size)
        and cal.get("stage_px_frame", "raw") == frame
    ):
        return tuple(float(v) for v in cal["stage_px"])  # type: ignore[return-value]
    return None


def map_area_for(rows: int, cols: int, cfg: MapConfig, include_markers: bool = False) -> Tuple[float, float]:
    """Stage area to map for a rows x cols tile pattern (and its two layer markers beside it)."""
    pm = area_for_tiles(rows, cols)
    area = scan_area_um(pm, cfg)
    if not include_markers:
        return area
    from lib.mapping import fov_um

    from .layer_markers import placement_marker_offsets_um

    fov = fov_um(cfg)
    offs = placement_marker_offsets_um(pm) or []
    need_x = max([abs(o[0]) for o in offs] or [0.0]) * 2.0 + fov[0]
    need_y = max([abs(o[1]) for o in offs] or [0.0]) * 2.0 + fov[1]
    return (max(area[0], need_x), max(area[1], need_y))


class _CameraMapOperation(Operation):
    def __init__(self, name: str, session: CameraMapSession):
        super().__init__(name)
        self.session = session
        self._current_sub_op: Optional[Operation] = None

    def abort(self):
        super().abort()
        if self._current_sub_op is not None:
            self._current_sub_op.abort()

    def execute(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        try:
            return self.run(context, report_progress)
        except RuntimeError as e:
            if self.is_aborted:
                return f"{self.name} aborted"
            raise RuntimeError(f"{self.name}: {e}") from e
        finally:
            if self.session.rig is not None:
                self.session.rig.owner = None

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        raise NotImplementedError


class MapAreaOperation(_CameraMapOperation):
    """Map the area a tile_rows x tile_cols pattern needs, around the current stage position."""

    def __init__(
        self, session: CameraMapSession, tile_rows: int, tile_cols: int, settle_s: float = 0.5, include_markers: bool = False,
        label: str = "map", fresh_start: bool = False,
    ):
        super().__init__("Camera Map", session)
        self.tile_rows, self.tile_cols = int(tile_rows), int(tile_cols)
        self.include_markers = bool(include_markers)  # widen the map so the layer markers align to it too
        self.settle_s = float(settle_s)  # after each XY move (chip Z leveling waits 0.5 s; the old UI 2.5 s)
        self.label = label  # run folder name: run_<time>_<label>
        self.fresh_start = bool(fresh_start)  # measure camera vs stage now, even if a previous map stored it

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        s = self.session
        rig = s.rig_for(context, self, report_progress)
        report_progress(0.0, "Lighting the chip in red...")
        rig.light_red()
        x0, y0, _ = rig._pos()
        center = (x0, y0)
        report_progress(0.02, "Focusing on the first photo..." if not (rig.quick and rig.leveled) else "Chip leveled: no autofocus")
        rig.autofocus()
        cam = rig.cam_size()
        frame = stage_frame(context)
        stage_px, stage_px_source = stored_stage_px(cam, frame), "the last consistent map in these stage coordinates"
        if self.fresh_start:
            stage_px = None
        if stage_px is None:
            # nothing measured in these stage coordinates yet (first run, or the stage calibration was switched on or
            # off): measure the directions and scale from two small steps instead of assuming them, so a flipped
            # camera picture or swapped axes cannot send the first steps of the map the wrong way
            report_progress(0.03, "Measuring camera vs stage from two small steps...")
            stage_px = measure_stage_px_quick(rig)
            stage_px_source = "measured now from two small steps" if stage_px is not None else "nominal (could not measure)"
        cfg = MapConfig(
            um_per_px=camera_um_per_px(context),
            cam_size=cam,
            stage_px=stage_px,
            t_settle_s=self.settle_s,
            autofocus=not (rig.quick and rig.leveled),
            sign=engine_sign(context),
        )
        area = map_area_for(self.tile_rows, self.tile_cols, cfg, self.include_markers)
        rig.projector_calibration()  # at the centre, in focus: where the projector puts its frame
        recorder = RunRecorder(label=self.label)
        mc = getattr(context, "machine_config", None)
        cal_file = mc.stage_calibration.calibration_file_path if mc is not None else ""
        recorder.log(f"stage coordinates: {frame} ("
                     + (f"stage calibration on: {cal_file})" if frame == "corrected" else "no stage calibration)"))
        recorder.log(f"starting camera vs stage: {stage_px_source}")
        recorder.log(f"focus: {'chip leveled, no autofocus' if (rig.quick and rig.leveled) else 'autofocus on every photo'}")
        s.recorder, s.center_um, s.map_result, s.placement, s.finished = recorder, center, None, None, None
        s.mapped_um = area
        rig.pattern_dir = os.path.join(recorder.dir, "3_align")
        t0 = time.perf_counter()
        result = map_area(rig, cfg, area, center, sub_progress(report_progress, 0.05, 0.98), lambda: self.is_aborted)
        recorder.add_timing("map", time.perf_counter() - t0, f"{result.captured} photos, {'ok' if result.ok else 'FAILED'}", "machine")
        recorder.save_map(result)
        s.last_lines = result.report() + [f"run folder: {recorder.dir}"]
        print("\n".join(s.last_lines), flush=True)
        if self.is_aborted:
            return "Camera map aborted"
        if not result.ok:
            return f"Camera map failed: {result.message}"
        s.map_result = result
        if result.calibration_trusted():
            save_calibration(stage_px=list(result.stage_px), stage_px_cam_size=list(cam), stage_px_frame=frame)
            note = fill_camera_pixel_size(context, result)
            if note:
                status(note)
                s.last_lines.append(note)
        report_progress(1.0, f"Map done: {result.message}")
        return None


class PatternTilesOperation(_CameraMapOperation):
    """Expose every tile of the placement (closed-loop alignment to the map, features only).

    ``marker_offsets_um``: first expose and record the two layer markers at these offsets from the area centre
    (picture directions, um; first layer only).
    ``finished_piece``: re-map the area afterwards.  Off by default: in red light an exposed but undeveloped
    pattern does not show, so that map only shows the chip as it was (use Map Developed Piece after developing)."""

    def __init__(
        self, session: CameraMapSession, exposure_ms: float, finished_piece: bool = False,
        marker_offsets_um: Optional[List[Tuple[float, float]]] = None, settle_s: float = 0.5, latent=None,
    ):
        super().__init__("Pattern Tiles", session)
        self.exposure_ms = float(exposure_ms)
        self.finished_piece = finished_piece
        self.marker_offsets_um = marker_offsets_um
        self.settle_s = float(settle_s)
        self.latent = latent

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        s = self.session
        if s.map_result is None or s.placement is None or len(s.images) != len(s.placement.tiles):
            return "Map the area and choose the patterns first"
        rig = s.rig_for(context, self, report_progress)
        rig.exposure_ms = self.exposure_ms
        rig.light_red()
        start, marker_lines = 0.0, []
        if self.marker_offsets_um:
            from .layer_markers import expose_markers, positions_from_offsets

            start = 0.15
            positions = positions_from_offsets(rig, s, context, s.center_um, self.marker_offsets_um)
            marker_lines = expose_markers(
                rig, s, context, positions, self.exposure_ms, self.settle_s,
                sub_progress(report_progress, 0.0, start), self.latent,
            )
        end = 0.75 if self.finished_piece else 1.0
        res = pattern_tiles(
            rig, s.map_result, s.placement, s.images, s.map_result.cfg, s.center_um,
            closed_loop=True, use_crosses=False,  # red light does not show the undeveloped crosses
            recorder=s.recorder, progress=sub_progress(report_progress, start, end),
            should_abort=lambda: self.is_aborted,
        )
        done = len(res["exposed"])
        s.last_lines = marker_lines + [f"exposed {done} of {len(s.placement.tiles)} tiles"] + [
            f"  tile {k + 1}: {'aligned' if a.ok else 'NOT aligned'} ({a.message}), driven by {d}"
            for k, (a, d) in enumerate(zip(res["alignments"], res["driven_by"]))
        ]
        if self.is_aborted:
            return "Pattern tiles aborted"
        if self.finished_piece:
            err = _finished_piece(s, rig, sub_progress(report_progress, end, 1.0), lambda: self.is_aborted)
            if err:
                return err
        report_progress(1.0, f"Exposed {done} tiles" + (" and mapped the finished piece" if self.finished_piece else ""))
        return None


class FinishedPieceOperation(_CameraMapOperation):
    """Map the patterned area again with the expected tile outlines drawn in (after developing: before it, red
    light does not show the exposed pattern)."""

    def __init__(self, session: CameraMapSession):
        super().__init__("Map Developed Piece", session)

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        s = self.session
        if s.map_result is None or s.placement is None:
            return "Map the area and place the tiles first"
        rig = s.rig_for(context, self, report_progress)
        rig.light_red()
        s.last_lines = []
        return _finished_piece(s, rig, report_progress, lambda: self.is_aborted)


def _finished_piece(s: CameraMapSession, rig: EngineRig, report, should_abort) -> Optional[str]:
    cfg = s.map_result.cfg
    res = map_finished_piece(rig, cfg, scan_area_um(s.placement, cfg), s.center_um, s.recorder, s.placement, report, should_abort)
    s.finished = res
    s.last_lines = s.last_lines + res.report() + [f"saved in {os.path.join(s.recorder.dir, '4_finished_piece')}"]
    print("\n".join(s.last_lines), flush=True)
    return None if res.ok or should_abort() else f"Finished-piece map failed: {res.message}"


class CalibrationABTestOperation(_CameraMapOperation):
    """A/B test of the stage (XY) calibration, one change at a time, on one chip.

    Run A here without the stage calibration, then run B ``offset_um`` away (corrected stage um) with it.  Each
    run is steps 1-3 of the tab: map, place (the chosen patterns, approved automatically), pattern the tiles with
    the closed-loop alignment.  Everything else is the same in both: the patterns, the exposure, the camera-vs-stage
    start (measured fresh from two small steps in each run) and the focus (autofocus on every photo in both, since
    chip leveling is stored with the stage calibration).  No layer markers.  The two run folders are then compared
    (lib/run_compare.py) and the table saved in map_runs/ab_<time>/."""

    def __init__(
        self, session: CameraMapSession, tile_rows: int, tile_cols: int, exposure_ms: float,
        offset_um: Tuple[float, float] = (4000.0, 0.0), mode: str = "trimmed", settle_s: float = 0.5,
    ):
        super().__init__("Calibration A/B Test", session)
        self.tile_rows, self.tile_cols = int(tile_rows), int(tile_cols)
        self.exposure_ms, self.offset_um = float(exposure_ms), (float(offset_um[0]), float(offset_um[1]))
        self.mode, self.settle_s = mode, float(settle_s)

    def _one_run(self, context: ExecutionContext, report: Callable[[float, str], None], label: str) -> Optional[str]:
        s = self.session
        sub: _CameraMapOperation = MapAreaOperation(s, self.tile_rows, self.tile_cols, self.settle_s, label=label, fresh_start=True)
        self._current_sub_op = sub
        err = sub.run(context, sub_progress(report, 0.0, 0.6))
        if err or self.is_aborted:
            return err or "aborted"
        pm, lines, ok = build_placement(s, self.tile_rows, self.tile_cols, mode=self.mode)
        if not ok:
            return "placement check failed:\n" + "\n".join(lines)
        approve_placement(s, pm)
        sub = PatternTilesOperation(s, self.exposure_ms, finished_piece=False, settle_s=self.settle_s)
        self._current_sub_op = sub
        err = sub.run(context, sub_progress(report, 0.6, 1.0))
        self._current_sub_op = None
        return err or ("aborted" if self.is_aborted else None)

    @staticmethod
    def _reset_focus(rig: "EngineRig") -> None:
        rig.focus_points, rig._focused_once = [], False  # focus heights are in the other stage coordinates

    def run(self, context: ExecutionContext, report_progress: Callable[[float, str], None]) -> Optional[str]:
        from lib.run_compare import markdown, read_run, summary_rows, tile_rows
        from lib.run_folder import RUNS_DIR

        s = self.session
        if not s.images or len(s.images) != self.tile_rows * self.tile_cols:
            return f"Choose {self.tile_rows * self.tile_cols} patterns first (step 2)"
        stage = context.stage
        cal = stage.get_calibration() if stage is not None else None
        if cal is None or not getattr(cal, "enabled", True):
            return "Load the stage (XY) calibration first: run B uses it"
        quick0, s.quick = s.quick, False  # autofocus on every photo in both runs (leveling needs the calibration)
        rig = s.rig_for(context, self, report_progress)
        a_x, a_y, _ = rig._pos()  # corrected stage um
        dirs: List[str] = []
        try:
            # ---- run A: here, without the stage calibration ----
            report_progress(0.0, "Run A: stage calibration off")
            stage.set_calibration(None)
            self._reset_focus(rig)
            rig.deferred_records = []
            try:
                err = self._one_run(context, sub_progress(report_progress, 0.0, 0.48), "ab_A_without_xy_cal")
                if s.recorder is not None:
                    dirs.append(s.recorder.dir)
            finally:
                raw_records, rig.deferred_records = rig.deferred_records or [], None
                stage.set_calibration(cal)  # always back on
                self._reset_focus(rig)
            # run A's tiles go into the chip's history in its (corrected) stage coordinates
            to_corr = getattr(cal, "forward_map_xy", None)
            for rec in raw_records:
                x, y, z = rec["pos"]
                cx, cy = to_corr(x, y) if callable(to_corr) else (x, y)
                add_tile_record(context, rec, (float(cx), float(cy), float(z)))
            if err:
                return f"Run A (without the stage calibration): {err}"
            # ---- run B: offset_um away, with the stage calibration ----
            b = (a_x + self.offset_um[0], a_y + self.offset_um[1])
            report_progress(0.5, f"Run B: stage calibration on, moving to ({b[0]:.0f}, {b[1]:.0f}) um")
            rig.move_to(*b)
            err = self._one_run(context, sub_progress(report_progress, 0.5, 0.98), "ab_B_with_xy_cal")
            if s.recorder is not None and len(dirs) == 1:
                dirs.append(s.recorder.dir)
            if err:
                return f"Run B (with the stage calibration): {err}"
        finally:
            s.quick = quick0
        # ---- compare ----
        runs = [read_run(d) for d in dirs]
        out = os.path.join(RUNS_DIR, "ab_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out, exist_ok=True)
        summary = summary_rows(runs)
        head = [
            "# Stage calibration A/B test",
            "",
            "One change: run A without the stage (XY) calibration, run B with it, on two areas of the same chip "
            f"{self.offset_um[0]:.0f}, {self.offset_um[1]:.0f} um apart. Same patterns, exposure ({self.exposure_ms:.0f} ms), "
            "camera-vs-stage start (measured in each run) and focus (autofocus on every photo).",
            "",
            f"A: {dirs[0]}",
            f"B: {dirs[1]}",
            "",
        ]
        text = "\n".join(head + [markdown(summary), "", markdown(tile_rows(runs)), "",
                                 "Final errors are measured by the camera matching that also corrects the stage; an "
                                 "independent check needs the developed pattern (or the latent vision check)."])
        with open(os.path.join(out, "comparison.md"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        import csv

        with open(os.path.join(out, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(summary)
        s.last_lines = ["Calibration A/B test done (A: without the stage calibration, B: with it)"] + [
            f"  {r[0]}: A {r[1]} | B {r[2]}" for r in summary[1:]
        ] + [f"comparison saved: {out}"]
        print("\n".join(s.last_lines), flush=True)
        report_progress(1.0, "Calibration A/B test done")
        return None


# ---- placement (between the map and the exposure) ----


def build_placement(
    session: CameraMapSession, rows: int, cols: int, mode: str = "trimmed", nudge_um: Tuple[float, float] = (0.0, 0.0)
) -> Tuple[PlacementMap, List[str], bool]:
    """Place the session's patterns (reading order) as a rows x cols pattern centred on the mapped area.

    Returns (placement, report lines, ok): ok is False when neighbouring crosses do not coincide (wrong pattern
    order?) or the placement needs more than was mapped."""
    from lib.placement import build_placement_map, check_seams, measure_cross_geometry, spec_mismatches

    geo = measure_cross_geometry(session.images[0])
    pm = build_placement_map(geo, rows, cols, rows + 1, cols + 1, mode=mode, nudge_um=nudge_um)
    seams = check_seams(session.images, rows, cols, geo)
    lines = pm.report() + [f"nudge: {nudge_um[0]:+.0f} um x, {nudge_um[1]:+.0f} um y", "", "crosses that must coincide:"]
    for sm in seams:
        where = "left|right" if sm["dir"] == "h" else "top|bottom"
        lines.append(
            f"  tile {sm['a'] + 1} / tile {sm['b'] + 1} ({where}): "
            + ("match" if sm["ok"] else f"MISMATCH, {sm['mismatch_px']} px differ - wrong order?")
        )
    notes = spec_mismatches(geo)
    if notes:
        lines += ["cross inputs (CROSS_* in lib/placement.py) differ from this pattern:"] + [f"  {n}" for n in notes]
    ok = all(sm["ok"] for sm in seams)
    mr = session.map_result
    if mr is not None:
        need = scan_area_um(pm, mr.cfg)
        mapped = session.mapped_um
        if mapped is not None and max(need[0] - mapped[0], need[1] - mapped[1]) > 25.0:
            ok = False
            lines.append(f"WARNING: needs {need[0]:.0f} x {need[1]:.0f} um mapped, only {mapped[0]:.0f} x {mapped[1]:.0f} um was")
    if session.center_um is not None:
        lines += ["", "stage targets (um, before closed-loop alignment):"]
        lines += [f"  tile {k + 1}: x {x:9.1f}   y {y:9.1f}" for k, (x, y) in enumerate(pm.stage_targets(session.center_um))]
    return pm, lines, ok


def approve_placement(session: CameraMapSession, pm: PlacementMap) -> None:
    """Keep the placement for the exposure and save its preview into the run folder."""
    session.placement = pm
    if session.recorder is not None:
        session.recorder.save_placement(pm, session.images, session.paths, session.center_um, session.map_result)
