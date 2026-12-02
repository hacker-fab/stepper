"""Camera map -> placement -> closed-loop patterning, run on the engine with a simulated chip under the camera.

The simulated camera renders a textured chip at the stage position (slightly turned, the dark edge outside the
projector light included) and follows the projector: dark when it is off, the chip in red, bluish in UV.
"""

import math
import sys
import types
import os
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

import lib.run_folder as run_folder
from camera.camera_module import DummyCamera
from core.engine import StepperEngine
from lib.img import crop_center
from lib.mapping import CAMERA_LIT_FRACTION, DEFAULT_CAM_UM_PER_PX
from lib.placement import PROJ_UM_PER_PX, SAMPLE_DIR, SAMPLE_SET
from operations.autofocus import AutofocusOperation
from operations.layer_markers import (
    ExposeMarkersOperation,
    FindMarkersOperation,
    placement_marker_offsets_um,
)
from operations.camera_map import (
    CalibrationABTestOperation,
    CameraMapSession,
    FinishedPieceOperation,
    MapAreaOperation,
    PatternTilesOperation,
    approve_placement,
    build_placement,
)
from projector import ColorMode, DummyProjector, ProjectorImageSource
from stage_control.dummy_stage import DummyStage

CAM_W, CAM_H = 1920, 1080
ROT_DEG = -2.0


def make_world(w_um=5200.0, h_um=4200.0, res=DEFAULT_CAM_UM_PER_PX, seed=3):
    rng = np.random.default_rng(seed)
    W, H = int(w_um / res), int(h_um / res)
    world = np.full((H, W), 236.0, np.float32)
    world += cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.6) * 7.0
    canvas = np.zeros((H, W), np.uint8)
    for _ in range(160):
        p = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        a, L = rng.uniform(0, math.pi), rng.uniform(300, 2200)
        cv2.line(canvas, p, (int(p[0] + L * math.cos(a)), int(p[1] + L * math.sin(a))), int(rng.integers(30, 90)), 2, cv2.LINE_AA)
    for _ in range(1500):
        cv2.circle(canvas, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(2, 7)), int(rng.integers(30, 90)), -1)
    world -= canvas.astype(np.float32)
    return np.clip(world, 0, 255).astype(np.uint8), res


class ChipCamera(DummyCamera):
    """Renders the chip at the stage position.  ``pose_*``: where the chip sits on the stage (changes when it is
    taken off to develop and put back); ``landing_err``: where the stage really is vs where it was told to go.
    UV exposures go into ``latent`` (invisible in red) until ``develop``."""

    def __init__(self, stage, projector, world, res):
        super().__init__(CAM_W, CAM_H)
        self.stage, self.projector, self.world, self.res = stage, projector, world.copy(), res
        self.latent = np.zeros(world.shape, np.float32)
        self.pose_offset, self.pose_deg, self.landing_err = (0.0, 0.0), 0.0, (0.0, 0.0)
        self.rng = np.random.default_rng(0)
        yy, xx = np.mgrid[0:CAM_H, 0:CAM_W]
        r = np.maximum(np.abs(xx - CAM_W / 2) / (CAM_W / 2), np.abs(yy - CAM_H / 2) / (CAM_H / 2))
        self.light = np.clip((1.0 / CAMERA_LIT_FRACTION - r * 1.0 / CAMERA_LIT_FRACTION) * 8.0, 0.15, 1.0).astype(np.float32)

    # camera px -> world px: world = centre + lin @ (cam - cam_centre)
    def _view(self, stage_xy=None):
        x, y = stage_xy if stage_xy is not None else self.stage.get_position()[:2]
        px, py = x + self.landing_err[0] - self.pose_offset[0], y + self.landing_err[1] - self.pose_offset[1]
        th = math.radians(self.pose_deg)
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        c_um = rot @ np.array([px, -py])  # stage y up = picture y down
        H, W = self.world.shape
        centre = np.array([W / 2.0, H / 2.0]) + c_um / self.res
        a = DEFAULT_CAM_UM_PER_PX / self.res
        tc = math.radians(ROT_DEG + self.pose_deg)
        lin = a * np.array([[math.cos(tc), -math.sin(tc)], [math.sin(tc), math.cos(tc)]])
        return lin, centre

    def stage_for_world_px(self, wpx):
        """Stage position (commanded) at which the camera centre is over world px ``wpx`` (current pose)."""
        H, W = self.world.shape
        th = math.radians(self.pose_deg)
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        p = rot.T @ ((np.array(wpx) - np.array([W / 2.0, H / 2.0])) * self.res)
        return (p[0] + self.pose_offset[0] - self.landing_err[0], -p[1] + self.pose_offset[1] - self.landing_err[1])

    def _render(self, img):
        lin, centre = self._view()
        b = centre - lin @ np.array([CAM_W / 2.0, CAM_H / 2.0])
        return cv2.warpAffine(img, np.hstack([lin, b[:, None]]), (CAM_W, CAM_H),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def proj_to_world(self, q):
        lin, centre = self._view()
        hm = np.array(self.h_proj_to_cam, float)
        cam = hm[:2, :2] @ np.array(q, float) + hm[:2, 2]
        return centre + lin @ (cam - np.array([CAM_W / 2.0, CAM_H / 2.0]))

    def paint(self, proj_img):
        """A UV exposure: the projected image lands on the resist (latent until developed)."""
        g = proj_img if proj_img.ndim == 2 else proj_img[..., 0]  # BGR: the UV mode uses the blue channel
        lin, centre = self._view()
        hm = np.array(self.h_proj_to_cam, float)
        A = lin @ hm[:2, :2]
        b = centre + lin @ (hm[:2, 2] - np.array([CAM_W / 2.0, CAM_H / 2.0]))
        H, W = self.world.shape
        self.latent += cv2.warpAffine(g.astype(np.float32) / 255.0, np.hstack([A, b[:, None]]), (W, H), flags=cv2.INTER_LINEAR)

    def develop(self, polarity=1.0, bias_px=0, strength=70.0):
        m = (self.latent > 0.5).astype(np.uint8)
        if bias_px:
            k = np.ones((2 * abs(bias_px) + 1,) * 2, np.uint8)
            m = cv2.dilate(m, k) if bias_px > 0 else cv2.erode(m, k)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
        self.world = np.clip(self.world.astype(np.float32) + polarity * strength * m, 0, 255).astype(np.uint8)
        self.latent[:] = 0

    def latent_view(self):
        return self._render(self.latent)

    def _generate_frame(self):
        g = self._render(self.world).astype(np.float32)
        p = self.projector
        level = 0.0 if not p.is_on else (1.0 if p.color_mode == ColorMode.RED else 0.6)
        g = g * self.light * level + self.rng.normal(0, 1.5, g.shape) + 4.0
        g = np.clip(g, 0, 255).astype(np.uint8)
        frame = np.dstack([g, g // 2, g // 3]) if (p.is_on and p.color_mode == ColorMode.RED) else np.dstack([g, g, g])
        return frame  # BGR

    def _capture_loop(self):
        import time

        while not self._stop_event.is_set():
            f = self._generate_frame()
            with self._lock:
                self._latest_frame = f
            time.sleep(0.02)


class RecordingProjector(DummyProjector):
    """Records every UV exposure (the image and the stage position) and paints it onto the simulated chip."""

    def __init__(self, stage):
        super().__init__(size=(1920, 1080))
        self.stage = stage
        self.uv_on = []
        self.camera = None
        self.centres_world = []  # where each exposure's frame centre landed on the chip (world px)

    def set_on(self, on):
        super().set_on(on)
        if on and self.color_mode == ColorMode.UV:
            img = None if self.generated_image is None else self.generated_image.copy()
            self.uv_on.append((self.stage.get_position(), self.image_source, img))
            if self.camera is not None and img is not None:
                self.camera.paint(img)
                self.centres_world.append(self.camera.proj_to_world((960.0, 540.0)))


class FakeLatentVision:
    """Stands in for the latent vision model: sees the undeveloped exposure where it really is."""

    def __init__(self, camera):
        self.camera = camera

    def available(self):
        return True

    def mask(self, photo_rgb):
        v = crop_center(self.camera.latent_view(), CAMERA_LIT_FRACTION)
        assert v.shape[:2] == photo_rgb.shape[:2]
        return np.clip(v * 255, 0, 255).astype(np.uint8)


class FakeLeveling:
    """A chip plane on the stage calibration (what Chip Z Leveling stores): moves follow it."""

    enabled = True
    has_xy_calibration = False

    def get_chip_z_plane(self):
        return (0.0, 0.0, 0.0)

    def corr_to_raw(self, c, z_calib_only=False):
        return {"x": float(c[0]), "y": float(c[1]), "z": float(c[2])}


def proj_to_cam_homography(proj_size=(1920, 1080), offset_px=(0.0, 0.0)):
    """Projector px -> full camera px: PROJ_UM_PER_PX of the 3840-px pattern, the frame centre ``offset_px``
    from the camera centre."""
    sx = 3840.0 / proj_size[0] * PROJ_UM_PER_PX[0] / DEFAULT_CAM_UM_PER_PX
    sy = 2160.0 / proj_size[1] * PROJ_UM_PER_PX[1] / DEFAULT_CAM_UM_PER_PX
    th = math.radians(-ROT_DEG)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([sx, sy])
    t = np.array([CAM_W / 2.0 + offset_px[0], CAM_H / 2.0 + offset_px[1]]) - r @ np.array([proj_size[0] / 2.0, proj_size[1] / 2.0])
    return [[r[0, 0], r[0, 1], t[0]], [r[1, 0], r[1, 1], t[1]], [0.0, 0.0, 1.0]]


class SimRigCase(unittest.TestCase):
    PROJ_OFFSET_PX = (0.0, 0.0)

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        cls.world, cls.res = make_world()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patches = [
            mock.patch.object(run_folder, "RUNS_DIR", self.tmp.name),
            mock.patch.object(run_folder, "CALIBRATION_FILE", os.path.join(self.tmp.name, "calibration.json")),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.stage = DummyStage(delay=0.0)
        self.projector = RecordingProjector(self.stage)
        self.camera = ChipCamera(self.stage, self.projector, self.world, self.res)
        self.engine = StepperEngine(stage=self.stage, projector=self.projector, camera=self.camera)
        self.engine.machine_config.optics.proj_to_cam_matrix = proj_to_cam_homography(offset_px=self.PROJ_OFFSET_PX)
        self.camera.h_proj_to_cam = proj_to_cam_homography(offset_px=self.PROJ_OFFSET_PX)
        self.projector.camera = self.camera
        self.engine.machine_config.optics.uv_z_offset = 12.5
        self.camera.open()
        self.addCleanup(self.camera.close)
        self.addCleanup(self.tmp.cleanup)
        self.session = CameraMapSession()

    def run_op(self, op):
        err = self.engine.operations.run(op)
        self.assertIsNone(err, err)

    def map_2x2(self, include_markers=False):
        self.run_op(MapAreaOperation(self.session, 2, 2, settle_s=0.0, include_markers=include_markers))
        mr = self.session.map_result
        self.assertIsNotNone(mr)
        self.assertTrue(mr.ok, mr.message)
        return mr


class CameraMapTest(SimRigCase):
    def test_quick_map_on_a_leveled_chip_runs_no_autofocus(self):
        self.stage.set_calibration(FakeLeveling())
        with mock.patch.object(AutofocusOperation, "execute", side_effect=AssertionError("autofocus ran")):
            mr = self.map_2x2()
        self.assertEqual(mr.captured, 9)  # 2x2 tiles map with 3x3 photos
        self.assertAlmostEqual(mr.um_per_px(), DEFAULT_CAM_UM_PER_PX, delta=0.01)
        # the photos are the lit middle of the frame
        self.assertEqual(mr.cfg.cam_size, (round(CAM_W * CAMERA_LIT_FRACTION), round(CAM_H * CAMERA_LIT_FRACTION)))

    def test_map_measures_the_axes_when_the_picture_is_flipped(self):
        """No camera-vs-stage stored yet and the camera picture flipped vertically (as on the stepper in Toby's GUI,
        where stage +y then moves the picture the other way than the config says): the map measures the directions
        first instead of assuming them, so every overlap still matches."""
        self.stage.set_calibration(FakeLeveling())
        self.camera.set_flip_mode("vertical")
        self.engine.machine_config.optics.camera_flip_mode = "vertical"
        mr = self.map_2x2()
        self.assertFalse([p for p in mr.pairs if p.estimated], mr.message)
        self.assertGreater(mr.stage_px[3], 0)  # stage +y now moves the picture down: measured, not assumed
        with open(os.path.join(self.session.recorder.dir, "run_log.txt"), encoding="utf-8") as f:
            log = f.read()
        self.assertIn("starting camera vs stage: measured now from two small steps", log)
        self.assertIn("stage coordinates: corrected", log)

    def test_unleveled_chip_focuses_fully_once_then_fine(self):
        calls = []

        def fake_execute(op, context, report):
            calls.append(len(op.stages))
            op.best_red_z = context.stage.get_position()[2]
            return None

        with mock.patch.object(AutofocusOperation, "execute", fake_execute):
            self.map_2x2()
        self.assertEqual(calls[0], 2)  # coarse 2x2 + fine 4x4 once, at the centre
        self.assertTrue(all(n == 1 for n in calls[1:]), calls)  # fine stage only at each photo
        self.assertEqual(len(calls), 1 + 9)

    def test_compare_runs_reads_this_tabs_run_folder(self):
        """tools/compare_runs.py (A/B tests between runs) must read what this tab writes."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
        import compare_runs

        self.stage.set_calibration(FakeLeveling())
        self.map_2x2()
        self.session.set_patterns([os.path.join(SAMPLE_DIR, f) for f in SAMPLE_SET])
        pm, lines, ok = build_placement(self.session, 2, 2)
        self.assertTrue(ok, "\n".join(lines))
        approve_placement(self.session, pm)
        self.run_op(PatternTilesOperation(self.session, exposure_ms=20))
        run = compare_runs.read_run(self.session.recorder.dir)
        self.assertIn("corrected", run.mode)
        self.assertEqual(run.map_photos, 9)
        self.assertEqual(len(run.tiles), 4)
        self.assertTrue(all(t.errors and t.aligned for t in run.tiles))
        table = compare_runs.markdown(compare_runs.summary_rows([run]))
        self.assertIn("First-photo error", table)

    def test_pattern_tiles_exposes_every_tile_in_uv_at_the_offset(self):
        self.stage.set_calibration(FakeLeveling())
        self.map_2x2()
        self.session.set_patterns([os.path.join(SAMPLE_DIR, f) for f in SAMPLE_SET])
        pm, lines, ok = build_placement(self.session, 2, 2)
        self.assertTrue(ok, "\n".join(lines))
        approve_placement(self.session, pm)
        z_red = self.stage.get_position()[2]
        self.run_op(PatternTilesOperation(self.session, exposure_ms=20, finished_piece=True))
        self.assertEqual(len(self.projector.uv_on), 4)
        for (pos, source, img) in self.projector.uv_on:
            self.assertAlmostEqual(pos[2], z_red + 12.5, places=3)  # red focus + optics UV offset
            self.assertEqual(source, ProjectorImageSource.GENERATED)
            self.assertEqual(img.shape[:2], (1080, 1920))
            self.assertGreater(int(img.max()), 0)
        # back to red focus, red light, nothing generated left on the projector
        self.assertAlmostEqual(self.stage.get_position()[2], z_red, places=3)
        self.assertEqual(self.projector.color_mode, ColorMode.RED)
        self.assertIsNotNone(self.session.finished)
        self.assertTrue(os.path.exists(os.path.join(self.session.recorder.dir, "3_align", "tile1_exposed_pattern.png")))
        # every tile lands where the placement wants it (the stage is exact here, so closed loop changes little)
        targets = pm.stage_targets(self.session.center_um)
        for (pos, _, _), t in zip(self.projector.uv_on, targets):
            self.assertLess(math.hypot(pos[0] - t[0], pos[1] - t[1]), 400.0)

    def test_abort_stops_the_map(self):
        self.stage.set_calibration(FakeLeveling())
        op = MapAreaOperation(self.session, 2, 2, settle_s=0.0)
        threading.Timer(0.3, op.abort).start()
        err = self.engine.operations.run(op)
        self.assertIsNotNone(err)
        self.assertIsNone(self.session.map_result)

    def test_finished_piece_needs_a_placement(self):
        err = self.engine.operations.run(FinishedPieceOperation(self.session))
        self.assertIn("first", err)


class ChipHistoryTest(SimRigCase):
    """Exposed tiles and layer markers in the chip's exposure history, for the stage map."""

    def test_record_kind_is_saved(self):
        from core.chip_project import ExposureRecord

        rec = ExposureRecord(coords=(1.0, 2.0, 3.0), kind="tile", tile_index=2)
        back = ExposureRecord.from_disk(rec.to_disk())
        self.assertEqual((back.kind, back.tile_index), ("tile", 2))
        self.assertIsNone(ExposureRecord.from_disk(ExposureRecord(coords=(0.0, 0.0, 0.0)).to_disk()).kind)

    def test_exposed_tiles_are_recorded_with_their_lit_footprints(self):
        self.stage.set_calibration(FakeLeveling())
        self.map_2x2()
        self.session.set_patterns([os.path.join(SAMPLE_DIR, f) for f in SAMPLE_SET])
        pm, lines, ok = build_placement(self.session, 2, 2)
        self.assertTrue(ok, "\n".join(lines))
        approve_placement(self.session, pm)
        self.run_op(PatternTilesOperation(self.session, exposure_ms=20))
        tiles = {r.tile_index: r for r in self.engine.project.chip_progress.exposure_history if r.kind == "tile"}
        self.assertEqual(sorted(tiles), [1, 2, 3, 4])

        def box(r):
            xs, ys = [p[0] for p in r.footprint_chip_corners], [p[1] for p in r.footprint_chip_corners]
            return min(xs), min(ys), max(xs), max(ys)

        def gap(a, b):  # how far apart two footprints are (<= 0: they touch or overlap)
            a, b = box(a), box(b)
            return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])

        for a, b in ((1, 2), (3, 4), (1, 3), (2, 4)):  # neighbours: left|right, top|bottom
            self.assertLessEqual(gap(tiles[a], tiles[b]), 1.0, f"tiles {a} and {b} do not meet")
        self.assertGreater(gap(tiles[1], tiles[4]), -500.0)  # but they are not all on top of each other


class MarkerPlacementTest(unittest.TestCase):
    def test_only_markers_inside_the_map_are_aligned_to_it(self):
        from operations.layer_markers import _inside_map

        s = CameraMapSession()
        s.center_um, s.mapped_um = (100.0, -50.0), (2500.0, 1400.0)
        self.assertTrue(_inside_map(s, (100.0 + 1200.0, -50.0 - 600.0)))  # beside the tiles, in a widened map
        self.assertFalse(_inside_map(s, (100.0 - 3000.0, -50.0 - 1000.0)))  # far apart (Toby style): open loop
        s.mapped_um = None
        self.assertFalse(_inside_map(s, (100.0, -50.0)))


class CalibrationABTest(SimRigCase):
    def test_runs_without_then_with_the_calibration_and_compares(self):
        cal = FakeLeveling()
        self.stage.set_calibration(cal)
        self.stage.move_absolute({"x": -1300.0, "y": -700.0})
        self.session.set_patterns([os.path.join(SAMPLE_DIR, f) for f in SAMPLE_SET])
        self.run_op(CalibrationABTestOperation(self.session, 2, 2, exposure_ms=20, offset_um=(2600.0, 1400.0), settle_s=0.0))
        self.assertIs(self.stage.get_calibration(), cal)  # back on afterwards
        self.assertTrue(self.session.quick)
        runs = sorted(d for d in os.listdir(self.tmp.name) if d.startswith("run_"))
        self.assertEqual([r.split("_", 3)[-1] for r in runs], ["ab_A_without_xy_cal", "ab_B_with_xy_cal"])
        with open(os.path.join(self.tmp.name, runs[0], "run_log.txt"), encoding="utf-8") as f:
            log_a = f.read()
        self.assertIn("stage coordinates: raw (no stage calibration)", log_a)
        self.assertIn("focus: autofocus on every photo", log_a)
        with open(os.path.join(self.tmp.name, runs[1], "run_log.txt"), encoding="utf-8") as f:
            self.assertIn("stage coordinates: corrected", f.read())
        ab = [d for d in os.listdir(self.tmp.name) if d.startswith("ab_")]
        self.assertEqual(len(ab), 1)
        with open(os.path.join(self.tmp.name, ab[0], "comparison.md"), encoding="utf-8") as f:
            table = f.read()
        self.assertIn("First-photo error", table)
        self.assertIn("no stage calibration", table)
        tiles = [r for r in self.engine.project.chip_progress.exposure_history if r.kind == "tile"]
        self.assertEqual(len(tiles), 8)
        self.assertGreater(min(r.coords[0] for r in tiles[4:]), max(r.coords[0] for r in tiles[:4]))  # two areas

    def test_flipped_picture_without_calibration_turns_the_starting_guess(self):
        from operations.camera_map import ExecutionContext, engine_sign  # noqa: F401

        self.engine.machine_config.optics.camera_flip_mode = "vertical"
        ctx = self.engine.operations.context
        self.assertEqual(engine_sign(ctx), (1, 1))  # no calibration: raw axes, picture flipped
        self.stage.set_calibration(FakeLeveling())
        self.assertEqual(engine_sign(ctx), (1, -1))  # calibrated: corrected +y is the view up


class LayerMarkerTest(SimRigCase):
    """Markers exposed with the first layer, developed, the chip put back elsewhere, markers found again."""

    PROJ_OFFSET_PX = (40.0, -25.0)  # the projector is not centred on the camera

    def truth(self, i):
        return self.camera.stage_for_world_px(self.projector.centres_world[i])

    def assertNear(self, a, b, tol, what):
        d = math.hypot(a[0] - b[0], a[1] - b[1])
        self.assertLess(d, tol, f"{what}: {a} vs {b} ({d:.2f} um)")

    def test_markers_with_the_tiles_then_found_on_the_next_layer(self):
        self.stage.set_calibration(FakeLeveling())
        self.map_2x2(include_markers=True)
        self.assertGreater(self.session.map_result.captured, 9)  # wider than the tiles alone need
        self.session.set_patterns([os.path.join(SAMPLE_DIR, f) for f in SAMPLE_SET])
        pm, _, _ = build_placement(self.session, 2, 2)
        approve_placement(self.session, pm)
        offsets = placement_marker_offsets_um(self.session)
        self.camera.landing_err = (4.0, -3.0)  # from here on the stage stops a little off (backlash)
        self.run_op(PatternTilesOperation(self.session, exposure_ms=20, marker_offsets_um=offsets, settle_s=0.0))
        self.assertEqual(len(self.projector.uv_on), 2 + 4)
        self.assertTrue(all("aligned to the camera map" in line for line in self.session.last_lines if line.startswith("marker ")))
        self.camera.landing_err = (0.0, 0.0)  # (the truth below is in the map's stage frame)
        cp = self.engine.project.chip_progress
        m1, m2, tile1 = self.truth(0), self.truth(1), self.truth(2)
        self.assertNear(cp.marker1_chip, m1, 1.0, "marker 1 record")
        self.assertNear(cp.marker2_chip, m2, 1.0, "marker 2 record")
        # the markers stay clear of the tiles: their spacing is wider than the 2x2 block
        self.assertGreater(math.hypot(m2[0] - m1[0], m2[1] - m1[1]), 2000.0)

        self.camera.develop(polarity=+1.0, bias_px=2)  # developed resist comes out lighter, a little grown
        self.camera.pose_offset, self.camera.pose_deg = (110.0, -70.0), 0.5  # put back elsewhere, turned
        self.run_op(FindMarkersOperation(CameraMapSession(), start_here=False, search_um=800.0, settle_s=0.0))
        self.assertNear(cp.marker1_corr, self.truth(0), 1.5, "marker 1 found")
        self.assertNear(cp.marker2_corr, self.truth(1), 1.5, "marker 2 found")
        self.assertAlmostEqual(abs(cp.get_rotation_deg()), 0.5, delta=0.05)
        # the engine's layer exposure goes through chip_to_corr: tile 1 of layer 1 maps onto itself
        self.assertNear(cp.chip_to_corr(tile1), self.truth(2), 2.0, "layer-1 tile 1 on the next layer")

    def test_markers_alone_measure_the_camera_and_check_the_landing(self):
        self.stage.set_calibration(FakeLeveling())
        # the machine's projector-camera calibration is a little off for UV (it was measured in red)
        self.engine.machine_config.optics.proj_to_cam_matrix = proj_to_cam_homography(offset_px=(48.0, -31.0))
        latent = FakeLatentVision(self.camera)
        self.run_op(ExposeMarkersOperation(self.session, [(-1200.0, -300.0), (1200.0, 300.0)], 20, 0.0, latent))
        cp = self.engine.project.chip_progress
        # recorded where the markers really landed (seen before developing), not where the calibration said
        self.assertNear(cp.marker1_chip, self.truth(0), 1.0, "marker 1 record")
        self.assertNear(cp.marker2_chip, self.truth(1), 1.0, "marker 2 record")
        self.assertTrue(any("latent vision" in line for line in self.session.last_lines), self.session.last_lines)

        self.camera.develop(polarity=-1.0, bias_px=-1)  # darker this time, a little shrunk
        self.camera.pose_offset = (520.0, 380.0)  # far enough that marker 1 is out of the first photo
        session2 = CameraMapSession()
        self.run_op(FindMarkersOperation(session2, start_here=False, search_um=800.0, settle_s=0.0))
        self.assertTrue(any("search map" in line for line in session2.last_lines), session2.last_lines)
        self.assertNear(cp.marker1_corr, self.truth(0), 1.5, "marker 1 found")
        self.assertNear(cp.marker2_corr, self.truth(1), 1.5, "marker 2 found")

    def test_engine_marker_record_uses_picture_up_as_plus_y(self):
        """The engine's own Expose Marker & Record converts the projector-centre offset with
        core.coordinate_system: with stage_y_up_in_camera (the default) it lands where the marker really is."""
        from core import coordinate_system
        from operations.chip_z_leveling import ExposeMarkerAndRecordOperation

        self.assertTrue(self.engine.machine_config.stage_calibration.stage_y_up_in_camera)
        self.assertEqual(coordinate_system.CAMERA_V_TO_STAGE_Y, -1.0)
        self.engine.machine_config.stage_calibration.camera_pixel_size = DEFAULT_CAM_UM_PER_PX
        with mock.patch.object(AutofocusOperation, "execute", return_value=None):
            self.run_op(ExposeMarkerAndRecordOperation(idx=1, exposure_time=20))
        cp = self.engine.project.chip_progress
        # the engine ignores the camera's small turn (ROT_DEG), so allow ~1 um for the 47 px offset
        self.assertNear(cp.marker1_chip, self.truth(0), 2.0, "engine marker record")
        # a crosshair 100 px above the centre is +y
        self.camera._primary_crosshair = (0.5, 0.5 - 100.0 / CAM_H)
        dx, dy = self.camera.get_primary_crosshair_offset_um(DEFAULT_CAM_UM_PER_PX)
        self.assertAlmostEqual(dy, 100.0 * DEFAULT_CAM_UM_PER_PX, places=6)

    def test_a_wrong_marker_spacing_changes_nothing(self):
        self.stage.set_calibration(FakeLeveling())
        self.run_op(ExposeMarkersOperation(self.session, [(-1200.0, -300.0), (1200.0, 300.0)], 20, 0.0))
        cp = self.engine.project.chip_progress
        cp.marker2_chip = (cp.marker2_chip[0] + 30.0, cp.marker2_chip[1])  # a bad record
        cp.marker2_corr = cp.marker2_chip
        before = (cp.marker1_corr, cp.marker2_corr)
        self.camera.develop()
        with self.assertRaises(RuntimeError):
            self.engine.operations.run(FindMarkersOperation(CameraMapSession(), search_um=600.0, settle_s=0.0))
        self.assertEqual((cp.marker1_corr, cp.marker2_corr), before)


class MapTilingTabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])

    def test_tab_is_in_the_machine_control_dock(self):
        from camera.camera_module import DummyCamera as Cam
        from ui.bridge import QtEngineBridge
        from ui.widgets.machine_control_panel.machine_control_panel_widget import MachineControlPanelWidget

        engine = StepperEngine(stage=DummyStage(delay=0.0), projector=DummyProjector(), camera=Cam())
        bridge = QtEngineBridge(engine)
        panel = MachineControlPanelWidget(engine, bridge)
        self.addCleanup(self.app.processEvents)
        self.addCleanup(panel.deleteLater)
        names = [panel.tabs.tabText(i) for i in range(panel.tabs.count())]
        self.assertIn("Map + Tiling", names)
        tab = panel.map_tab
        self.assertTrue(tab.btn_map.isEnabled())
        self.assertFalse(tab.btn_expose.isEnabled())  # nothing mapped / approved yet
        self.assertIn("not leveled", tab.lbl_level.text())
        tab._on_samples_clicked()
        self.assertFalse(tab.btn_approve.isEnabled())  # patterns chosen, but no map yet
        panel._update_lock_state()


if __name__ == "__main__":
    unittest.main()


class StageAxesTest(unittest.TestCase):
    """+y moves the chip down (the view pans up the chip), +x pans the view right, on every path."""

    def setUp(self):
        from core import coordinate_system

        coordinate_system.set_stage_y_up(True)
        self.addCleanup(coordinate_system.set_stage_y_up, True)

    def make_omm(self):
        import stage_control.omm_stage as omm_mod

        class FakeOMM:
            def __init__(self, *a):
                self.pos = [0.0, 0.0, 0.0]  # motor mm

            def move_to(self, x, y, z, f, blocking=True):
                self.pos = [x, y, z]
                return True

            def wait_for_stop(self):
                pass

            def read_current_position(self):
                return tuple(self.pos)

        with mock.patch.object(omm_mod, "OpenMicroStageInterface", FakeOMM):
            return omm_mod.OMMStage(-1.0)

    def test_omm_axes_follow_the_camera(self):
        st = self.make_omm()
        st.move_absolute({"x": 0.0, "y": 100.0, "z": 0.0})
        # the OMM's motor +X moves the view down and +Y moves it left (old UI): view up = motor -X
        self.assertAlmostEqual(st.omm.pos[0], -0.100)
        self.assertAlmostEqual(st.omm.pos[1], 0.0)
        st.move_absolute({"x": 250.0, "y": 100.0})
        self.assertAlmostEqual(st.omm.pos[1], -0.250)  # view right = motor -Y
        x, y, _ = st.get_raw_position()
        self.assertAlmostEqual(x, 250.0)
        self.assertAlmostEqual(y, 100.0)
        st.move_relative({"y": -40.0})
        self.assertAlmostEqual(st.get_raw_position()[1], 60.0)

    def legacy_calibration(self):
        """A calibration measured on the motor axes: a slightly distorted 3 x 4 grid and a camera matrix."""
        from stage_control.calibration import StageCalibration, StageCalibrationPoint

        pts = []
        for r in range(3):
            for c in range(4):
                raw = (-1500.0 + 1000.0 * c, -1000.0 + 1000.0 * r)
                corr = (raw[0] + 3.0 * math.sin(raw[1] / 900.0), raw[1] + 0.002 * raw[0] + 2.0)
                pts.append(StageCalibrationPoint((r, c), r * 4 + c, raw, corr, 10.0 + 0.01 * raw[0] - 0.02 * raw[1]))
        # camera um (picture down = +y) -> motor um: the motor axes are swapped and reversed vs the camera
        cam_to_motor = [[0.0, 1.0], [-1.0, 0.0]]
        return StageCalibration((3, 4), pts, stage_type="OMMStage", cam_to_stage_matrix=cam_to_motor,
                                additional_rotation_deg=0.3, additional_skew=0.031,
                                additional_scale_x=1.01, additional_scale_y=0.99)

    def test_a_motor_axes_calibration_is_converted_when_applied(self):
        old = self.legacy_calibration()
        new = self.legacy_calibration()
        st = self.make_omm()
        st.set_calibration(new)
        self.assertTrue(new.converted_from_legacy)
        self.assertEqual(new.raw_axes, st.raw_axes)
        a = np.array([[0.0, -1.0], [-1.0, 0.0]])
        for motor in [(-1200.0, -700.0), (300.0, 250.0), (1400.0, 900.0), (0.0, 0.0)]:
            cam_aligned = tuple(a @ np.array(motor))
            # the same physical place has the same corrected (camera-frame) coordinates
            np.testing.assert_allclose(new.forward_map_xy(*cam_aligned), old.forward_map_xy(*motor), atol=1e-6)
            self.assertAlmostEqual(new.get_base_z_offset_raw(*cam_aligned), old.get_base_z_offset_raw(*motor), places=6)
            corr = old.forward_map_xy(*motor)
            np.testing.assert_allclose(new.inverse_map_xy(*corr), cam_aligned, atol=1e-3)
        # applied once: a second stage does not convert it again, and the file keeps the axes
        st2 = self.make_omm()
        st2.set_calibration(new)
        path = os.path.join(tempfile.mkdtemp(), "cal.json")
        new.save_to_json(path)
        from stage_control.calibration import StageCalibration

        again = StageCalibration.load_from_json(path)
        self.assertEqual(again.raw_axes, st.raw_axes)
        st2.set_calibration(again)
        self.assertFalse(again.converted_from_legacy)

    def motor_positions(self, stage, targets):
        cal = stage.get_calibration()
        return np.array([stage._to_motor_xy(*cal.inverse_map_xy(*t)) for t in targets])

    def test_config_extras_are_converted_once(self):
        """The machine config's extra rotation / skew / scale for a motor-axes calibration file: loading converts
        them with the file, and a config saved afterwards (extras now for the camera axes, file still on the motor
        axes) must give the same moves, not convert them a second time."""
        from core.engine import StepperEngine
        from core.machine_config import MachineConfig

        path = os.path.join(tempfile.mkdtemp(), "cal.json")
        self.legacy_calibration().save_to_json(path)
        targets = [(-1000.0, -600.0), (200.0, 300.0), (1300.0, 800.0)]

        # what the motor axes did before any conversion (the extras as set on the motor-axes calibration)
        motor_stage = self.make_omm()
        motor_stage.camera_aligned, motor_stage.raw_axes = False, ""
        motor_stage.set_calibration(self.legacy_calibration())
        expected = self.motor_positions(motor_stage, targets)

        mc = MachineConfig()
        mc.stage_calibration.calibration_file_path = path
        sc = mc.stage_calibration
        sc.additional_stage_rotation_deg, sc.additional_stage_skew = 0.3, 0.031
        sc.additional_stage_scale_x, sc.additional_stage_scale_y = 1.01, 0.99
        for _ in range(2):  # first load converts; the second loads the stored (camera-axes) extras again
            st = self.make_omm()
            fake = types.SimpleNamespace(machine_config=mc, stage=st,
                                         _apply_calibration_extras=StepperEngine._apply_calibration_extras,
                                         _store_calibration_extras=StepperEngine._store_calibration_extras)
            StepperEngine._init_stage_calibration(fake)
            self.assertEqual(sc.additional_axes, st.raw_axes)
            np.testing.assert_allclose(self.motor_positions(st, targets), expected, atol=1e-3)

    def test_corrected_plus_y_moves_the_view_up(self):
        """With an XY calibration the corrected frame is the camera's: corrected +y must still be view up."""
        from stage_control.calibration import StageCalibration, StageCalibrationPoint

        pts = [StageCalibrationPoint((r, c), r * 2 + c, (1000.0 * c, 1000.0 * r), (1000.0 * c, 1000.0 * r), 0.0)
               for r in range(2) for c in range(2)]
        # camera-aligned stage: camera um with picture down = +y -> stage um with view up = +y
        cal = StageCalibration((2, 2), pts, cam_to_stage_matrix=[[1.0, 0.0], [0.0, -1.0]], raw_axes="x")
        np.testing.assert_allclose(cal.forward_map_xy(300.0, 700.0), (300.0, 700.0), atol=1e-6)
        np.testing.assert_allclose(cal.inverse_map_xy(300.0, 700.0), (300.0, 700.0), atol=1e-3)
