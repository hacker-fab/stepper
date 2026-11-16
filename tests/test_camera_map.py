"""Camera map -> placement -> closed-loop patterning, run on the engine with a simulated chip under the camera.

The simulated camera renders a textured chip at the stage position (slightly turned, the dark edge outside the
projector light included) and follows the projector: dark when it is off, the chip in red, bluish in UV.
"""

import math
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
from lib.mapping import CAMERA_LIT_FRACTION, DEFAULT_CAM_UM_PER_PX
from lib.placement import PROJ_UM_PER_PX, SAMPLE_DIR, SAMPLE_SET
from operations.autofocus import AutofocusOperation
from operations.camera_map import (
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
    def __init__(self, stage, projector, world, res):
        super().__init__(CAM_W, CAM_H)
        self.stage, self.projector, self.world, self.res = stage, projector, world, res
        self.rng = np.random.default_rng(0)
        yy, xx = np.mgrid[0:CAM_H, 0:CAM_W]
        r = np.maximum(np.abs(xx - CAM_W / 2) / (CAM_W / 2), np.abs(yy - CAM_H / 2) / (CAM_H / 2))
        self.light = np.clip((1.0 / CAMERA_LIT_FRACTION - r * 1.0 / CAMERA_LIT_FRACTION) * 8.0, 0.15, 1.0).astype(np.float32)

    def _generate_frame(self):
        x, y, _ = self.stage.get_position()
        a = DEFAULT_CAM_UM_PER_PX / self.res
        th = math.radians(ROT_DEG)
        lin = np.array([[a * math.cos(th), -a * math.sin(th)], [a * math.sin(th), a * math.cos(th)]])
        H, W = self.world.shape
        centre = np.array([W / 2.0 + x / self.res, H / 2.0 - y / self.res])  # stage y up = picture y down
        b = centre - lin @ np.array([CAM_W / 2.0, CAM_H / 2.0])
        g = cv2.warpAffine(self.world, np.hstack([lin, b[:, None]]), (CAM_W, CAM_H),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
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
    """Records every UV exposure: the image and the stage position while the UV light was on."""

    def __init__(self, stage):
        super().__init__(size=(1920, 1080))
        self.stage = stage
        self.uv_on = []

    def set_on(self, on):
        super().set_on(on)
        if on and self.color_mode == ColorMode.UV:
            self.uv_on.append((self.stage.get_position(), self.image_source, None if self.generated_image is None else self.generated_image.copy()))


class FakeLeveling:
    """A chip plane on the stage calibration (what Chip Z Leveling stores): moves follow it."""

    enabled = True
    has_xy_calibration = False

    def get_chip_z_plane(self):
        return (0.0, 0.0, 0.0)

    def corr_to_raw(self, c, z_calib_only=False):
        return {"x": float(c[0]), "y": float(c[1]), "z": float(c[2])}


def proj_to_cam_homography(proj_size=(1920, 1080)):
    """Projector px -> full camera px: the frame centred on the camera, PROJ_UM_PER_PX of the 3840-px pattern."""
    sx = 3840.0 / proj_size[0] * PROJ_UM_PER_PX[0] / DEFAULT_CAM_UM_PER_PX
    sy = 2160.0 / proj_size[1] * PROJ_UM_PER_PX[1] / DEFAULT_CAM_UM_PER_PX
    th = math.radians(-ROT_DEG)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([sx, sy])
    t = np.array([CAM_W / 2.0, CAM_H / 2.0]) - r @ np.array([proj_size[0] / 2.0, proj_size[1] / 2.0])
    return [[r[0, 0], r[0, 1], t[0]], [r[1, 0], r[1, 1], t[1]], [0.0, 0.0, 1.0]]


class CameraMapTest(unittest.TestCase):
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
        self.engine.machine_config.optics.proj_to_cam_matrix = proj_to_cam_homography()
        self.engine.machine_config.optics.uv_z_offset = 12.5
        self.camera.open()
        self.addCleanup(self.camera.close)
        self.addCleanup(self.tmp.cleanup)
        self.session = CameraMapSession()

    def run_op(self, op):
        err = self.engine.operations.run(op)
        self.assertIsNone(err, err)

    def map_2x2(self):
        self.run_op(MapAreaOperation(self.session, 2, 2, settle_s=0.0))
        mr = self.session.map_result
        self.assertIsNotNone(mr)
        self.assertTrue(mr.ok, mr.message)
        return mr

    def test_quick_map_on_a_leveled_chip_runs_no_autofocus(self):
        self.stage.set_calibration(FakeLeveling())
        with mock.patch.object(AutofocusOperation, "execute", side_effect=AssertionError("autofocus ran")):
            mr = self.map_2x2()
        self.assertEqual(mr.captured, 9)  # 2x2 tiles map with 3x3 photos
        self.assertAlmostEqual(mr.um_per_px(), DEFAULT_CAM_UM_PER_PX, delta=0.01)
        # the photos are the lit middle of the frame
        self.assertEqual(mr.cfg.cam_size, (round(CAM_W * CAMERA_LIT_FRACTION), round(CAM_H * CAMERA_LIT_FRACTION)))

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
