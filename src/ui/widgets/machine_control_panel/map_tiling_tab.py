import os
from typing import List

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.engine import StepperEngine
from lib.img import exposure_mask
from lib.mapping import CAMERA_LIT_FRACTION, CAMERA_SIZE_PX, MapConfig, background_from_map, scan_area_um, scan_summary
from lib.placement import SAMPLE_DIR, SAMPLE_SET, area_for_tiles, render_placement
from operations.camera_map import (
    CameraMapSession,
    FinishedPieceOperation,
    MapAreaOperation,
    PatternTilesOperation,
    approve_placement,
    build_placement,
)
from ui.bridge import QtEngineBridge

PREVIEW_W = 360


def _pixmap(rgb: np.ndarray, width: int = PREVIEW_W) -> QPixmap:
    if rgb.ndim == 2:  # the stitched camera map is grey
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    h, w = rgb.shape[:2]
    scale = width / float(w)
    small = cv2.resize(rgb, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    small = np.ascontiguousarray(small)
    img = QImage(small.data, small.shape[1], small.shape[0], small.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(img.copy())


class MapTilingTabWidget(QScrollArea):
    """Tab 7: camera map -> tile placement -> closed-loop patterning -> finished-piece map.

    Quick path: level the chip once (Manual Control -> Chip Z Leveling); every move then follows the chip's
    focal plane, so neither the map photos nor the tiles autofocus."""

    OP_NAMES = ("Camera Map", "Pattern Tiles", "Map Finished Piece")

    def __init__(self, engine: StepperEngine, bridge: QtEngineBridge, parent: QWidget = None):
        super().__init__(parent)
        self.engine = engine
        self.bridge = bridge
        self.session = CameraMapSession()
        self._nudge = [0.0, 0.0]
        self._placement_ok = False
        self._pending = None  # the placement shown, approved with the button

        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)

        # ---- 1. map ----
        box_map = QGroupBox("1. Map the area")
        g = QGridLayout(box_map)
        g.addWidget(QLabel("Tiles (rows x cols):"), 0, 0)
        self.spin_rows, self.spin_cols = QSpinBox(), QSpinBox()
        for sp in (self.spin_rows, self.spin_cols):
            sp.setRange(1, 6)
            sp.setValue(2)
            sp.valueChanged.connect(self._refresh_map_info)
        row = QHBoxLayout()
        row.addWidget(self.spin_rows)
        row.addWidget(QLabel("x"))
        row.addWidget(self.spin_cols)
        g.addLayout(row, 0, 1)
        self.chk_quick = QCheckBox("Quick: no autofocus when the chip is leveled")
        self.chk_quick.setChecked(True)
        self.chk_quick.toggled.connect(self._refresh_map_info)
        g.addWidget(self.chk_quick, 1, 0, 1, 2)
        g.addWidget(QLabel("Settle after each move:"), 2, 0)
        self.spin_settle = QDoubleSpinBox()
        self.spin_settle.setRange(0.0, 5.0)
        self.spin_settle.setSingleStep(0.1)
        self.spin_settle.setValue(0.5)
        self.spin_settle.setSuffix(" s")
        self.spin_settle.valueChanged.connect(self._refresh_map_info)
        g.addWidget(self.spin_settle, 2, 1)
        self.lbl_level = QLabel()
        self.lbl_level.setWordWrap(True)
        g.addWidget(self.lbl_level, 3, 0, 1, 2)
        self.lbl_map_info = QLabel()
        self.lbl_map_info.setWordWrap(True)
        g.addWidget(self.lbl_map_info, 4, 0, 1, 2)
        self.btn_map = QPushButton("Map Area (around the current position)")
        self.btn_map.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_map.clicked.connect(self._on_map_clicked)
        g.addWidget(self.btn_map, 5, 0, 1, 2)
        self.lbl_map_preview = QLabel()
        self.lbl_map_preview.setAlignment(Qt.AlignCenter)
        g.addWidget(self.lbl_map_preview, 6, 0, 1, 2)
        lay.addWidget(box_map)

        # ---- 2. patterns + placement ----
        box_pl = QGroupBox("2. Patterns and placement")
        g2 = QGridLayout(box_pl)
        self.btn_choose = QPushButton("Choose Patterns...")
        self.btn_choose.clicked.connect(self._on_choose_clicked)
        self.btn_samples = QPushButton("Use Sample Patterns")
        self.btn_samples.clicked.connect(self._on_samples_clicked)
        g2.addWidget(self.btn_choose, 0, 0)
        g2.addWidget(self.btn_samples, 0, 1)
        self.lbl_patterns = QLabel("No patterns (reading order: left to right, top to bottom)")
        self.lbl_patterns.setWordWrap(True)
        g2.addWidget(self.lbl_patterns, 1, 0, 1, 2)
        g2.addWidget(QLabel("Exposure mode:"), 2, 0)
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Split at the crosses (footprints)", "trimmed")
        self.combo_mode.addItem("Whole frames at half-frame offset", "whole")
        self.combo_mode.currentIndexChanged.connect(self._refresh_placement)
        g2.addWidget(self.combo_mode, 2, 1)
        self.chk_bg = QCheckBox("Show camera map underneath")
        self.chk_bg.toggled.connect(self._refresh_placement)
        g2.addWidget(self.chk_bg, 3, 0, 1, 2)
        nudge = QHBoxLayout()
        nudge.addWidget(QLabel("Nudge:"))
        self.spin_step = QDoubleSpinBox()
        self.spin_step.setRange(1.0, 500.0)
        self.spin_step.setValue(10.0)
        self.spin_step.setSuffix(" µm")
        nudge.addWidget(self.spin_step)
        self.nudge_buttons: List[QPushButton] = []
        for text, dx, dy in (("←", -1, 0), ("→", 1, 0), ("↑", 0, -1), ("↓", 0, 1), ("0", 0, 0)):
            b = QPushButton(text)
            b.setFixedWidth(28)
            b.clicked.connect(lambda _=False, dx=dx, dy=dy: self._on_nudge(dx, dy))
            nudge.addWidget(b)
            self.nudge_buttons.append(b)
        g2.addLayout(nudge, 4, 0, 1, 2)
        self.lbl_placement = QLabel()
        self.lbl_placement.setAlignment(Qt.AlignCenter)
        g2.addWidget(self.lbl_placement, 5, 0, 1, 2)
        self.btn_approve = QPushButton("Approve Placement")
        self.btn_approve.clicked.connect(self._on_approve_clicked)
        g2.addWidget(self.btn_approve, 6, 0, 1, 2)
        lay.addWidget(box_pl)

        # ---- 3. expose ----
        box_ex = QGroupBox("3. Pattern the tiles")
        g3 = QGridLayout(box_ex)
        g3.addWidget(QLabel("Exposure per tile:"), 0, 0)
        self.spin_exposure = QDoubleSpinBox()
        self.spin_exposure.setRange(1.0, 600000.0)
        self.spin_exposure.setDecimals(0)
        self.spin_exposure.setSingleStep(500.0)
        self.spin_exposure.setSuffix(" ms")
        mc = getattr(engine, "machine_config", None)
        self.spin_exposure.setValue(float(mc.exposure.default_exposure_time_ms) if mc is not None else 8000.0)
        g3.addWidget(self.spin_exposure, 0, 1)
        self.lbl_uv = QLabel()
        self.lbl_uv.setWordWrap(True)
        g3.addWidget(self.lbl_uv, 1, 0, 1, 2)
        self.chk_finished = QCheckBox("Map the finished piece afterwards")
        self.chk_finished.setChecked(True)
        g3.addWidget(self.chk_finished, 2, 0, 1, 2)
        self.btn_expose = QPushButton("Expose Tiles")
        self.btn_expose.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_expose.clicked.connect(self._on_expose_clicked)
        g3.addWidget(self.btn_expose, 3, 0)
        self.btn_finished = QPushButton("Map Finished Piece")
        self.btn_finished.clicked.connect(self._on_finished_clicked)
        g3.addWidget(self.btn_finished, 3, 1)
        self.btn_abort = QPushButton("Abort")
        self.btn_abort.clicked.connect(self.engine.abort_operation)
        g3.addWidget(self.btn_abort, 4, 0, 1, 2)
        lay.addWidget(box_ex)

        # ---- report ----
        self.lbl_status = QLabel("Level the chip, move to the middle of the area, then map.")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)
        self.txt_report = QPlainTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setMinimumHeight(160)
        self.txt_report.setStyleSheet("font-family: monospace; font-size: 11px;")
        lay.addWidget(self.txt_report)
        lay.addStretch()
        self.setWidget(container)

        self.bridge.operation_progress.connect(self._on_progress)
        self._refresh_map_info()
        self.update_lock_state(False)

    # ---- state ----
    def _leveled(self) -> bool:
        cal = self.engine.stage.get_calibration() if self.engine.stage is not None else None
        return cal is not None and getattr(cal, "enabled", True) and cal.get_chip_z_plane() is not None

    def _refresh_map_info(self, *args) -> None:
        self.session.quick = self.chk_quick.isChecked()
        quick = self.session.quick and self._leveled()
        if self._leveled():
            self.lbl_level.setText("Chip leveled: moves follow the chip plane" + (", no autofocus." if quick else "."))
        else:
            self.lbl_level.setText(
                "<b>Chip not leveled</b>: the first photo gets the full autofocus, the others the fine stage. "
                "Run <i>Manual Control → Chip Z Leveling</i> once per chip to skip them."
            )
        rows, cols = self.spin_rows.value(), self.spin_cols.value()
        cam = tuple(int(round(v * CAMERA_LIT_FRACTION)) for v in CAMERA_SIZE_PX)  # the photo is the lit middle
        cfg = MapConfig(cam_size=cam, t_settle_s=self.spin_settle.value(), autofocus=not quick)
        info = scan_summary(scan_area_um(area_for_tiles(rows, cols), cfg), cfg)
        self.lbl_map_info.setText(
            f"{info['cols']} x {info['rows']} photos, about {info['est_s'] / 60.0:.1f} min"
            + ("" if quick else " (incl. autofocus)")
        )
        mc = getattr(self.engine, "machine_config", None)
        uv = float(mc.optics.uv_z_offset) if mc is not None else 0.0
        self.lbl_uv.setText(
            f"UV at red focus {uv:+.1f} µm (Optics Calibration)"
            + ("" if abs(uv) > 1e-6 else " — <b>not calibrated</b>: run Optics Calibration once on bare silicon")
        )

    def _refresh_placement(self, *args) -> None:
        s = self.session
        self.lbl_placement.clear()
        self._placement_ok = False
        self._pending = None
        if not s.images:
            return
        n = self.spin_rows.value() * self.spin_cols.value()
        if len(s.images) != n:
            self.lbl_patterns.setText(f"{len(s.images)} patterns chosen, {n} needed for {self.spin_rows.value()} x {self.spin_cols.value()}")
            return
        try:
            pm, lines, ok = build_placement(
                s, self.spin_rows.value(), self.spin_cols.value(), self.combo_mode.currentData(), tuple(self._nudge)
            )
        except Exception as e:  # noqa: BLE001
            self.txt_report.setPlainText(f"placement failed: {e}")
            return
        self._pending = pm
        self._placement_ok = ok
        pad = 600
        scale = PREVIEW_W / float(pm.area_size_px[0] + 2 * pad)
        bg = None
        if self.chk_bg.isChecked() and s.map_result is not None and s.map_result.mosaic is not None:
            bg = background_from_map(s.map_result, pm, scale)
        img, _ = render_placement(pm, [exposure_mask(i) for i in s.images], scale=scale, background=bg, pad_px=pad)
        self.lbl_placement.setPixmap(_pixmap(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.txt_report.setPlainText("\n".join(lines))
        self.btn_approve.setText("Approve Placement" if ok else "Approve Placement (check the warnings!)")

    # ---- buttons ----
    def _on_map_clicked(self) -> None:
        self._refresh_map_info()
        op = MapAreaOperation(self.session, self.spin_rows.value(), self.spin_cols.value(), self.spin_settle.value())
        self.lbl_status.setText("Mapping...")
        self.bridge.start_operation(op)

    def _set_patterns(self, paths: List[str]) -> None:
        try:
            self.session.set_patterns(paths)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Patterns", f"Could not load the patterns: {e}")
            return
        self.session.placement = None
        self.lbl_patterns.setText("Patterns (reading order): " + ", ".join(os.path.basename(p) for p in paths))
        self._refresh_placement()
        self.update_lock_state(self.engine.operations.current_operation is not None)

    def _on_choose_clicked(self) -> None:
        n = self.spin_rows.value() * self.spin_cols.value()
        paths, _ = QFileDialog.getOpenFileNames(
            self, f"Choose {n} tile patterns in reading order", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if paths:
            self._set_patterns(sorted(paths) if len(paths) == n else paths)

    def _on_samples_clicked(self) -> None:
        if (self.spin_rows.value(), self.spin_cols.value()) != (2, 2):
            QMessageBox.information(self, "Sample patterns", "The sample patterns are a 2 x 2 set.")
            return
        self._set_patterns([os.path.join(SAMPLE_DIR, f) for f in SAMPLE_SET])

    def _on_nudge(self, dx: int, dy: int) -> None:
        if dx == 0 and dy == 0:
            self._nudge = [0.0, 0.0]
        else:
            self._nudge[0] += dx * self.spin_step.value()
            self._nudge[1] += dy * self.spin_step.value()
        self.session.placement = None
        self._refresh_placement()
        self.update_lock_state(self.engine.operations.current_operation is not None)

    def _on_approve_clicked(self) -> None:
        pm = self._pending
        if pm is None or self.session.map_result is None:
            return
        approve_placement(self.session, pm)
        self.lbl_status.setText("Placement approved. Check the exposure time, then Expose Tiles.")
        self.update_lock_state(self.engine.operations.current_operation is not None)

    def _on_expose_clicked(self) -> None:
        s = self.session
        n = len(s.placement.tiles) if s.placement is not None else 0
        if (
            QMessageBox.question(
                self,
                "Expose tiles",
                f"Expose the {n} tiles now ({self.spin_exposure.value():.0f} ms each)?\n\n"
                "Each tile: move to its target, align to the map under red light, then UV with that tile's pattern.",
            )
            != QMessageBox.Yes
        ):
            return
        self.lbl_status.setText("Patterning...")
        self.bridge.start_operation(PatternTilesOperation(s, self.spin_exposure.value(), self.chk_finished.isChecked()))

    def _on_finished_clicked(self) -> None:
        self.lbl_status.setText("Mapping the finished piece...")
        self.bridge.start_operation(FinishedPieceOperation(self.session))

    # ---- engine callbacks (called by MachineControlPanelWidget) ----
    def _on_progress(self, progress: float, message: str) -> None:
        current = self.engine.operations.current_operation
        if current is not None and current.name in self.OP_NAMES:
            self.lbl_status.setText(f"{progress * 100:.0f}%  {message}")

    def on_operation_finished(self, op_or_name=None, err=None) -> None:
        name = op_or_name if isinstance(op_or_name, str) else getattr(op_or_name, "name", None)
        if name not in self.OP_NAMES:
            self._refresh_map_info()
            return
        s = self.session
        lines: List[str] = list(s.last_lines)
        if s.recorder is not None:
            lines.append(f"run folder: {s.recorder.dir}")
        if lines:
            self.txt_report.setPlainText("\n".join(lines))
        self.lbl_status.setText(f"{name}: {err}" if err else f"{name}: done")
        shown = s.finished if name != "Camera Map" and s.finished is not None else s.map_result
        if shown is not None and shown.mosaic is not None:
            self.lbl_map_preview.setPixmap(_pixmap(shown.mosaic))
        if name == "Camera Map" and s.map_result is not None:
            self._refresh_placement()

    def update_lock_state(self, is_busy: bool) -> None:
        s = self.session
        mapped = s.map_result is not None
        has_patterns = bool(s.images) and len(s.images) == self.spin_rows.value() * self.spin_cols.value()
        for w in (self.spin_rows, self.spin_cols, self.chk_quick, self.spin_settle, self.btn_map):
            w.setEnabled(not is_busy)
        for w in (self.btn_choose, self.btn_samples, self.combo_mode, self.chk_bg, *self.nudge_buttons):
            w.setEnabled(not is_busy)
        self.btn_approve.setEnabled(not is_busy and mapped and has_patterns and self._pending is not None)
        ready = not is_busy and mapped and s.placement is not None and has_patterns
        self.btn_expose.setEnabled(ready)
        self.spin_exposure.setEnabled(not is_busy)
        self.chk_finished.setEnabled(not is_busy)
        self.btn_finished.setEnabled(ready)
        self.btn_abort.setEnabled(is_busy)
