# Hacker Fab
# Casey Honaker
# Open Micro Manipulator Stage Controller

from typing import Optional
from dataclasses import dataclass
import math

try:
    from open_micro_stage_api import OpenMicroStageInterface
except ImportError:
    OpenMicroStageInterface = None

from stage_control.stage_controller import StageController
from core.events import Event

DEFAULT_FEED_RATE = 10.0
BLOCKING_MOVE = True


@dataclass
class Position:
    x: float
    y: float
    z: float

    def update(self, x: float, y: float, z: float):
        if x is not None and not math.isnan(x):
            self.x = x
        if y is not None and not math.isnan(y):
            self.y = y
        if z is not None and not math.isnan(z):
            self.z = z


class OMMStage(StageController):
    """Open Micro Manipulator stage controller implementation.

    Axes: the OMM is mounted swapped and reversed relative to the camera (motor +X moves the view down, motor +Y
    moves it left).  With ``camera_aligned`` (the default, as in the old UI) every coordinate this class takes
    or returns is camera-aligned instead: +x pans the view right, +y moves the chip down so the view pans up the
    chip.  motor_x = -y, motor_y = -x (and back).  Stage calibrations measured on the motor axes are converted
    when applied (StageCalibration.raw_axes)."""

    RAW_AXES_CAMERA = "omm-camera-aligned-v1"

    def __init__(self, z_max: float = -1.0, camera_aligned: bool = True):
        super().__init__()
        self.camera_aligned = bool(camera_aligned)
        self.raw_axes = self.RAW_AXES_CAMERA if self.camera_aligned else ""
        self._current_position: Position = Position(0.0, 0.0, 0.0)
        self.omm = OpenMicroStageInterface(False, False) if OpenMicroStageInterface else None
        self._z_max = z_max
        self.port = ""
        self.baud_rate = 921600

    def connect(self, port: str, baud_rate: int = 921600):
        """Connect to the OMM stage."""
        self.port = port
        self.baud_rate = baud_rate
        if self.omm is not None:
            self.omm.connect(port, baud_rate)
            self._update_position()

    def disconnect(self):
        """Disconnect from the OMM stage."""
        if self.omm is not None:
            self.omm.disconnect()

    def _update_position(self):
        """Update the internal position cache and emit position changed event."""
        if self.omm is not None:
            x, y, z = self.omm.read_current_position()
            self._current_position.update(x, y, z)
        if self.event_bus is not None:
            self.event_bus.emit(Event.STAGE_POSITION_CHANGED, self.get_position())

    def has_homing(self) -> bool:
        """Check if the stage supports homing."""
        return True

    def home(self) -> bool:
        """Home all axes on the stage."""
        super().home()
        if self.omm is None:
            return False

        axes = [0, 1, 2]
        for axis in axes:
            res = self.omm.home([axis])
            if res != self.omm.serial.ReplyStatus.OK:
                print(f"Error: Failed to home axis {axis}")
                return False
            self._move_to(Position(0, 0, 0), 1000)
            
        self._update_position()
        return True

    # camera-aligned (x, y) <-> motor (x, y): motor_x = -y, motor_y = -x; the map is its own inverse
    def _to_motor_xy(self, x: Optional[float], y: Optional[float]) -> tuple[Optional[float], Optional[float]]:
        if not self.camera_aligned:
            return x, y
        return (None if y is None else -y), (None if x is None else -x)

    def _from_motor_xy(self, mx: float, my: float) -> tuple[float, float]:
        if not self.camera_aligned:
            return mx, my
        return -my, -mx

    def _move_relative_raw(self, microns: dict[str, float]) -> bool:
        self._update_position()

        x_um, y_um = self._to_motor_xy(
            microns.get("x", microns.get("X", 0.0)), microns.get("y", microns.get("Y", 0.0))
        )
        z_um = microns.get("z", microns.get("Z", 0.0))
        f = microns.get("F", DEFAULT_FEED_RATE)

        x_mm = self._current_position.x + (x_um / 1000.0)
        y_mm = self._current_position.y + (y_um / 1000.0)
        z_mm = self._current_position.z + (z_um / 1000.0)

        return self._move_to(Position(x_mm, y_mm, z_mm), f)

    def _move_absolute_raw(self, microns: dict[str, float]) -> bool:
        self._update_position()

        x_um, y_um = self._to_motor_xy(
            microns.get("x", microns.get("X", None)), microns.get("y", microns.get("Y", None))
        )
        z_um = microns.get("z", microns.get("Z", None))
        f = microns.get("F", DEFAULT_FEED_RATE)

        x_mm = self._current_position.x if x_um is None else (x_um / 1000.0)
        y_mm = self._current_position.y if y_um is None else (y_um / 1000.0)
        z_mm = self._current_position.z if z_um is None else (z_um / 1000.0)

        return self._move_to(Position(x_mm, y_mm, z_mm), f)

    def _get_position_raw(self) -> tuple[float, float, float]:
        if self.omm is not None:
            x, y, z = self.omm.read_current_position()
            self._current_position.update(x, y, z)
        x, y = self._from_motor_xy(self._current_position.x * 1000.0, self._current_position.y * 1000.0)
        return (x, y, self._current_position.z * 1000.0)


    def _move_to(self, pos: Position, feed_rate: float) -> bool:
        """Internal method to move to a specific position."""
        if self.omm is None:
            return False
        res = self.omm.move_to(pos.x, pos.y, pos.z, feed_rate, blocking=BLOCKING_MOVE)
        self.omm.wait_for_stop()
        self._update_position()
        return bool(res)

    def get_bounds(self) -> Optional[dict[str, tuple[float, float]]]:
        return {
            "x": (-12 * 1000.0, 12 * 1000.0),
            "y": (-12 * 1000.0, 12 * 1000.0),
            "z": (-12 * 1000.0, self._z_max * 1000.0),
        }