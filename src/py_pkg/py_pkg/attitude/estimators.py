"""Pure (ROS-free) estimators of ``attitude_node``.

Frames: body ``base_link`` is FRD (x forward, y right, z down), world ``odom``
is NED. The quaternion rotates body -> world (see ``py_pkg.rotation``).

* :class:`ComplementaryFilter` -- Mahony filter. The gyro is integrated; the
  accelerometer's gravity direction pulls roll and pitch back (correction
  faded out while the accel norm is away from g, e.g. pump or mass motion,
  surface waves); a valid magnetometer heading pulls yaw back.
* :class:`MagnetometerCalibration` / :class:`MagnetometerValidator` -- iron
  calibration, tilt-compensated heading, and the validity test against the
  expected (World Magnetic Model) field at the site.
* :class:`DepthKalmanFilter` -- two-state (depth, vertical velocity) filter on
  ``/depth`` only. The accelerometer is deliberately not used: a small tilt
  error would create a fake vertical acceleration larger than the glider's
  real ones.
* :func:`port_depth_offset` -- lever-arm term between the pressure port and
  ``base_link``: ``/depth`` is the depth of the port, which moves up and down
  with pitch and roll when the port is not at the ``base_link`` origin.
* :class:`StaticAlignment` -- initial roll/pitch (and yaw if the magnetometer
  is valid) averaged over a window at the surface.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from py_pkg.math_utils import gravity_to_roll_pitch
from py_pkg.physics import GRAVITY_M_S2
from py_pkg.rotation import (
    integrate_body_rate,
    quat_from_rpy,
    quat_to_matrix,
    rpy_from_quat,
    rpy_to_matrix,
    wrap_pi,
)

WORLD_DOWN = np.array([0.0, 0.0, 1.0])


class AttitudeMode(enum.Enum):
    INIT = "INIT"  # static alignment at the surface, nothing published yet
    NOMINAL = "NOMINAL"  # all corrections active
    MAG_INVALID = "MAG_INVALID"  # yaw from the gyro only


# ---------------------------------------------------------------------------
# Attitude
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComplementaryConfig:
    kp: float  # accel correction gain [rad/s per unit error]
    ki: float  # accel integral gain (slow gyro-bias trim) [rad/s^2 per unit error]
    kp_mag: float  # yaw correction gain [1/s]
    accel_gate_low_mps2: float  # full accel correction while | |a| - g | <= this
    accel_gate_high_mps2: float  # no accel correction once | |a| - g | >= this
    gravity_mps2: float = GRAVITY_M_S2


class ComplementaryFilter:
    """Mahony complementary filter on gyro + accel (+ magnetometer heading)."""

    def __init__(self, config: ComplementaryConfig) -> None:
        self.config = config
        self.q: np.ndarray | None = None
        self.integral = np.zeros(3)

    def initialize(self, roll: float, pitch: float, yaw: float) -> None:
        self.q = quat_from_rpy(roll, pitch, yaw)
        self.integral = np.zeros(3)

    def accel_weight(self, accel: np.ndarray) -> float:
        """1 near g, fading linearly to 0 between the low and high gates."""
        c = self.config
        dev = abs(float(np.linalg.norm(accel)) - c.gravity_mps2)
        if dev <= c.accel_gate_low_mps2:
            return 1.0
        if dev >= c.accel_gate_high_mps2:
            return 0.0
        return (c.accel_gate_high_mps2 - dev) / (c.accel_gate_high_mps2 - c.accel_gate_low_mps2)

    def update(
        self,
        gyro: np.ndarray,
        accel: np.ndarray,
        dt: float,
        heading: float | None = None,
    ) -> None:
        """One step. ``heading`` (yaw, rad) only when the magnetometer is valid."""
        assert self.q is not None, "initialize() first"
        c = self.config
        R = quat_to_matrix(self.q)

        # At rest the accelerometer reads the gravity reaction, world "up"
        # (-z in NED). Error = measured x estimated direction, in body axes.
        error = np.zeros(3)
        weight = self.accel_weight(accel)
        norm = float(np.linalg.norm(accel))
        if weight > 0.0 and norm > 1e-6:
            measured = np.asarray(accel, dtype=float) / norm
            estimated = R.T @ -WORLD_DOWN
            error = weight * np.cross(measured, estimated)
            self.integral += error * dt

        correction = c.kp * error + c.ki * self.integral
        if heading is not None:
            _, _, yaw = rpy_from_quat(self.q)
            # Yaw is a rotation about world down; express that axis in body axes.
            correction = correction + c.kp_mag * wrap_pi(heading - yaw) * (R.T @ WORLD_DOWN)

        self.q = integrate_body_rate(self.q, np.asarray(gyro, dtype=float) + correction, dt)

    def rpy(self) -> tuple[float, float, float]:
        return rpy_from_quat(self.q)


class StaticAlignment:
    """Averages accel (and heading samples) over ``window_s`` at start-up.

    Waves make single samples useless at the surface, hence the window.
    """

    def __init__(self, window_s: float) -> None:
        self.window_s = window_s
        self._t0: float | None = None
        self._accels: list[np.ndarray] = []
        self._headings: list[float] = []

    def feed(self, stamp: float, accel: np.ndarray, heading: float | None) -> tuple[float, float, float | None] | None:
        """Returns (roll, pitch, yaw or None) once the window is full."""
        if self._t0 is None:
            self._t0 = stamp
        self._accels.append(np.asarray(accel, dtype=float))
        if heading is not None:
            self._headings.append(heading)
        if stamp - self._t0 < self.window_s:
            return None
        roll, pitch = gravity_to_roll_pitch(*np.mean(self._accels, axis=0))
        yaw = None
        if self._headings:
            # Circular mean, so headings around +-pi don't average to 0.
            yaw = math.atan2(
                sum(math.sin(h) for h in self._headings),
                sum(math.cos(h) for h in self._headings),
            )
        return roll, pitch, yaw


# ---------------------------------------------------------------------------
# Magnetometer
# ---------------------------------------------------------------------------


@dataclass
class MagnetometerCalibration:
    """m_base_link = rotation @ (soft_iron @ (m_raw - hard_iron)), Tesla."""

    hard_iron: np.ndarray
    soft_iron: np.ndarray
    rotation: np.ndarray

    def apply(self, raw: np.ndarray) -> np.ndarray:
        return self.rotation @ (self.soft_iron @ (np.asarray(raw, dtype=float) - self.hard_iron))


def level_field(mag_body: np.ndarray, roll: float, pitch: float) -> np.ndarray:
    """Field rotated by roll and pitch only: horizontal x/y, z down."""
    return rpy_to_matrix(roll, pitch, 0.0) @ np.asarray(mag_body, dtype=float)


def tilt_compensated_heading(mag_body: np.ndarray, roll: float, pitch: float, declination: float) -> float:
    """Yaw (rad, NED: 0 = true north, positive clockwise from above)."""
    m = level_field(mag_body, roll, pitch)
    return wrap_pi(math.atan2(-m[1], m[0]) + declination)


@dataclass(frozen=True)
class MagnetometerValidatorConfig:
    enabled: bool
    max_age_s: float
    expected_total_T: float
    total_tolerance_T: float
    expected_inclination: float  # rad, positive = field pointing down
    inclination_tolerance: float  # rad
    min_horizontal_T: float


class MagnetometerValidator:
    """True only if the sample is recent and the field looks like the Earth's.

    Checks field strength and inclination against the expected (World
    Magnetic Model) values for the site, and that the horizontal component is
    large enough to give a heading (it is only 7-10 uT at polar latitudes).
    The moving tilt/roll masses distort the field, which these checks catch
    when the distortion is large.
    """

    def __init__(self, config: MagnetometerValidatorConfig) -> None:
        self.config = config
        self.reason = "no sample"

    def valid(self, mag_body: np.ndarray | None, age_s: float, roll: float, pitch: float) -> bool:
        c = self.config
        if not c.enabled:
            self.reason = "disabled"
            return False
        if mag_body is None:
            self.reason = "no sample"
            return False
        if age_s > c.max_age_s:
            self.reason = "stale"
            return False
        m = level_field(mag_body, roll, pitch)
        total = float(np.linalg.norm(m))
        horizontal = math.hypot(m[0], m[1])
        if abs(total - c.expected_total_T) > c.total_tolerance_T:
            self.reason = f"field strength {total * 1e6:.1f} uT"
            return False
        if horizontal < c.min_horizontal_T:
            self.reason = f"horizontal field {horizontal * 1e6:.1f} uT"
            return False
        inclination = math.atan2(m[2], horizontal)
        if abs(inclination - c.expected_inclination) > c.inclination_tolerance:
            self.reason = f"inclination {math.degrees(inclination):.1f} deg"
            return False
        self.reason = ""
        return True


# ---------------------------------------------------------------------------
# Depth
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepthFilterConfig:
    accel_noise_psd: float  # white vertical-acceleration PSD [m^2/s^3]
    min_measurement_variance_m2: float  # floor on the /depth variance
    initial_velocity_variance: float  # [(m/s)^2]
    reset_gate_m: float  # innovation above this re-seeds the filter


class DepthKalmanFilter:
    """Constant-velocity Kalman filter on depth (both states positive down)."""

    def __init__(self, config: DepthFilterConfig) -> None:
        self.config = config
        self.x: np.ndarray | None = None  # [depth, vertical velocity]
        self.P = np.zeros((2, 2))
        self.t: float | None = None
        self.resets = 0

    def _transition(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.config.accel_noise_psd
        Q = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        return F, Q

    def _seed(self, t: float, z: float, r: float) -> None:
        self.x = np.array([z, 0.0])
        self.P = np.diag([r, self.config.initial_velocity_variance])
        self.t = t

    def update(self, t: float, z: float, variance: float) -> None:
        r = max(variance, self.config.min_measurement_variance_m2)
        if self.x is None:
            self._seed(t, z, r)
            return
        dt = max(t - self.t, 0.0)
        F, Q = self._transition(dt)
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        innovation = z - x[0]
        if abs(innovation) > self.config.reset_gate_m:
            # E.g. the surface reference was just registered: the depth frame
            # moved, so start over instead of reading the step as velocity.
            self.resets += 1
            self._seed(t, z, r)
            return
        S = P[0, 0] + r
        K = P[:, 0] / S
        self.x = x + K * innovation
        self.P = P - np.outer(K, P[0, :])
        self.t = t

    def predict(self, t: float) -> tuple[float, float]:
        """(depth, vertical velocity) at time ``t`` without changing the state."""
        dt = max(t - self.t, 0.0)
        return float(self.x[0] + self.x[1] * dt), float(self.x[1])


def port_depth_offset(q: np.ndarray | None, port_offset_body: np.ndarray) -> float:
    """Depth of the pressure port below ``base_link`` [m] at attitude ``q``.

    ``port_offset_body`` is the port position in ``base_link`` (FRD). Depth is
    positive down (NED z), so ``depth_base = depth_port - port_depth_offset``.
    Before the attitude is initialised (``q`` None) the vehicle is taken as
    level.
    """
    R = np.eye(3) if q is None else quat_to_matrix(q)
    return float((R @ np.asarray(port_offset_body, dtype=float))[2])
