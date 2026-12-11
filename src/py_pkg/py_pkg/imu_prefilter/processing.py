"""Pure (ROS-free) processing chain of ``imu_prefilter_node``.

Each BMI088 stream (left, right) runs the same chain in an :class:`ImuChannel`:

1. accelerometer: bench calibration (per-axis bias, then scale), IMU frame;
2. gyro: subtract the gyro bias (captured at the surface, see
   :class:`GyroBiasCalibrator`), IMU frame;
3. rotate both into ``base_link`` (FRD) with the IMU-to-``base_link`` mounting;
4. first-order low-pass (cutoff in Hz, so the response does not depend on the
   IMU rate);
5. per-IMU plausibility checks: stuck values, saturation, and an accelerometer
   norm far from g.

:class:`ImuFusion` then compares the two channels in ``base_link`` and averages
the healthy ones into one sample. A left/right disagreement on its own does not
show which IMU is wrong, so only the plausibility checks flag a sensor; a
disagreement between two plausible IMUs is reported but both stay in.

Times passed in are seconds: ``stamp`` is the message header stamp (used for
filter time steps), ``now`` is the node clock at arrival (used for freshness,
so the two IMUs never need synchronised stamps).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import numpy as np

from py_pkg.physics import GRAVITY_M_S2


class PrefilterMode(enum.Enum):
    CALIBRATING = "CALIBRATING"  # gyro bias being averaged (vehicle static)
    RUNNING = "RUNNING"  # both IMUs healthy
    DEGRADED = "DEGRADED"  # one IMU flagged; output from the healthy one
    FAULT = "FAULT"  # no healthy IMU; nothing is published


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def ema(alpha: float, x_new: float, x_prev: float | None) -> float:
    """One EMA step: ``alpha*x_new + (1-alpha)*x_prev``.

    On the first sample (``x_prev`` is None) the input passes through, so the
    filter does not wind up from an implicit zero.
    """
    if x_prev is None:
        return x_new
    return alpha * x_new + (1.0 - alpha) * x_prev


def lowpass_alpha(cutoff_hz: float, dt: float) -> float:
    """EMA coefficient of a first-order low-pass with -3 dB at ``cutoff_hz``.

    ``alpha = 1 - exp(-2*pi*fc*dt)``. Computed per sample from the actual time
    step, so the cutoff holds whatever the IMU rate is. ``cutoff_hz <= 0``
    disables the filter (alpha = 1).
    """
    if cutoff_hz <= 0.0:
        return 1.0
    return 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)


class LowPassFilter3:
    """First-order low-pass on a 3-vector, time step from sample stamps.

    The first sample, a non-increasing stamp, or a gap longer than ``max_gap_s``
    re-seeds the filter with the raw sample instead of blending across the gap.
    """

    def __init__(self, cutoff_hz: float, max_gap_s: float) -> None:
        self.cutoff_hz = cutoff_hz
        self.max_gap_s = max_gap_s
        self._y: np.ndarray | None = None
        self._t: float | None = None

    def update(self, x: np.ndarray, stamp: float) -> np.ndarray:
        dt = None if self._t is None else stamp - self._t
        self._t = stamp
        if self._y is None or dt is None or dt <= 0.0 or dt > self.max_gap_s:
            self._y = np.array(x, dtype=float)
        else:
            a = lowpass_alpha(self.cutoff_hz, dt)
            self._y = a * np.asarray(x, dtype=float) + (1.0 - a) * self._y
        return self._y.copy()


@dataclass
class ImuCalibration:
    """Per-IMU calibration (from the bench calibration file).

    ``accel_bias`` / ``accel_scale`` are in the IMU's own frame: corrected
    accel = (raw - bias) * scale. ``rotation`` maps IMU frame -> base_link.
    """

    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accel_scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    accel_noise_var: float = 0.0  # (m/s^2)^2, after the low-pass
    gyro_noise_var: float = 0.0  # (rad/s)^2, after the low-pass


@dataclass(frozen=True)
class PlausibilityConfig:
    accel_range_mps2: float  # configured BMI088 accel full scale
    gyro_range_radps: float  # configured BMI088 gyro full scale
    saturation_fraction: float  # |value| >= fraction * range counts as saturated
    stuck_samples: int  # identical consecutive raw samples -> stuck
    accel_norm_tolerance_mps2: float  # | |a_filtered| - g | above this -> implausible
    gravity_mps2: float = GRAVITY_M_S2


class GyroBiasCalibrator:
    """Averages the gyro over a static window to get its bias.

    Samples are collected for ``window_s``; at the end of the window the
    vehicle counts as static if the accelerometer norm stays close to g and
    neither the accel norm nor any gyro axis varies more than the thresholds.
    Static -> the mean gyro is the bias. Moving -> the window is thrown away
    and a new one starts.
    """

    def __init__(
        self,
        window_s: float,
        accel_norm_tolerance_mps2: float,
        accel_norm_std_max_mps2: float,
        gyro_std_max_radps: float,
        gravity_mps2: float = GRAVITY_M_S2,
    ) -> None:
        self.window_s = window_s
        self.accel_norm_tolerance = accel_norm_tolerance_mps2
        self.accel_norm_std_max = accel_norm_std_max_mps2
        self.gyro_std_max = gyro_std_max_radps
        self.gravity = gravity_mps2
        self._t0: float | None = None
        self._accel_norms: list[float] = []
        self._gyros: list[np.ndarray] = []
        self.rejected_windows = 0

    def reset(self) -> None:
        self._t0 = None
        self._accel_norms.clear()
        self._gyros.clear()

    def feed(self, stamp: float, accel: np.ndarray, gyro: np.ndarray) -> np.ndarray | None:
        """Add one raw sample; returns the bias when a static window completes."""
        if self._t0 is None or stamp < self._t0:
            self.reset()
            self._t0 = stamp
        self._accel_norms.append(float(np.linalg.norm(accel)))
        self._gyros.append(np.asarray(gyro, dtype=float))
        if stamp - self._t0 < self.window_s or len(self._gyros) < 2:
            return None

        norms = np.array(self._accel_norms)
        gyros = np.array(self._gyros)
        static = (
            abs(norms.mean() - self.gravity) <= self.accel_norm_tolerance
            and norms.std() <= self.accel_norm_std_max
            and float(gyros.std(axis=0).max()) <= self.gyro_std_max
        )
        bias = gyros.mean(axis=0) if static else None
        if not static:
            self.rejected_windows += 1
        self.reset()
        return bias


@dataclass
class ChannelSample:
    """Latest processed sample of one channel, in base_link."""

    stamp: float
    arrival: float
    accel: np.ndarray
    gyro: np.ndarray


class ImuChannel:
    """Calibration -> base_link -> low-pass -> plausibility, for one IMU."""

    def __init__(
        self,
        name: str,
        calibration: ImuCalibration,
        plausibility: PlausibilityConfig,
        cutoff_hz: float,
        max_gap_s: float,
    ) -> None:
        self.name = name
        self.calibration = calibration
        self.plausibility = plausibility
        self._accel_lp = LowPassFilter3(cutoff_hz, max_gap_s)
        self._gyro_lp = LowPassFilter3(cutoff_hz, max_gap_s)
        self._last_raw: tuple | None = None
        self._stuck_count = 0
        self.latest: ChannelSample | None = None
        self.faults: set[str] = set()

    def corrected_accel(self, accel_raw: np.ndarray) -> np.ndarray:
        """Bench-calibrated accel, still in the IMU frame."""
        c = self.calibration
        return (np.asarray(accel_raw, dtype=float) - c.accel_bias) * c.accel_scale

    def process(
        self, stamp: float, arrival: float, accel_raw: np.ndarray, gyro_raw: np.ndarray
    ) -> ChannelSample:
        c = self.calibration
        accel = c.rotation @ self.corrected_accel(accel_raw)
        gyro = c.rotation @ (np.asarray(gyro_raw, dtype=float) - c.gyro_bias)
        sample = ChannelSample(
            stamp=stamp,
            arrival=arrival,
            accel=self._accel_lp.update(accel, stamp),
            gyro=self._gyro_lp.update(gyro, stamp),
        )
        self.latest = sample
        self.faults = self._check(accel_raw, gyro_raw, sample.accel)
        return sample

    def _check(self, accel_raw, gyro_raw, accel_filtered) -> set[str]:
        p = self.plausibility
        faults: set[str] = set()

        raw = (*map(float, accel_raw), *map(float, gyro_raw))
        self._stuck_count = self._stuck_count + 1 if raw == self._last_raw else 0
        self._last_raw = raw
        if self._stuck_count >= p.stuck_samples:
            faults.add("stuck")

        if (
            np.max(np.abs(accel_raw)) >= p.saturation_fraction * p.accel_range_mps2
            or np.max(np.abs(gyro_raw)) >= p.saturation_fraction * p.gyro_range_radps
        ):
            faults.add("saturated")

        if abs(float(np.linalg.norm(accel_filtered)) - p.gravity_mps2) > p.accel_norm_tolerance_mps2:
            faults.add("accel_norm")
        return faults


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FusionConfig:
    max_input_age_s: float  # a channel older than this (arrival time) is stale
    disagreement_accel_mps2: float  # |a_left - a_right| above this -> disagree
    disagreement_gyro_radps: float  # |w_left - w_right| above this -> disagree


@dataclass
class FusedSample:
    stamp: float
    accel: np.ndarray
    gyro: np.ndarray
    accel_var: float
    gyro_var: float
    used: tuple[str, ...]


class ImuFusion:
    """Merges the two channels into one ``base_link`` stream.

    Output is paced by one channel so it comes at a single IMU rate: the first
    healthy channel in ``channels`` order (left, then right) paces, and a
    sample from the other channel only refreshes its cached value.
    """

    def __init__(self, channels: list[ImuChannel], config: FusionConfig) -> None:
        self.channels = channels
        self.config = config
        self.disagreement = False

    def healthy(self, now: float) -> list[ImuChannel]:
        return [
            c
            for c in self.channels
            if c.latest is not None
            and not c.faults
            and now - c.latest.arrival <= self.config.max_input_age_s
        ]

    def mode(self, now: float, calibrating: bool) -> PrefilterMode:
        if calibrating:
            return PrefilterMode.CALIBRATING
        n = len(self.healthy(now))
        if n == len(self.channels):
            return PrefilterMode.RUNNING
        return PrefilterMode.DEGRADED if n else PrefilterMode.FAULT

    def on_sample(self, channel: ImuChannel, now: float) -> FusedSample | None:
        """Call after ``channel.process``; returns the fused sample to publish."""
        healthy = self.healthy(now)
        if not healthy or healthy[0] is not channel:
            return None  # not the pacing channel (or nothing healthy)

        if len(healthy) >= 2:
            a, b = healthy[0].latest, healthy[1].latest
            self.disagreement = (
                np.linalg.norm(a.accel - b.accel) > self.config.disagreement_accel_mps2
                or np.linalg.norm(a.gyro - b.gyro) > self.config.disagreement_gyro_radps
            )
        else:
            self.disagreement = False

        n = len(healthy)
        return FusedSample(
            stamp=channel.latest.stamp,
            accel=sum(c.latest.accel for c in healthy) / n,
            gyro=sum(c.latest.gyro for c in healthy) / n,
            # Averaging n independent sensors divides the noise variance by n.
            accel_var=sum(c.calibration.accel_noise_var for c in healthy) / n**2,
            gyro_var=sum(c.calibration.gyro_noise_var for c in healthy) / n**2,
            used=tuple(c.name for c in healthy),
        )


__all__ = [
    "ChannelSample",
    "FusedSample",
    "FusionConfig",
    "GyroBiasCalibrator",
    "ImuCalibration",
    "ImuChannel",
    "ImuFusion",
    "LowPassFilter3",
    "PlausibilityConfig",
    "PrefilterMode",
    "ema",
    "lowpass_alpha",
]
