"""Tier 1 tests for the imu_prefilter processing chain (no ROS).

Covers the low-pass (cutoff independent of rate), the static gyro-bias
calibrator, the per-IMU chain (calibration, base_link rotation, plausibility
checks) and the left/right fusion (pacing, averaging, DEGRADED / FAULT).
"""

import math

import numpy as np
import pytest
from py_pkg.imu_prefilter.processing import (
    FusionConfig,
    GyroBiasCalibrator,
    ImuCalibration,
    ImuChannel,
    ImuFusion,
    LowPassFilter3,
    PlausibilityConfig,
    PrefilterMode,
    lowpass_alpha,
)
from py_pkg.physics import GRAVITY_M_S2 as G
from py_pkg.rotation import rpy_to_matrix

LEVEL = np.array([0.0, 0.0, -G])  # FRD specific force at rest, level

PLAUS = PlausibilityConfig(
    accel_range_mps2=24 * G,
    gyro_range_radps=math.radians(2000),
    saturation_fraction=0.98,
    stuck_samples=5,
    accel_norm_tolerance_mps2=3.0,
)


def _channel(name="left", cutoff_hz=0.0, **calib):
    return ImuChannel(name, ImuCalibration(**calib), PLAUS, cutoff_hz, max_gap_s=0.5)


def _noisy(rng, base, sigma):
    return np.asarray(base) + rng.normal(0.0, sigma, 3)


class TestLowPass:
    def test_alpha_matches_first_order_formula(self):
        assert lowpass_alpha(5.0, 0.005) == pytest.approx(1 - math.exp(-2 * math.pi * 5 * 0.005))

    def test_cutoff_zero_disables(self):
        assert lowpass_alpha(0.0, 0.01) == 1.0

    @pytest.mark.parametrize("rate_hz", [100.0, 400.0])
    def test_step_response_independent_of_rate(self, rate_hz):
        # After one time constant (1 / (2 pi fc)) a first-order filter is at
        # 1 - 1/e of a step, whatever the sample rate.
        lp = LowPassFilter3(cutoff_hz=2.0, max_gap_s=1.0)
        lp.update(np.zeros(3), 0.0)
        tau = 1.0 / (2 * math.pi * 2.0)
        n = int(round(tau * rate_hz))
        for k in range(1, n + 1):
            y = lp.update(np.ones(3), k / rate_hz)
        assert y[0] == pytest.approx(1 - math.exp(-1), abs=0.02)

    def test_gap_reseeds(self):
        lp = LowPassFilter3(cutoff_hz=1.0, max_gap_s=0.5)
        lp.update(np.zeros(3), 0.0)
        assert lp.update(np.ones(3), 2.0)[0] == 1.0


class TestGyroBiasCalibrator:
    def _cal(self):
        return GyroBiasCalibrator(
            window_s=1.0,
            accel_norm_tolerance_mps2=0.3,
            accel_norm_std_max_mps2=0.05,
            gyro_std_max_radps=0.01,
        )

    def test_static_window_returns_mean_gyro(self):
        rng = np.random.default_rng(0)
        cal, bias = self._cal(), np.array([0.01, -0.02, 0.005])
        result = None
        for k in range(201):
            out = cal.feed(k * 0.005, _noisy(rng, LEVEL, 0.01), _noisy(rng, bias, 0.002))
            result = out if out is not None else result
        assert result is not None
        np.testing.assert_allclose(result, bias, atol=1e-3)

    def test_moving_window_rejected(self):
        cal = self._cal()
        results = [
            cal.feed(k * 0.005, LEVEL, np.array([0.5 * math.sin(k / 10), 0, 0]))
            for k in range(201)
        ]
        assert all(r is None for r in results)
        assert cal.rejected_windows == 1

    def test_not_on_ground_rejected(self):
        # Accel norm far from g (e.g. free fall / handled) -> not static.
        cal = self._cal()
        results = [cal.feed(k * 0.005, LEVEL * 0.5, np.zeros(3)) for k in range(201)]
        assert all(r is None for r in results)


class TestImuChannel:
    def test_accel_calibration_then_rotation(self):
        # IMU mounted upside down (roll 180 deg): its z reads +g at rest.
        ch = _channel(
            accel_bias=np.array([0.1, 0.0, 0.2]),
            accel_scale=np.array([1.0, 1.0, 1.01]),
            rotation=rpy_to_matrix(math.pi, 0.0, 0.0),
        )
        raw = np.array([0.1, 0.0, G / 1.01 + 0.2])
        s = ch.process(0.0, 0.0, raw, np.zeros(3))
        np.testing.assert_allclose(s.accel, LEVEL, atol=1e-9)
        assert not ch.faults

    def test_gyro_bias_subtracted_before_rotation(self):
        ch = _channel(gyro_bias=np.array([0.01, 0.0, 0.0]), rotation=rpy_to_matrix(0, 0, math.pi / 2))
        s = ch.process(0.0, 0.0, LEVEL, np.array([0.01, 0.0, 0.0]))
        np.testing.assert_allclose(s.gyro, 0.0, atol=1e-12)

    def test_stuck_flagged(self):
        ch = _channel()
        for k in range(6):
            ch.process(k * 0.01, k * 0.01, LEVEL, np.zeros(3))
        assert "stuck" in ch.faults

    def test_saturation_flagged(self):
        ch = _channel()
        ch.process(0.0, 0.0, LEVEL, np.array([math.radians(1999), 0, 0]))
        assert "saturated" in ch.faults

    def test_accel_norm_flagged(self):
        ch = _channel()
        ch.process(0.0, 0.0, np.zeros(3), np.zeros(3))
        assert "accel_norm" in ch.faults


class TestFusion:
    CFG = FusionConfig(max_input_age_s=0.1, disagreement_accel_mps2=0.5, disagreement_gyro_radps=0.05)

    def _setup(self):
        left, right = _channel("left"), _channel("right")
        return left, right, ImuFusion([left, right], self.CFG)

    def _feed(self, fusion, ch, t, accel=LEVEL, gyro=(0.0, 0.0, 0.0)):
        # Tiny per-sample jitter so the stuck check does not trip.
        ch.process(t, t, np.asarray(accel) + 1e-6 * t, np.asarray(gyro, dtype=float))
        return fusion.on_sample(ch, t)

    def test_left_paces_and_both_averaged(self):
        left, right, fusion = self._setup()
        out = self._feed(fusion, right, 0.000, gyro=(0.02, 0, 0))
        assert out.used == ("right",)  # left not seen yet -> right paces alone
        out = self._feed(fusion, left, 0.001, gyro=(0.0, 0, 0))
        assert out is not None and out.used == ("left", "right")
        assert out.gyro[0] == pytest.approx(0.01)
        assert self._feed(fusion, right, 0.002) is None  # right doesn't pace now
        assert fusion.mode(0.002, calibrating=False) is PrefilterMode.RUNNING

    def test_variance_halves_with_two_imus(self):
        left, right, fusion = self._setup()
        for ch in (left, right):
            ch.calibration.accel_noise_var = 0.04
        self._feed(fusion, right, 0.0)
        out = self._feed(fusion, left, 0.001)
        assert out.accel_var == pytest.approx(0.02)

    def test_implausible_imu_dropped_degraded(self):
        left, right, fusion = self._setup()
        self._feed(fusion, right, 0.0)
        out = self._feed(fusion, left, 0.001, accel=np.zeros(3))  # left implausible
        assert out is None  # left no longer paces
        out = self._feed(fusion, right, 0.002)
        assert out is not None and out.used == ("right",)
        assert fusion.mode(0.002, calibrating=False) is PrefilterMode.DEGRADED

    def test_stale_imu_dropped(self):
        left, right, fusion = self._setup()
        self._feed(fusion, left, 0.0)
        out = self._feed(fusion, right, 0.5)  # left silent for 0.5 s > 0.1 s
        assert out is not None and out.used == ("right",)

    def test_disagreement_reported_but_both_kept(self):
        left, right, fusion = self._setup()
        self._feed(fusion, right, 0.0, gyro=(0.2, 0, 0))
        out = self._feed(fusion, left, 0.001)
        assert fusion.disagreement
        assert out.used == ("left", "right")

    def test_no_healthy_imu_is_fault(self):
        left, right, fusion = self._setup()
        assert self._feed(fusion, left, 0.0, accel=np.zeros(3)) is None
        assert self._feed(fusion, right, 0.001, accel=np.zeros(3)) is None
        assert fusion.mode(0.001, calibrating=False) is PrefilterMode.FAULT

    def test_calibrating_mode_wins(self):
        _, _, fusion = self._setup()
        assert fusion.mode(0.0, calibrating=True) is PrefilterMode.CALIBRATING
