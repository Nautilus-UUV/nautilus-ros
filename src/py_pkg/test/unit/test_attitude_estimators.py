"""Tier 1 tests for the attitude_node estimators (no ROS).

Frames as in the node: base_link FRD, world NED; the gravity reaction for a
given attitude is built with the shared ``specific_force`` helper, so these
tests ride the same rotation convention as the estimator.
"""

import math

import numpy as np
import pytest
from py_pkg.attitude.estimators import (
    ComplementaryConfig,
    ComplementaryFilter,
    DepthFilterConfig,
    DepthKalmanFilter,
    MagnetometerCalibration,
    MagnetometerValidator,
    MagnetometerValidatorConfig,
    StaticAlignment,
    tilt_compensated_heading,
)
from py_pkg.rotation import rpy_to_matrix

from _attitude_helpers import specific_force

CFG = ComplementaryConfig(kp=1.0, ki=0.0, kp_mag=0.5, accel_gate_low_mps2=0.2, accel_gate_high_mps2=1.0)

# A mid-latitude Earth field in NED: 20 uT horizontal (3 deg east), 43 uT down.
DECL = math.radians(3.0)
FIELD_NED = np.array([20e-6 * math.cos(DECL), 20e-6 * math.sin(DECL), 43e-6])


def _mag_body(roll, pitch, yaw):
    return rpy_to_matrix(roll, pitch, yaw).T @ FIELD_NED


def _f(roll_deg, pitch_deg, yaw_deg=0.0):
    return np.array(specific_force(math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)))


class TestComplementaryFilter:
    def test_converges_to_accel_tilt(self):
        f = ComplementaryFilter(CFG)
        f.initialize(0.0, 0.0, 0.0)
        for _ in range(2000):
            f.update(np.zeros(3), _f(10, -20), 0.01)
        roll, pitch, _ = f.rpy()
        assert math.degrees(roll) == pytest.approx(10, abs=0.05)
        assert math.degrees(pitch) == pytest.approx(-20, abs=0.05)

    def test_integrates_gyro_yaw_without_magnetometer(self):
        f = ComplementaryFilter(CFG)
        f.initialize(0.0, 0.0, 0.0)
        rate = math.radians(10)
        for _ in range(300):  # 3 s at 10 deg/s about body z (down)
            f.update(np.array([0.0, 0.0, rate]), _f(0, 0), 0.01)
        assert math.degrees(f.rpy()[2]) == pytest.approx(30, abs=0.1)

    def test_accel_gating(self):
        f = ComplementaryFilter(CFG)
        assert f.accel_weight(_f(0, 0)) == 1.0
        assert f.accel_weight(_f(0, 0) * 1.2) == 0.0  # ~2 m/s^2 off g
        assert 0.0 < f.accel_weight(_f(0, 0) * 1.06) < 1.0

    def test_large_disturbance_ignored(self):
        f = ComplementaryFilter(CFG)
        f.initialize(0.0, math.radians(5), 0.0)
        for _ in range(500):  # strong sideways accel: norm far from g
            f.update(np.zeros(3), np.array([0.0, 6.0, -9.0]), 0.01)
        roll, pitch, _ = f.rpy()
        assert roll == pytest.approx(0.0, abs=1e-9)
        assert math.degrees(pitch) == pytest.approx(5.0, abs=1e-6)

    def test_magnetometer_heading_pulls_yaw(self):
        f = ComplementaryFilter(CFG)
        f.initialize(0.0, 0.0, 0.0)
        for _ in range(2000):
            f.update(np.zeros(3), _f(0, 0), 0.01, heading=math.radians(-120))
        assert math.degrees(f.rpy()[2]) == pytest.approx(-120, abs=0.1)


class TestMagnetometer:
    @pytest.mark.parametrize("roll,pitch,yaw", [(0, 0, 0), (5, -10, 70), (-15, 20, -150)])
    def test_tilt_compensated_heading(self, roll, pitch, yaw):
        r, p, y = map(math.radians, (roll, pitch, yaw))
        heading = tilt_compensated_heading(_mag_body(r, p, y), r, p, DECL)
        assert math.degrees(heading) == pytest.approx(yaw, abs=1e-6)

    def test_calibration_removes_hard_and_soft_iron(self):
        true = np.array([20e-6, 1e-6, 43e-6])
        soft = np.array([[1.1, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.0]])
        hard = np.array([5e-6, -3e-6, 1e-6])
        raw = np.linalg.solve(soft, true) + hard
        cal = MagnetometerCalibration(hard, soft, np.eye(3))
        np.testing.assert_allclose(cal.apply(raw), true, atol=1e-15)

    def _validator(self, enabled=True):
        return MagnetometerValidator(
            MagnetometerValidatorConfig(
                enabled=enabled,
                max_age_s=0.5,
                expected_total_T=float(np.linalg.norm(FIELD_NED)),
                total_tolerance_T=5e-6,
                expected_inclination=math.atan2(43e-6, 20e-6),
                inclination_tolerance=math.radians(5),
                min_horizontal_T=5e-6,
            )
        )

    def test_valid_earth_field(self):
        r, p = math.radians(5), math.radians(-10)
        assert self._validator().valid(_mag_body(r, p, 1.0), 0.0, r, p)

    def test_disabled_never_valid(self):
        assert not self._validator(enabled=False).valid(_mag_body(0, 0, 0), 0.0, 0.0, 0.0)

    def test_stale_invalid(self):
        assert not self._validator().valid(_mag_body(0, 0, 0), 1.0, 0.0, 0.0)

    def test_distorted_field_invalid(self):
        v = self._validator()
        assert not v.valid(_mag_body(0, 0, 0) * 1.5, 0.0, 0.0, 0.0)
        assert "field strength" in v.reason

    def test_wrong_inclination_invalid(self):
        v = self._validator()
        # Same strength, but rotated so the dip is wrong (e.g. mass distortion).
        m = np.array([math.hypot(*FIELD_NED[:2]) * 1.5, 0.0, 0.0])
        m = m / np.linalg.norm(m) * np.linalg.norm(FIELD_NED)
        assert not v.valid(m, 0.0, 0.0, 0.0)


class TestStaticAlignment:
    def test_averages_roll_pitch_over_window(self):
        rng = np.random.default_rng(1)
        a = StaticAlignment(window_s=1.0)
        result = None
        for k in range(101):
            result = a.feed(k * 0.01, _f(4, -7) + rng.normal(0, 0.3, 3), None)
        roll, pitch, yaw = result
        assert math.degrees(roll) == pytest.approx(4, abs=0.3)
        assert math.degrees(pitch) == pytest.approx(-7, abs=0.3)
        assert yaw is None

    def test_heading_circular_mean_across_pi(self):
        a = StaticAlignment(window_s=0.01)
        a.feed(0.0, _f(0, 0), math.pi - 0.1)
        _, _, yaw = a.feed(0.02, _f(0, 0), -math.pi + 0.1)
        assert abs(abs(yaw) - math.pi) < 1e-9


class TestDepthKalmanFilter:
    CFG = DepthFilterConfig(
        accel_noise_psd=0.001,
        min_measurement_variance_m2=1e-4,
        initial_velocity_variance=0.25,
        reset_gate_m=1.0,
    )

    def test_estimates_constant_descent_rate(self):
        rng = np.random.default_rng(2)
        kf = DepthKalmanFilter(self.CFG)
        for k in range(600):  # 60 s at 10 Hz, 0.1 m/s down, 1 cm noise
            t = k * 0.1
            kf.update(t, 2.0 + 0.1 * t + rng.normal(0, 0.01), 0.01**2)
        depth, velocity = kf.predict(60.0)
        assert velocity == pytest.approx(0.1, abs=0.01)
        assert depth == pytest.approx(2.0 + 0.1 * 60.0, abs=0.02)

    def test_predict_does_not_change_state(self):
        kf = DepthKalmanFilter(self.CFG)
        kf.update(0.0, 1.0, 1e-4)
        kf.predict(10.0)
        assert kf.predict(0.0) == (1.0, 0.0)

    def test_large_jump_resets_instead_of_velocity_spike(self):
        kf = DepthKalmanFilter(self.CFG)
        for k in range(50):
            kf.update(k * 0.1, 0.5, 1e-4)
        kf.update(5.0, -2.0, 1e-4)  # surface re-referenced: frame jumped
        assert kf.resets == 1
        assert kf.predict(5.0) == (-2.0, 0.0)


class TestPortDepthOffset:
    def test_level_uses_z_offset(self):
        from py_pkg.attitude.estimators import port_depth_offset

        assert port_depth_offset(None, np.array([0.3, 0.0, 0.2])) == pytest.approx(0.2)

    def test_pitch_moves_forward_port(self):
        from py_pkg.attitude.estimators import port_depth_offset
        from py_pkg.rotation import quat_from_rpy

        q = quat_from_rpy(0.0, math.radians(30.0), 0.0)  # nose up
        assert port_depth_offset(q, np.array([1.0, 0.0, 0.0])) == pytest.approx(-0.5)

    def test_roll_moves_side_port(self):
        from py_pkg.attitude.estimators import port_depth_offset
        from py_pkg.rotation import quat_from_rpy

        q = quat_from_rpy(math.radians(30.0), 0.0, 0.0)  # right side down
        assert port_depth_offset(q, np.array([0.0, 1.0, 0.0])) == pytest.approx(0.5)
