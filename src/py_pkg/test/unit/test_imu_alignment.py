"""Tier 1 tests of the IMU mounting / timing calibration math (py_pkg.calib)."""

import math

import numpy as np
import pytest
from py_pkg.calib.imu_alignment import (
    axis_spread,
    estimate_time_offset,
    interval_stats,
    lowpass_noise_std,
    matrix_to_rpy,
    mount_from_axes,
    principal_axis,
    relative_rotation,
    rotation_angle,
    rotation_fit,
)
from py_pkg.rotation import rpy_to_matrix

RNG = np.random.default_rng(0)


def _rot(r, p, y):
    return rpy_to_matrix(*np.radians([r, p, y]))


def _excitation(t):
    """Body rate rotating about all three axes with different frequencies."""
    return np.column_stack(
        [0.8 * np.sin(2 * np.pi * 0.3 * t), 0.6 * np.sin(2 * np.pi * 0.17 * t + 1.0), 0.7 * np.sin(2 * np.pi * 0.23 * t + 2.0)]
    )


def test_rotation_fit_recovers_rotation():
    R = _rot(10, -20, 135)
    a = RNG.normal(size=(200, 3))
    b = a @ R.T + 0.001 * RNG.normal(size=(200, 3))
    assert rotation_angle(rotation_fit(a, b) @ R.T) < math.radians(0.1)


def test_matrix_to_rpy_inverts_rpy_to_matrix():
    for rpy in ([10, -20, 135], [-170, 45, -30], [0, 0, 0]):
        assert np.degrees(matrix_to_rpy(_rot(*rpy))) == pytest.approx(rpy, abs=1e-9)


def test_relative_rotation_left_right():
    """Right IMU mounted upside down and yawed 3 deg relative to the left one."""
    t = np.arange(0, 60, 0.01)
    w_base = _excitation(t)
    R_left = _rot(0, 0, 0)
    R_right = _rot(180, 0, 3)
    w_left = w_base @ R_left  # omega_imu = R_mount^T omega_base
    w_right = w_base @ R_right + 0.002 * RNG.normal(size=w_base.shape)
    fit = relative_rotation(t, w_left, t, w_right)
    R_right_est = R_left @ fit.rotation.T
    assert rotation_angle(R_right_est @ R_right.T) < math.radians(0.1)
    assert fit.residual_rms_radps < 0.01
    assert axis_spread(w_left, 0.2) > 0.05


def test_relative_rotation_needs_motion():
    t = np.arange(0, 10, 0.01)
    still = np.zeros((len(t), 3))
    with pytest.raises(ValueError):
        relative_rotation(t, still, t, still)


@pytest.mark.parametrize("delay_s", [0.0, 0.012, -0.037])
def test_time_offset_from_rate_magnitude(delay_s):
    t = np.arange(0, 60, 0.0025)
    w = _excitation(t)
    mag = np.linalg.norm(w, axis=1)
    # b's stamps are late by delay_s: b stamped t shows the motion of t - delay_s.
    t_b = t + delay_s
    offset, corr = estimate_time_offset(t, mag, t_b, mag, max_lag_s=0.1)
    assert offset == pytest.approx(-delay_s, abs=0.001)
    assert corr > 0.99


def test_mount_two_axes_full_rotation():
    R_true = _rot(1.5, -2.0, 4.0)
    # Roll cradle about base x, turntable about base z, measured in the IMU frame.
    d_x = R_true.T @ np.array([1.0, 0.0, 0.0])
    d_z = -(R_true.T @ np.array([0.0, 0.0, 1.0]))  # sign of a measured axis is arbitrary
    fit = mount_from_axes([d_x, d_z], [np.array([1.0, 0, 0]), np.array([0, 0, 1.0])])
    assert fit.full
    assert rotation_angle(fit.rotation @ R_true.T) < 1e-9
    assert max(fit.residual_deg) < 1e-6


def test_mount_single_axis_corrects_yaw_of_prior():
    """Roll-cradle run only: a yaw error of the CAD mounting shows up in the x axis."""
    R_true = _rot(0, 0, 4.0)
    d_x = R_true.T @ np.array([1.0, 0.0, 0.0])
    fit = mount_from_axes([d_x], [np.array([1.0, 0, 0])], prior=np.eye(3))
    assert not fit.full
    assert math.degrees(matrix_to_rpy(fit.rotation)[2]) == pytest.approx(4.0, abs=1e-9)


def test_principal_axis_of_rocking_run():
    t = np.arange(0, 20, 0.01)
    axis = np.array([0.0, 0.6, 0.8])
    w = np.outer(np.sin(2 * np.pi * 0.5 * t), axis) + 0.005 * RNG.normal(size=(len(t), 3))
    d, purity = principal_axis(w, 0.1)
    assert abs(float(d @ axis)) == pytest.approx(1.0, abs=1e-3)
    assert purity > 0.99


def test_interval_stats_counts_gaps_and_bursts():
    stamps = list(np.arange(0, 1, 0.01))
    stamps += [1.05]  # gap of 6 periods
    stamps += [1.051]  # burst
    st = interval_stats(np.array(stamps))
    assert st.rate_hz == pytest.approx(100.0, rel=1e-6)
    assert st.gaps == 1
    assert st.bursts == 1


def test_lowpass_noise_std():
    # 1e-3 /sqrt(Hz) through a 5 Hz first-order low-pass: ENBW = pi/2 * 5 Hz.
    assert lowpass_noise_std(1e-3, 5.0) == pytest.approx(1e-3 * math.sqrt(math.pi * 2.5))
