"""IMU mounting and timing calibration from recorded gyro data (pure numpy).

Used by ``tools/calib/imu_calib.py``, which reads the rosbag; everything here
works on plain arrays so it can be unit-tested.

Frames and conventions follow ``py_pkg.rotation``: ``mount_rpy_deg`` is the
orientation of an IMU's own frame in ``base_link`` (ZYX roll, pitch, yaw), so
``v_base = R_mount @ v_imu``.

Why gyro data: a static, level check only sees gravity, which fixes roll and
pitch of a mounting but says nothing about yaw (a rotation about the gravity
axis leaves the accelerometer reading unchanged). Angular velocity is a vector
in the IMU frame for any rotation axis, so rotating the vehicle about several
axes makes all three mounting angles observable.

* :func:`relative_rotation` -- left vs right IMU: least-squares rotation
  (Kabsch / Wahba) between their angular velocities.
* :func:`mount_from_axes` -- IMU vs ``base_link``: the measured rotation
  axis of runs about known body axes (roll cradle about x, turntable about z).
* :func:`estimate_time_offset` -- clock offset between two IMUs from the
  cross-correlation of their angular-rate magnitudes (rotation invariant, so
  it works before the relative rotation is known).
* :func:`interval_stats` -- sample-interval statistics (rate, jitter, gaps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------


def rotation_fit(a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Rotation ``R`` minimising ``sum w_i |R a_i - b_i|^2`` (Kabsch / Wahba).

    ``a`` and ``b`` are (N, 3) arrays of corresponding vectors. No translation
    is fitted: angular velocities are free vectors. The determinant fix keeps
    the result a proper rotation (no reflection).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    H = (a * w[:, None]).T @ b
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """ZYX (roll, pitch, yaw) of rotation matrix ``R`` (inverse of ``rpy_to_matrix``)."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def rotation_angle(R: np.ndarray) -> float:
    """Angle [rad] of rotation ``R``."""
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def _align_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``u`` onto unit vector ``v``."""
    c = float(np.dot(u, v))
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 deg: any axis orthogonal to u.
        ortho = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(ortho) < 1e-6:
            ortho = np.cross(u, [0.0, 1.0, 0.0])
        k = ortho / np.linalg.norm(ortho)
        return 2.0 * np.outer(k, k) - np.eye(3)
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


# ---------------------------------------------------------------------------
# Rotation axis of a run
# ---------------------------------------------------------------------------


def moving(omega: np.ndarray, min_rate_radps: float) -> np.ndarray:
    """Boolean mask of samples rotating faster than ``min_rate_radps``."""
    return np.linalg.norm(omega, axis=1) > min_rate_radps


def principal_axis(omega: np.ndarray, min_rate_radps: float) -> tuple[np.ndarray, float]:
    """Dominant rotation axis of a run, and how clean the run was.

    The axis is the principal eigenvector of ``sum w w^T`` over the moving
    samples, so rocking back and forth about one axis counts (the sign of the
    axis is arbitrary). The second value is the fraction of the rotation
    energy along that axis: close to 1 for a clean single-axis run.
    """
    w = np.asarray(omega, dtype=float)[moving(omega, min_rate_radps)]
    if len(w) < 3:
        raise ValueError(f"only {len(w)} samples rotate faster than {min_rate_radps} rad/s")
    vals, vecs = np.linalg.eigh(w.T @ w)
    return vecs[:, -1], float(vals[-1] / vals.sum())


@dataclass(frozen=True)
class MountFit:
    rotation: np.ndarray  # R_mount: v_base = R @ v_imu
    residual_deg: list[float]  # per run: angle between R d_imu and the body axis
    full: bool  # True if 3-DOF (>= 2 non-parallel axes); else prior corrected


def mount_from_axes(
    measured_axes_imu: list[np.ndarray],
    body_axes: list[np.ndarray],
    prior: np.ndarray | None = None,
    min_separation_deg: float = 20.0,
) -> MountFit:
    """IMU mounting from rotation axes measured in the IMU frame.

    ``measured_axes_imu[i]`` is the rotation axis seen by the IMU during a run
    about the known body axis ``body_axes[i]`` (e.g. x for a roll cradle, z
    for a turntable). Axis signs are resolved against ``prior`` (the CAD
    mounting, identity if not given).

    With two or more non-parallel axes the full rotation is fitted (Wahba,
    with the cross products added so two axes suffice). With one axis only
    two of the three angles are observable: the smallest correction of
    ``prior`` that maps the measured axis onto the body axis is returned.
    """
    R0 = np.eye(3) if prior is None else np.asarray(prior, dtype=float)
    meas, body = [], []
    for d, e in zip(measured_axes_imu, body_axes):
        d = np.asarray(d, dtype=float) / np.linalg.norm(d)
        e = np.asarray(e, dtype=float) / np.linalg.norm(e)
        if np.dot(R0 @ d, e) < 0:
            d = -d
        meas.append(d)
        body.append(e)

    full = False
    for i in range(len(body)):
        for j in range(i + 1, len(body)):
            ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(body[i], body[j]))))))
            full = full or ang >= min_separation_deg

    if full:
        a, b = list(meas), list(body)
        for i in range(len(body)):
            for j in range(i + 1, len(body)):
                a.append(np.cross(meas[i], meas[j]))
                b.append(np.cross(body[i], body[j]))
        R = rotation_fit(np.array(a), np.array(b))
    else:
        R = _align_vectors(R0 @ meas[0], body[0]) @ R0
    residual = [math.degrees(math.acos(min(1.0, float(np.dot(R @ d, e))))) for d, e in zip(meas, body)]
    return MountFit(R, residual, full)


# ---------------------------------------------------------------------------
# Left vs right
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RelativeFit:
    rotation: np.ndarray  # R_rl: omega_right = R_rl @ omega_left (IMU frames)
    residual_rms_radps: float
    samples: int


def interpolate(t_src: np.ndarray, x_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Per-column linear interpolation of (N, k) ``x_src`` onto ``t_dst``."""
    x_src = np.asarray(x_src, dtype=float)
    return np.column_stack([np.interp(t_dst, t_src, x_src[:, k]) for k in range(x_src.shape[1])])


def relative_rotation(
    t_left: np.ndarray,
    w_left: np.ndarray,
    t_right: np.ndarray,
    w_right: np.ndarray,
    min_rate_radps: float = 0.2,
    right_offset_s: float = 0.0,
) -> RelativeFit:
    """Rotation between the two IMU frames from simultaneous angular velocity.

    The right IMU is resampled onto the left stamps after shifting its stamps
    by ``right_offset_s`` (from :func:`estimate_time_offset`). Only samples
    rotating faster than ``min_rate_radps`` on both are used, so gyro bias and
    noise at rest do not dominate. The vehicle must rotate about at least two
    different axes during the recording, else the rotation about the single
    axis is not observable.

    With the mountings: ``R_mount_right = R_mount_left @ R_rl.T``.
    """
    t_r = np.asarray(t_right, dtype=float) + right_offset_s
    t_l = np.asarray(t_left, dtype=float)
    inside = (t_l >= t_r[0]) & (t_l <= t_r[-1])
    wl = np.asarray(w_left, dtype=float)[inside]
    wr = interpolate(t_r, w_right, t_l[inside])
    use = moving(wl, min_rate_radps) & moving(wr, min_rate_radps)
    if use.sum() < 10:
        raise ValueError(f"only {int(use.sum())} overlapping samples rotate faster than {min_rate_radps} rad/s")
    R = rotation_fit(wl[use], wr[use])
    resid = wr[use] - wl[use] @ R.T
    return RelativeFit(R, float(np.sqrt(np.mean(np.sum(resid**2, axis=1)))), int(use.sum()))


def axis_spread(omega: np.ndarray, min_rate_radps: float) -> float:
    """Smallest / largest eigenvalue of ``sum w w^T`` of the moving samples.

    Close to 0 means the recording rotated about (nearly) one axis only and
    the relative rotation is poorly determined; aim for > 0.05.
    """
    w = np.asarray(omega, dtype=float)[moving(omega, min_rate_radps)]
    vals = np.linalg.eigvalsh(w.T @ w)
    return float(vals[1] / vals[-1]) if vals[-1] > 0 else 0.0


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def estimate_time_offset(
    t_a: np.ndarray,
    x_a: np.ndarray,
    t_b: np.ndarray,
    x_b: np.ndarray,
    max_lag_s: float = 0.5,
    dt_s: float = 0.001,
) -> tuple[float, float]:
    """Offset to add to ``t_b`` so signal ``b`` lines up with ``a``.

    ``x_a`` / ``x_b`` are 1-D signals (use the angular-rate magnitude, which is
    the same for both IMUs whatever their mounting). Both are resampled on a
    common ``dt_s`` grid, mean-removed and cross-correlated over
    +-``max_lag_s``; the peak is refined with a parabola. Returns
    ``(offset_s, peak_correlation)`` (correlation in [-1, 1]; below ~0.8 the
    recording had too little motion).
    """
    t0 = max(t_a[0], t_b[0]) + max_lag_s
    t1 = min(t_a[-1], t_b[-1]) - max_lag_s
    if t1 - t0 < 4 * max_lag_s:
        raise ValueError("recordings overlap too little for the requested max lag")
    grid = np.arange(t0, t1, dt_s)
    a = np.interp(grid, t_a, x_a)
    a = a - a.mean()
    n_lag = int(round(max_lag_s / dt_s))
    lags = np.arange(-n_lag, n_lag + 1)
    corr = np.empty(len(lags))
    for i, k in enumerate(lags):
        # b sampled at grid - shift, so b(t - shift) is compared with a(t).
        b = np.interp(grid - k * dt_s, t_b, x_b)
        b = b - b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        corr[i] = float(a @ b / denom) if denom > 0 else 0.0
    i = int(np.argmax(corr))
    frac = 0.0
    if 0 < i < len(corr) - 1:
        y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    # Peak at shift s: b sampled at (t - s) matches a(t), i.e. b's stamps are
    # late by -s, so adding s to b's stamps aligns them.
    return float((lags[i] + frac) * dt_s), float(corr[i])


@dataclass(frozen=True)
class IntervalStats:
    samples: int
    rate_hz: float  # 1 / median interval
    median_s: float
    p01_s: float
    p99_s: float
    max_s: float
    std_s: float
    gaps: int  # intervals > gap_factor * median
    bursts: int  # intervals < median / gap_factor (samples arriving together)


def interval_stats(stamps: np.ndarray, gap_factor: float = 3.0) -> IntervalStats:
    """Sample-interval statistics of a stamp series [s]."""
    dt = np.diff(np.sort(np.asarray(stamps, dtype=float)))
    if len(dt) == 0:
        raise ValueError("need at least two stamps")
    med = float(np.median(dt))
    return IntervalStats(
        samples=len(dt) + 1,
        rate_hz=1.0 / med if med > 0 else math.inf,
        median_s=med,
        p01_s=float(np.percentile(dt, 1)),
        p99_s=float(np.percentile(dt, 99)),
        max_s=float(dt.max()),
        std_s=float(dt.std()),
        gaps=int(np.sum(dt > gap_factor * med)),
        bursts=int(np.sum(dt < med / gap_factor)),
    )


# ---------------------------------------------------------------------------
# Noise (Allan-variance results -> filter parameters)
# ---------------------------------------------------------------------------


def lowpass_noise_std(noise_density: float, cutoff_hz: float) -> float:
    """Std of white noise of density ``N`` [unit/sqrt(Hz)] after a first-order low-pass.

    The equivalent noise bandwidth of a first-order low-pass with cutoff
    ``f_c`` is ``pi/2 * f_c``, so ``sigma = N * sqrt(pi/2 * f_c)``. Valid while
    ``f_c`` is well below the IMU's own output bandwidth.
    """
    return noise_density * math.sqrt(0.5 * math.pi * cutoff_hz)
