"""Numpy rotation helpers for the estimation front-end.

Conventions (same as ``math_utils``):

* Frames: ``base_link`` is FRD (x forward, y right, z down); the world frame
  ``odom`` is NED (x north, y east, z down).
* Quaternions are ``(x, y, z, w)`` arrays and rotate body -> world:
  ``v_world = R(q) @ v_body``.
* Euler angles are ZYX Tait-Bryan (yaw, then pitch, then roll), matching
  ``math_utils.rpy_to_quaternion`` / ``quaternion_to_roll_pitch``.
"""

from __future__ import annotations

import math

import numpy as np

from py_pkg.math_utils import quaternion_to_roll_pitch, quaternion_to_yaw, rpy_to_quaternion


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return np.array(rpy_to_quaternion(roll, pitch, yaw), dtype=float)


def rpy_from_quat(q: np.ndarray) -> tuple[float, float, float]:
    roll, pitch = quaternion_to_roll_pitch(*q)
    return roll, pitch, quaternion_to_yaw(*q)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Body -> world rotation matrix of unit quaternion ``q`` (x, y, z, w)."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return quat_to_matrix(quat_from_rpy(roll, pitch, yaw))


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a ⊗ b`` of (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def integrate_body_rate(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    """Propagate body->world ``q`` by body angular rate ``omega_body`` over ``dt``.

    Exact for a constant rate over the step (rotation-vector exponential), then
    re-normalised so rounding can't drift the quaternion off unit length.
    """
    angle = float(np.linalg.norm(omega_body)) * dt
    if angle < 1e-12:
        return q
    axis = omega_body / np.linalg.norm(omega_body)
    half = 0.5 * angle
    dq = np.array([*(axis * math.sin(half)), math.cos(half)])
    out = quat_multiply(q, dq)
    return out / np.linalg.norm(out)


def wrap_pi(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
