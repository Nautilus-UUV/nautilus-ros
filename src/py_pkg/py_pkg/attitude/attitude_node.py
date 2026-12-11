"""attitude_node: fast, low-latency vehicle state for the control loops.

Subscribes:
    /imu/filtered  merged IMU from imu_prefilter_node (base_link, FRD)
    /magnetometer  sensor_msgs/MagneticField (optional; Stage 1 has none)
    /depth         nautilus_msgs/Depth from salinity_node (m, positive down)
Publishes:
    /estimation/attitude  nautilus_msgs/AttitudeState, no covariance

Never consumes /navigation/odometry, so it stays independent of the Stage 2
navigation estimator.

* Roll/pitch: complementary (Mahony) filter, see ``estimators.py``.
* Yaw: gyro-only unless the magnetometer passes the validity checks
  (``magnetometer_valid``); in Stage 1 there is no magnetometer, so yaw drifts
  and consumers must not rely on it.
* Depth and vertical velocity: two-state Kalman filter on /depth only.
  /depth is the depth of the pressure port; with ``pressure_port_offset_m``
  set it is moved to the base_link origin with the current attitude first.
* Freshness: nothing is published until the static alignment (mode INIT) is
  done and a first /depth has arrived; if /depth goes stale the node stops
  publishing instead of repeating cached values. A stale IMU stops publishing
  by itself, since the IMU paces the output.

All parameters are listed in ``PARAMS``; values are set in
``config/estimation.yaml``.
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from nautilus_msgs.msg import AttitudeState
from rclpy.node import Node

from py_pkg.attitude.estimators import (
    AttitudeMode,
    ComplementaryConfig,
    ComplementaryFilter,
    DepthFilterConfig,
    DepthKalmanFilter,
    MagnetometerCalibration,
    MagnetometerValidator,
    MagnetometerValidatorConfig,
    StaticAlignment,
    port_depth_offset,
    tilt_compensated_heading,
)
from py_pkg.math_utils import gravity_to_roll_pitch
from py_pkg.physics import GRAVITY_M_S2
from py_pkg.rotation import rpy_to_matrix
from py_pkg.uuv_ros_core.node_factory import (
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from py_pkg.uuv_ros_core.node_runtime import now_s, spin_node
from py_pkg.uuv_ros_core.params import Param, declare_params
from py_pkg.uuv_ros_core.topics import UUVTopics

NODE_NAME = "attitude_node"

PARAMS = (
    Param("gravity_mps2", GRAVITY_M_S2, "m/s^2", "local gravity, reference for the accel gating"),
    Param("publish_rate_hz", 50.0, "Hz", "max rate of /estimation/attitude; every IMU sample is still integrated. <= 0 publishes every IMU sample"),
    Param("init_window_s", 2.0, "s", "static alignment window at start-up (averages out surface waves)"),
    Param("imu_max_dt_s", 0.1, "s", "IMU gaps longer than this are not integrated (logged instead)"),
    Param("kp", 0.5, "rad/s", "complementary filter: accel correction gain (higher = trust accel more, gyro less)"),
    Param("ki", 0.005, "rad/s^2", "complementary filter: accel integral gain (slow residual gyro-bias trim). 0 disables"),
    Param("accel_gate_low_mps2", 0.2, "m/s^2", "full accel correction while | |a| - g | is below this"),
    Param("accel_gate_high_mps2", 1.0, "m/s^2", "no accel correction once | |a| - g | is above this (linear fade in between)"),
    Param("depth_accel_noise_psd", 0.001, "m^2/s^3", "depth filter process noise: white vertical-acceleration PSD"),
    Param("depth_min_variance_m2", 1.0e-4, "m^2", "floor on the /depth measurement variance"),
    Param("depth_initial_velocity_variance", 0.25, "(m/s)^2", "vertical-velocity variance when the depth filter (re)starts"),
    Param("depth_reset_gate_m", 1.0, "m", "a /depth sample this far from the prediction restarts the depth filter (e.g. surface re-referenced)"),
    Param("depth_max_age_s", 1.0, "s", "stop publishing if the last /depth is older than this"),
    Param("pressure_port_offset_m", [0.0, 0.0, 0.0], "m", "pressure port position in base_link (FRD); /depth is moved to the base_link origin with the current attitude"),
    Param("use_magnetometer", False, "", "use /magnetometer for yaw (false in Stage 1: no magnetometer fitted)"),
    Param("kp_mag", 0.2, "1/s", "yaw correction gain from the magnetometer heading"),
    Param("mag_max_age_s", 0.5, "s", "a magnetometer sample older than this is invalid"),
    Param("mag_declination_deg", 3.0, "deg", "magnetic declination at the site (east positive), from the World Magnetic Model"),
    Param("mag_expected_total_uT", 48.0, "uT", "expected total field strength at the site, from the World Magnetic Model"),
    Param("mag_total_tolerance_uT", 5.0, "uT", "allowed deviation of the measured field strength"),
    Param("mag_expected_inclination_deg", 63.0, "deg", "expected inclination (dip) at the site, positive down, from the World Magnetic Model"),
    Param("mag_inclination_tolerance_deg", 5.0, "deg", "allowed deviation of the measured inclination"),
    Param("mag_min_horizontal_uT", 5.0, "uT", "minimum horizontal field to compute a heading"),
    Param("mag_hard_iron_uT", [0.0, 0.0, 0.0], "uT", "hard-iron offset, magnetometer frame (from calibration)"),
    Param("mag_soft_iron", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "-", "soft-iron matrix, row-major 3x3 (from calibration)"),
    Param("mag_mount_rpy_deg", [0.0, 0.0, 0.0], "deg", "magnetometer mounting: roll, pitch, yaw (ZYX) of its frame in base_link"),
)


class AttitudeNode(Node):
    """Complementary-filter attitude + depth Kalman filter -> /estimation/attitude."""

    def __init__(self, **kwargs):
        super().__init__(NODE_NAME, **kwargs)
        p = declare_params(self, PARAMS)
        self._p = p

        self.filter = ComplementaryFilter(
            ComplementaryConfig(
                kp=p["kp"],
                ki=p["ki"],
                kp_mag=p["kp_mag"],
                accel_gate_low_mps2=p["accel_gate_low_mps2"],
                accel_gate_high_mps2=p["accel_gate_high_mps2"],
                gravity_mps2=p["gravity_mps2"],
            )
        )
        self.alignment = StaticAlignment(p["init_window_s"])
        self.depth_filter = DepthKalmanFilter(
            DepthFilterConfig(
                accel_noise_psd=p["depth_accel_noise_psd"],
                min_measurement_variance_m2=p["depth_min_variance_m2"],
                initial_velocity_variance=p["depth_initial_velocity_variance"],
                reset_gate_m=p["depth_reset_gate_m"],
            )
        )
        self.mag_calibration = MagnetometerCalibration(
            hard_iron=np.array(p["mag_hard_iron_uT"], dtype=float) * 1e-6,
            soft_iron=np.array(p["mag_soft_iron"], dtype=float).reshape(3, 3),
            rotation=rpy_to_matrix(*np.radians(p["mag_mount_rpy_deg"])),
        )
        self.mag_validator = MagnetometerValidator(
            MagnetometerValidatorConfig(
                enabled=p["use_magnetometer"],
                max_age_s=p["mag_max_age_s"],
                expected_total_T=p["mag_expected_total_uT"] * 1e-6,
                total_tolerance_T=p["mag_total_tolerance_uT"] * 1e-6,
                expected_inclination=math.radians(p["mag_expected_inclination_deg"]),
                inclination_tolerance=math.radians(p["mag_inclination_tolerance_deg"]),
                min_horizontal_T=p["mag_min_horizontal_uT"] * 1e-6,
            )
        )
        self._port_offset = np.array(p["pressure_port_offset_m"], dtype=float)
        self._declination = math.radians(p["mag_declination_deg"])
        self._publish_period = 1.0 / p["publish_rate_hz"] if p["publish_rate_hz"] > 0 else 0.0

        self.mode = AttitudeMode.INIT
        self._mag: np.ndarray | None = None
        self._mag_arrival: float | None = None
        self._depth_arrival: float | None = None
        self._last_imu_stamp: float | None = None
        self._last_publish: float | None = None
        self.magnetometer_valid = False

        create_subscription_for_topic(self, UUVTopics.IMU_FILTERED, self._on_imu)
        create_subscription_for_topic(self, UUVTopics.MAGNETOMETER, self._on_mag)
        create_subscription_for_topic(self, UUVTopics.DEPTH, self._on_depth)
        self._pub = create_publisher_for_topic(self, UUVTopics.ESTIMATION_ATTITUDE)

        self.get_logger().info(
            f"attitude node started: {UUVTopics.IMU_FILTERED} + {UUVTopics.MAGNETOMETER} + "
            f"{UUVTopics.DEPTH} -> {UUVTopics.ESTIMATION_ATTITUDE} "
            f"(magnetometer {'on' if p['use_magnetometer'] else 'off'})"
        )

    # ------------------------------------------------------------------ inputs

    def _on_mag(self, msg) -> None:
        f = msg.magnetic_field
        self._mag = self.mag_calibration.apply(np.array([f.x, f.y, f.z]))
        self._mag_arrival = now_s(self)

    def _on_depth(self, msg) -> None:
        now = now_s(self)
        depth = float(msg.depth_m) - port_depth_offset(self.filter.q, self._port_offset)
        self.depth_filter.update(now, depth, float(msg.variance))
        self._depth_arrival = now

    def _heading(self, now: float, roll: float, pitch: float) -> float | None:
        """Magnetometer heading if the latest sample is valid, else None."""
        age = math.inf if self._mag_arrival is None else now - self._mag_arrival
        self.magnetometer_valid = self.mag_validator.valid(self._mag, age, roll, pitch)
        if not self.magnetometer_valid:
            return None
        return tilt_compensated_heading(self._mag, roll, pitch, self._declination)

    def _on_imu(self, msg) -> None:
        now = now_s(self)
        stamp = (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9) or now
        accel = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        gyro = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])

        if self.mode is AttitudeMode.INIT:
            self._align(now, stamp, accel)
            return

        dt = stamp - self._last_imu_stamp
        self._last_imu_stamp = stamp
        roll, pitch, _ = self.filter.rpy()
        heading = self._heading(now, roll, pitch)
        self._set_mode(AttitudeMode.NOMINAL if heading is not None else AttitudeMode.MAG_INVALID)
        if 0.0 < dt <= self._p["imu_max_dt_s"]:
            self.filter.update(gyro, accel, dt, heading)
        else:
            self.get_logger().warning(
                f"IMU time step {dt:.3f} s not integrated", throttle_duration_sec=5.0
            )
        self._publish(now, msg.header.stamp, gyro)

    def _align(self, now: float, stamp: float, accel: np.ndarray) -> None:
        # Roll/pitch for the heading check come from the accel itself here.
        roll, pitch = gravity_to_roll_pitch(*accel)
        result = self.alignment.feed(stamp, accel, self._heading(now, roll, pitch))
        if result is None:
            return
        roll, pitch, yaw = result
        self.filter.initialize(roll, pitch, 0.0 if yaw is None else yaw)
        self._last_imu_stamp = stamp
        self.get_logger().info(
            f"static alignment done: roll {math.degrees(roll):.1f} deg, pitch "
            f"{math.degrees(pitch):.1f} deg, yaw "
            + (f"{math.degrees(yaw):.1f} deg (magnetometer)" if yaw is not None else "0 (no magnetometer)")
        )
        self._set_mode(AttitudeMode.NOMINAL if yaw is not None else AttitudeMode.MAG_INVALID)

    def _set_mode(self, mode: AttitudeMode) -> None:
        if mode is not self.mode:
            reason = f" ({self.mag_validator.reason})" if mode is AttitudeMode.MAG_INVALID else ""
            self.get_logger().info(f"mode {self.mode.value} -> {mode.value}{reason}")
            self.mode = mode

    # ------------------------------------------------------------------ output

    def _publish(self, now: float, stamp_msg, gyro: np.ndarray) -> None:
        if self._depth_arrival is None:
            self.get_logger().warning("waiting for first /depth", throttle_duration_sec=5.0)
            return
        if now - self._depth_arrival > self._p["depth_max_age_s"]:
            self.get_logger().error(
                f"/depth stale ({now - self._depth_arrival:.1f} s); not publishing",
                throttle_duration_sec=2.0,
            )
            return
        if self._last_publish is not None and now - self._last_publish < self._publish_period:
            return
        self._last_publish = now

        depth, velocity = self.depth_filter.predict(now)
        out = AttitudeState()
        out.header.stamp = stamp_msg
        out.header.frame_id = "odom"
        q = self.filter.q
        out.orientation.x, out.orientation.y, out.orientation.z, out.orientation.w = (float(v) for v in q)
        w = out.angular_velocity_radps
        w.x, w.y, w.z = (float(v) for v in gyro)
        out.depth_m = depth
        out.vertical_velocity_mps = velocity
        out.magnetometer_valid = self.magnetometer_valid
        self._pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = AttitudeNode()
    spin_node(node)


if __name__ == "__main__":
    main()
