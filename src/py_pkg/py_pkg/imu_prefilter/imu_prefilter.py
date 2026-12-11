#!/usr/bin/env python3
"""imu_prefilter_node: bias and noise handling for the two BMI088 IMUs.

Subscribes ``/imu/left`` and ``/imu/right`` (raw sensor_msgs/Imu, IMU frames),
publishes one merged, bias-corrected, low-passed stream on ``/imu/filtered``
in ``base_link`` (FRD: x forward, y right, z down).

Chain per IMU (see ``processing.py``): bench accel calibration -> gyro bias ->
rotate into base_link -> low-pass -> plausibility checks. Healthy IMUs are then
averaged; a flagged IMU is dropped (mode DEGRADED).

Gyro bias: averaged while the vehicle is static on solid ground (mode
CALIBRATING, at start-up and on the ``~/calibrate_gyro`` service), then stored
in ``gyro_bias_file`` so a node restart keeps it. Until a new static window has
been captured the stored bias (else the ``<side>.gyro_bias`` parameter) applies.

All parameters are listed in ``PARAMS`` below; values are set in
``config/estimation.yaml`` and ``config/sensor_calibration.yaml``.
"""

from __future__ import annotations

import datetime
import math
import os

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_srvs.srv import Trigger

from py_pkg.calib.imu_alignment import lowpass_noise_std
from py_pkg.imu_prefilter.processing import (
    FusionConfig,
    GyroBiasCalibrator,
    ImuCalibration,
    ImuChannel,
    ImuFusion,
    PlausibilityConfig,
    PrefilterMode,
)
from py_pkg.physics import GRAVITY_M_S2
from py_pkg.rotation import rpy_to_matrix
from py_pkg.uuv_ros_core.node_factory import (
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from py_pkg.uuv_ros_core.node_runtime import now_s, spin_node
from py_pkg.uuv_ros_core.params import Param, declare_params
from py_pkg.uuv_ros_core.topics import UUVTopics

NODE_NAME = "imu_prefilter_node"
SIDES = ("left", "right")
SIDE_TOPICS = {"left": UUVTopics.IMU_LEFT, "right": UUVTopics.IMU_RIGHT}

COMMON_PARAMS = (
    Param("frame_id", "base_link", "", "frame_id stamped on /imu/filtered"),
    Param("gravity_mps2", GRAVITY_M_S2, "m/s^2", "local gravity, used by the plausibility and static checks"),
    Param("lowpass_cutoff_hz", 5.0, "Hz", "first-order low-pass cutoff on accel and gyro; keep well above the ACU control bandwidth. <= 0 disables"),
    Param("max_gap_s", 0.5, "s", "a gap between two samples of one IMU longer than this restarts its low-pass"),
    Param("max_input_age_s", 0.2, "s", "an IMU whose last sample is older than this is treated as missing"),
    Param("disagreement_accel_mps2", 0.5, "m/s^2", "left/right accel difference (base_link, filtered) above which the IMUs disagree"),
    Param("disagreement_gyro_radps", 0.05, "rad/s", "left/right gyro difference (base_link, filtered) above which the IMUs disagree"),
    Param("accel_range_g", 24.0, "g", "accel measurement range configured on the BMI088 (3, 6, 12 or 24)"),
    Param("gyro_range_dps", 2000.0, "deg/s", "gyro measurement range configured on the BMI088 (125 .. 2000)"),
    Param("saturation_fraction", 0.98, "-", "a raw value at or above this fraction of the range counts as saturated"),
    Param("stuck_samples", 50, "samples", "this many identical consecutive raw samples flag the IMU as stuck"),
    Param("accel_norm_tolerance_mps2", 3.0, "m/s^2", "filtered accel norm further than this from g flags the IMU as implausible"),
    Param("calibrate_on_start", True, "", "start in CALIBRATING and capture the gyro bias once the vehicle is static"),
    Param("gyro_bias_window_s", 10.0, "s", "length of the static window the gyro bias is averaged over"),
    Param("gyro_bias_timeout_s", 120.0, "s", "give up calibrating after this long and keep the stored bias. <= 0 waits forever"),
    Param("static_accel_norm_tolerance_mps2", 0.3, "m/s^2", "static check: mean accel norm within this of g"),
    Param("static_accel_norm_std_max_mps2", 0.05, "m/s^2", "static check: max std of the accel norm over the window"),
    Param("static_gyro_std_max_radps", 0.01, "rad/s", "static check: max std of each gyro axis over the window"),
    Param("gyro_bias_file", "~/.ros/nautilus/imu_gyro_bias.yaml", "", "file the captured gyro bias is stored in and loaded from at start-up"),
)


def _side_params(side: str) -> tuple[Param, ...]:
    return (
        Param(f"{side}.accel_bias", [0.0, 0.0, 0.0], "m/s^2", f"{side} IMU accel bias, IMU frame, from bench calibration"),
        Param(f"{side}.accel_scale", [1.0, 1.0, 1.0], "-", f"{side} IMU accel scale factor per axis, applied after the bias"),
        Param(f"{side}.gyro_bias", [0.0, 0.0, 0.0], "rad/s", f"{side} IMU gyro bias used until one is captured or loaded from gyro_bias_file"),
        Param(f"{side}.mount_rpy_deg", [0.0, 0.0, 0.0], "deg", f"{side} IMU mounting: roll, pitch, yaw (ZYX) of the IMU frame in base_link; yaw needs the dynamic test"),
        Param(f"{side}.accel_noise_std_mps2", 0.01, "m/s^2", f"{side} IMU accel noise std after the low-pass (fills the output covariance)"),
        Param(f"{side}.gyro_noise_std_radps", 0.003, "rad/s", f"{side} IMU gyro noise std after the low-pass (fills the output covariance)"),
        # Allan-variance results. Record only: the node logs the std they
        # predict after the low-pass next to the configured *_noise_std.
        Param(f"{side}.accel_noise_density", 0.0, "m/s^2/sqrt(Hz)", f"{side} IMU accel white-noise density (Allan deviation at tau = 1 s). 0 = not measured"),
        Param(f"{side}.gyro_noise_density", 0.0, "rad/s/sqrt(Hz)", f"{side} IMU gyro white-noise density (angle random walk). 0 = not measured"),
        Param(f"{side}.accel_random_walk", 0.0, "m/s^3/sqrt(Hz)", f"{side} IMU accel bias random walk (Allan deviation slope +1/2, at tau = 3 s). 0 = not measured"),
        Param(f"{side}.gyro_random_walk", 0.0, "rad/s^2/sqrt(Hz)", f"{side} IMU gyro bias random walk (Allan deviation slope +1/2, at tau = 3 s). 0 = not measured"),
    )


PARAMS = COMMON_PARAMS + tuple(p for side in SIDES for p in _side_params(side))


def load_gyro_bias_file(path: str) -> dict[str, np.ndarray]:
    """Read ``{side: bias}`` from the bias file; missing/invalid file -> {}."""
    try:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    out = {}
    for side in SIDES:
        bias = (data.get(side) or {}).get("gyro_bias")
        if isinstance(bias, list) and len(bias) == 3:
            out[side] = np.array(bias, dtype=float)
    return out


def save_gyro_bias_file(path: str, biases: dict[str, np.ndarray]) -> None:
    """Merge ``biases`` into the bias file (sides not given are kept)."""
    data = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            data = {}
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    for side, bias in biases.items():
        data[side] = {"gyro_bias": [float(b) for b in bias], "captured_utc": stamp}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write("# Gyro bias captured by imu_prefilter_node (rad/s, IMU frame).\n")
        yaml.safe_dump(data, f, sort_keys=True)
    os.replace(tmp, path)


def _stamp_s(msg: Imu, fallback: float) -> float:
    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    return t if t > 0.0 else fallback


class ImuPrefilter(Node):
    """Bias/noise handling and merging of the left and right BMI088 IMUs."""

    def __init__(self, **kwargs):
        super().__init__(NODE_NAME, **kwargs)
        p = declare_params(self, PARAMS)
        self._p = p
        self._bias_file = os.path.expanduser(p["gyro_bias_file"])
        stored = load_gyro_bias_file(self._bias_file)

        plausibility = PlausibilityConfig(
            accel_range_mps2=p["accel_range_g"] * p["gravity_mps2"],
            gyro_range_radps=math.radians(p["gyro_range_dps"]),
            saturation_fraction=p["saturation_fraction"],
            stuck_samples=p["stuck_samples"],
            accel_norm_tolerance_mps2=p["accel_norm_tolerance_mps2"],
            gravity_mps2=p["gravity_mps2"],
        )
        self.channels: dict[str, ImuChannel] = {}
        self._calibrators: dict[str, GyroBiasCalibrator] = {}
        for side in SIDES:
            calib = ImuCalibration(
                accel_bias=np.array(p[f"{side}.accel_bias"], dtype=float),
                accel_scale=np.array(p[f"{side}.accel_scale"], dtype=float),
                gyro_bias=stored.get(side, np.array(p[f"{side}.gyro_bias"], dtype=float)),
                rotation=rpy_to_matrix(*np.radians(p[f"{side}.mount_rpy_deg"])),
                accel_noise_var=p[f"{side}.accel_noise_std_mps2"] ** 2,
                gyro_noise_var=p[f"{side}.gyro_noise_std_radps"] ** 2,
            )
            self.channels[side] = ImuChannel(
                side, calib, plausibility, p["lowpass_cutoff_hz"], p["max_gap_s"]
            )
            self._calibrators[side] = GyroBiasCalibrator(
                window_s=p["gyro_bias_window_s"],
                accel_norm_tolerance_mps2=p["static_accel_norm_tolerance_mps2"],
                accel_norm_std_max_mps2=p["static_accel_norm_std_max_mps2"],
                gyro_std_max_radps=p["static_gyro_std_max_radps"],
                gravity_mps2=p["gravity_mps2"],
            )
            self._log_noise_prediction(side, p)
            source = "bias file" if side in stored else "parameter"
            self.get_logger().info(
                f"{side} gyro bias from {source}: {np.round(calib.gyro_bias, 5).tolist()} rad/s"
            )

        self.fusion = ImuFusion(
            [self.channels[s] for s in SIDES],
            FusionConfig(
                max_input_age_s=p["max_input_age_s"],
                disagreement_accel_mps2=p["disagreement_accel_mps2"],
                disagreement_gyro_radps=p["disagreement_gyro_radps"],
            ),
        )

        self.calibrating = False
        self._calib_start: float | None = None
        self._captured: dict[str, np.ndarray] = {}
        if p["calibrate_on_start"]:
            self.start_calibration()

        self.mode: PrefilterMode | None = None
        self._faults_logged: dict[str, set[str]] = {s: set() for s in SIDES}
        self._disagreement_logged = False

        for side in SIDES:
            create_subscription_for_topic(
                self, SIDE_TOPICS[side], lambda msg, s=side: self._on_imu(s, msg)
            )
        self.pub = create_publisher_for_topic(self, UUVTopics.IMU_FILTERED)
        self.create_service(Trigger, "~/calibrate_gyro", self._on_calibrate_srv)

        self.get_logger().info(
            f"IMU prefilter started: {UUVTopics.IMU_LEFT} + {UUVTopics.IMU_RIGHT} -> "
            f"{UUVTopics.IMU_FILTERED} (cutoff {p['lowpass_cutoff_hz']} Hz)"
        )

    def _log_noise_prediction(self, side: str, p: dict) -> None:
        """Compare the configured noise std with the one the Allan noise density predicts."""
        cutoff = p["lowpass_cutoff_hz"]
        for kind, std_name, unit in (("accel", "accel_noise_std_mps2", "m/s^2"), ("gyro", "gyro_noise_std_radps", "rad/s")):
            density = p[f"{side}.{kind}_noise_density"]
            if density <= 0.0 or cutoff <= 0.0:
                continue
            predicted = lowpass_noise_std(density, cutoff)
            self.get_logger().info(
                f"{side} {kind} noise std: configured {p[f'{side}.{std_name}']:.4g} {unit}, "
                f"predicted from noise density at {cutoff:g} Hz {predicted:.4g} {unit} (sensor at rest, no vibration)"
            )

    # ------------------------------------------------------------------ calib

    def start_calibration(self) -> None:
        self.calibrating = True
        self._calib_start = None  # set by the first sample, in its clock
        self._captured = {}
        for c in self._calibrators.values():
            c.reset()
        self.get_logger().info(
            f"gyro bias calibration started: keep the vehicle still on solid ground "
            f"for {self._p['gyro_bias_window_s']:.0f} s"
        )

    def _on_calibrate_srv(self, _request, response):
        self.start_calibration()
        response.success = True
        response.message = "gyro bias calibration started"
        return response

    def _feed_calibration(self, side: str, stamp: float, now: float, msg: Imu) -> None:
        if self._calib_start is None:
            self._calib_start = now
        if side not in self._captured:
            channel = self.channels[side]
            accel = channel.corrected_accel(_vec(msg.linear_acceleration))
            bias = self._calibrators[side].feed(stamp, accel, _vec(msg.angular_velocity))
            if bias is not None:
                self._captured[side] = bias
                self.get_logger().info(
                    f"{side} gyro bias captured: {np.round(bias, 5).tolist()} rad/s"
                )

        timeout = self._p["gyro_bias_timeout_s"]
        timed_out = timeout > 0.0 and now - self._calib_start > timeout
        if len(self._captured) == len(SIDES) or timed_out:
            self._finish_calibration(timed_out)

    def _finish_calibration(self, timed_out: bool) -> None:
        self.calibrating = False
        for side, bias in self._captured.items():
            self.channels[side].calibration.gyro_bias = bias
        if self._captured:
            try:
                save_gyro_bias_file(self._bias_file, self._captured)
            except OSError as e:
                self.get_logger().error(f"could not write {self._bias_file}: {e}")
        missing = [s for s in SIDES if s not in self._captured]
        if timed_out and missing:
            self.get_logger().warning(
                f"gyro bias calibration timed out (vehicle not static?); keeping the "
                f"previous bias for: {', '.join(missing)}"
            )
        else:
            self.get_logger().info(f"gyro bias calibration done, saved to {self._bias_file}")

    # ------------------------------------------------------------------ data

    def _on_imu(self, side: str, msg: Imu) -> None:
        now = now_s(self)
        stamp = _stamp_s(msg, now)
        if self.calibrating:
            self._feed_calibration(side, stamp, now, msg)

        channel = self.channels[side]
        channel.process(stamp, now, _vec(msg.linear_acceleration), _vec(msg.angular_velocity))
        fused = self.fusion.on_sample(channel, now)
        self._log_state(now)
        if fused is None:
            return

        out = Imu()
        out.header.stamp = Time(nanoseconds=int(round(fused.stamp * 1e9))).to_msg()
        out.header.frame_id = self._p["frame_id"]
        out.orientation_covariance[0] = -1.0  # REP-145: no orientation estimate
        a, w = out.linear_acceleration, out.angular_velocity
        a.x, a.y, a.z = (float(v) for v in fused.accel)
        w.x, w.y, w.z = (float(v) for v in fused.gyro)
        for i in (0, 4, 8):
            out.linear_acceleration_covariance[i] = fused.accel_var
            out.angular_velocity_covariance[i] = fused.gyro_var
        self.pub.publish(out)

    def _log_state(self, now: float) -> None:
        mode = self.fusion.mode(now, self.calibrating)
        if mode != self.mode:
            text = f"mode {self.mode.value if self.mode else '-'} -> {mode.value}"
            # Separate call sites: rclpy refuses to change one site's severity.
            if mode is PrefilterMode.FAULT:
                self.get_logger().error(text)
            else:
                self.get_logger().info(text)
            self.mode = mode
        for side, ch in self.channels.items():
            if ch.faults != self._faults_logged[side]:
                if ch.faults:
                    self.get_logger().warning(f"{side} IMU flagged: {', '.join(sorted(ch.faults))}")
                else:
                    self.get_logger().info(f"{side} IMU plausible again")
                self._faults_logged[side] = set(ch.faults)
        if self.fusion.disagreement != self._disagreement_logged:
            if self.fusion.disagreement:
                self.get_logger().warning(
                    "left/right IMUs disagree but both pass the plausibility checks; "
                    "still averaging both"
                )
            self._disagreement_logged = self.fusion.disagreement


def _vec(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=float)


def main():
    rclpy.init()
    node = ImuPrefilter()
    spin_node(node)


if __name__ == "__main__":
    main()
