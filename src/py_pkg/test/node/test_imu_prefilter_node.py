"""Tier 2 in-process rclpy tests for the imu_prefilter_node.

The tester publishes raw /imu/left and /imu/right and reads /imu/filtered.

Contracts pinned here:
* output in base_link: per-IMU mounting rotation applied, healthy IMUs averaged;
* an implausible IMU is dropped and the other one carries the output;
* the gyro bias captured in a static window is subtracted and stored in the
  bias file; a new node loads it from there;
* the ~/calibrate_gyro service exists.
"""

import math

import numpy as np
import pytest
import yaml
from py_pkg.imu_prefilter.imu_prefilter import ImuPrefilter, load_gyro_bias_file
from py_pkg.imu_prefilter.processing import PrefilterMode
from py_pkg.physics import GRAVITY_M_S2 as G
from py_pkg.uuv_ros_core import (
    UUVTopics,
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu

from conftest import NodeHarness


class _PrefilterTester(Node):
    def __init__(self):
        super().__init__("imu_prefilter_tester")
        self.received: list[Imu] = []
        self.pubs = {
            "left": create_publisher_for_topic(self, UUVTopics.IMU_LEFT),
            "right": create_publisher_for_topic(self, UUVTopics.IMU_RIGHT),
        }
        create_subscription_for_topic(self, UUVTopics.IMU_FILTERED, self.received.append)
        self._k = 0

    def publish(self, side, accel=(0.0, 0.0, -G), gyro=(0.0, 0.0, 0.0)):
        # Tiny varying jitter so the "stuck" check does not trip.
        self._k += 1
        jitter = 1e-5 * math.sin(self._k)
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"imu_{side}_link"
        a, w = msg.linear_acceleration, msg.angular_velocity
        a.x, a.y, a.z = (float(v) + jitter for v in accel)
        w.x, w.y, w.z = (float(v) + jitter for v in gyro)
        self.pubs[side].publish(msg)


def _harness(tmp_path, **overrides):
    params = {
        "calibrate_on_start": False,
        "gyro_bias_file": str(tmp_path / "bias.yaml"),
        "lowpass_cutoff_hz": 0.0,  # off: assert on exact values
    }
    params.update(overrides)
    plist = [Parameter(k, value=v) for k, v in params.items()]
    return NodeHarness(lambda: ImuPrefilter(parameter_overrides=plist), _PrefilterTester)


@pytest.fixture
def make(tmp_path):
    harnesses = []

    def _make(**overrides):
        h = _harness(tmp_path, **overrides)
        harnesses.append(h)
        h.spin_for(0.1)  # discovery
        return h

    yield _make
    for h in harnesses:
        h.shutdown()


def _run(h, n=20, left=None, right=None):
    left = left or {}
    right = right or {}
    for _ in range(n):
        h.publish("left", **left)
        h.publish("right", **right)
        h.spin_for(0.01)


def _vec(v):
    return np.array([v.x, v.y, v.z])


class TestOutput:
    def test_topics_and_service(self, make):
        h = make()
        subs = {s.topic_name for s in h.node.subscriptions}
        assert {UUVTopics.IMU_LEFT, UUVTopics.IMU_RIGHT} <= subs
        assert UUVTopics.IMU_FILTERED in {p.topic_name for p in h.node.publishers}
        assert any(s.srv_name.endswith("/calibrate_gyro") for s in h.node.services)

    def test_average_in_base_link(self, make):
        h = make()
        _run(h, left={"gyro": (0.02, 0.0, 0.0)}, right={"gyro": (0.04, 0.0, 0.0)})
        h.spin_until(lambda: len(h.received) > 5)
        out = h.received[-1]
        assert out.header.frame_id == "base_link"
        assert out.orientation_covariance[0] == -1.0
        assert out.angular_velocity.x == pytest.approx(0.03, abs=1e-3)
        assert h.node.mode is PrefilterMode.RUNNING

    def test_mounting_rotation_applied(self, make):
        # Right IMU mounted upside down (roll 180 deg): its raw z reads +g.
        h = make(**{"right.mount_rpy_deg": [180.0, 0.0, 0.0]})
        _run(h, right={"accel": (0.0, 0.0, G)})
        h.spin_until(lambda: len(h.received) > 5)
        np.testing.assert_allclose(_vec(h.received[-1].linear_acceleration), [0, 0, -G], atol=1e-3)
        assert h.node.mode is PrefilterMode.RUNNING

    def test_implausible_imu_dropped(self, make):
        h = make()
        _run(h, n=30, left={"accel": (0.0, 0.0, 0.0)}, right={"gyro": (0.05, 0.0, 0.0)})
        h.spin_until(lambda: len(h.received) > 5)
        assert h.node.mode is PrefilterMode.DEGRADED
        assert h.received[-1].angular_velocity.x == pytest.approx(0.05, abs=1e-3)


class TestGyroBias:
    def test_static_capture_saved_and_applied(self, make, tmp_path):
        bias = (0.01, -0.02, 0.003)
        h = make(calibrate_on_start=True, gyro_bias_window_s=0.2)
        assert h.node.calibrating
        _run(h, n=40, left={"gyro": bias}, right={"gyro": bias})
        h.spin_until(lambda: not h.node.calibrating, timeout=2.0)

        stored = load_gyro_bias_file(str(tmp_path / "bias.yaml"))
        for side in ("left", "right"):
            np.testing.assert_allclose(stored[side], bias, atol=1e-4)

        h.received.clear()
        _run(h, n=10, left={"gyro": bias}, right={"gyro": bias})
        h.spin_until(lambda: len(h.received) > 3)
        np.testing.assert_allclose(_vec(h.received[-1].angular_velocity), 0.0, atol=1e-4)

    def test_bias_loaded_from_file_at_start(self, make, tmp_path):
        (tmp_path / "bias.yaml").write_text(
            yaml.safe_dump({"left": {"gyro_bias": [0.05, 0.0, 0.0]}, "right": {"gyro_bias": [0.05, 0.0, 0.0]}})
        )
        h = make()
        _run(h, left={"gyro": (0.05, 0.0, 0.0)}, right={"gyro": (0.05, 0.0, 0.0)})
        h.spin_until(lambda: len(h.received) > 5)
        assert h.received[-1].angular_velocity.x == pytest.approx(0.0, abs=1e-4)

    def test_timeout_keeps_previous_bias(self, make, tmp_path):
        h = make(calibrate_on_start=True, gyro_bias_window_s=0.1, gyro_bias_timeout_s=0.3)
        # Moving: gyro varies a lot, so no window is static.
        for k in range(50):
            g = (0.5 * math.sin(k), 0.0, 0.0)
            h.publish("left", gyro=g)
            h.publish("right", gyro=g)
            h.spin_for(0.01)
        h.spin_until(lambda: not h.node.calibrating, timeout=2.0)
        assert not (tmp_path / "bias.yaml").exists()
