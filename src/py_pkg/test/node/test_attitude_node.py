"""Tier 2 in-process rclpy tests for AttitudeNode.

Black-box: the tester publishes /imu/filtered (a tilted gravity reaction in
base_link, FRD) and /depth (nautilus_msgs/Depth), and asserts on
/estimation/attitude (nautilus_msgs/AttitudeState).

Contracts pinned here:
* nothing is published until the static alignment is done AND a first /depth
  has arrived;
* orientation decodes to the roll/pitch implied by the gravity vector, yaw 0
  and magnetometer_valid false (no magnetometer in Stage 1);
* depth follows /depth; header stamp is the IMU sample's stamp;
* a stale /depth stops the output instead of repeating cached values;
* with ``pressure_port_offset_m`` the depth is that of base_link, not the port.
"""

import math

import pytest
from nautilus_msgs.msg import AttitudeState, Depth
from py_pkg.attitude.attitude_node import AttitudeNode
from py_pkg.math_utils import quaternion_to_roll_pitch, quaternion_to_yaw
from py_pkg.uuv_ros_core import (
    UUVTopics,
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu

from _attitude_helpers import specific_force
from conftest import NodeHarness

OVERRIDES = [
    Parameter("init_window_s", value=0.05),
    Parameter("publish_rate_hz", value=0.0),  # publish on every IMU sample
    Parameter("depth_max_age_s", value=0.3),
]


class _AttitudeTester(Node):
    def __init__(self):
        super().__init__("attitude_node_tester")
        self.received: list[AttitudeState] = []
        self.imu_pub = create_publisher_for_topic(self, UUVTopics.IMU_FILTERED)
        self.depth_pub = create_publisher_for_topic(self, UUVTopics.DEPTH)
        create_subscription_for_topic(self, UUVTopics.ESTIMATION_ATTITUDE, self.received.append)

    def publish_imu(self, roll_deg=0.0, pitch_deg=0.0) -> Imu:
        ax, ay, az = specific_force(math.radians(roll_deg), math.radians(pitch_deg))
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.orientation_covariance[0] = -1.0
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = (
            float(ax),
            float(ay),
            float(az),
        )
        self.imu_pub.publish(msg)
        return msg

    def publish_depth(self, depth_m: float, variance: float = 1e-4) -> None:
        msg = Depth()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.depth_m = depth_m
        msg.variance = variance
        msg.density_source = Depth.DENSITY_DEFAULT
        self.depth_pub.publish(msg)


@pytest.fixture
def h():
    harness = NodeHarness(lambda: AttitudeNode(parameter_overrides=OVERRIDES), _AttitudeTester)
    try:
        yield harness
    finally:
        harness.shutdown()


def _align(h, roll_deg=0.0, pitch_deg=0.0, depth_m=0.0, duration_s=0.2):
    """Feed IMU (+ depth) at ~100 Hz for ``duration_s``."""
    h.spin_for(0.1)  # discovery
    for _ in range(int(duration_s / 0.01)):
        h.publish_imu(roll_deg, pitch_deg)
        h.publish_depth(depth_m)
        h.spin_for(0.01)


def _rpy(msg: AttitudeState):
    q = msg.orientation
    roll, pitch = quaternion_to_roll_pitch(q.x, q.y, q.z, q.w)
    return math.degrees(roll), math.degrees(pitch), math.degrees(quaternion_to_yaw(q.x, q.y, q.z, q.w))


class TestWiring:
    def test_topics(self, h):
        subs = {s.topic_name for s in h.node.subscriptions}
        assert {UUVTopics.IMU_FILTERED, UUVTopics.MAGNETOMETER, UUVTopics.DEPTH} <= subs
        pubs = {p.topic_name for p in h.node.publishers}
        assert UUVTopics.ESTIMATION_ATTITUDE in pubs
        assert UUVTopics.POSITION_ESTIMATION not in pubs


class TestGating:
    def test_nothing_without_depth(self, h):
        h.spin_for(0.1)
        for _ in range(30):
            h.publish_imu()
            h.spin_for(0.01)
        h.spin_for(0.1)
        assert h.received == []

    def test_publishes_after_alignment_and_depth(self, h):
        _align(h)
        h.spin_until(lambda: len(h.received) > 0, timeout=2.0)


class TestOutput:
    def test_attitude_from_gravity(self, h):
        _align(h, roll_deg=8.0, pitch_deg=-15.0, duration_s=0.3)
        h.spin_until(lambda: len(h.received) > 0, timeout=2.0)
        roll, pitch, yaw = _rpy(h.received[-1])
        assert roll == pytest.approx(8.0, abs=0.5)
        assert pitch == pytest.approx(-15.0, abs=0.5)
        assert yaw == pytest.approx(0.0, abs=0.1)
        assert h.received[-1].magnetometer_valid is False

    def test_depth_follows_depth_topic(self, h):
        _align(h, depth_m=3.5, duration_s=0.3)
        h.spin_until(lambda: len(h.received) > 0, timeout=2.0)
        assert h.received[-1].depth_m == pytest.approx(3.5, abs=0.05)

    def test_stamp_is_imu_stamp(self, h):
        _align(h)
        h.spin_until(lambda: len(h.received) > 0, timeout=2.0)
        h.received.clear()
        sent = h.publish_imu()
        h.spin_until(lambda: len(h.received) > 0, timeout=2.0)
        assert h.received[-1].header.stamp == sent.header.stamp

    def test_stale_depth_stops_output(self, h):
        _align(h)
        h.spin_until(lambda: len(h.received) > 0, timeout=2.0)
        h.spin_for(0.5)  # > depth_max_age_s without /depth
        h.received.clear()
        for _ in range(10):
            h.publish_imu()
            h.spin_for(0.01)
        h.spin_for(0.1)
        assert h.received == []


class TestPressurePortLeverArm:
    def test_forward_port_pitched_up_reads_shallower(self):
        """Port 1 m forward, nose up 30 deg: the port is 0.5 m above base_link."""
        overrides = OVERRIDES + [Parameter("pressure_port_offset_m", value=[1.0, 0.0, 0.0])]
        harness = NodeHarness(lambda: AttitudeNode(parameter_overrides=overrides), _AttitudeTester)
        try:
            _align(harness, pitch_deg=30.0, depth_m=3.0, duration_s=0.3)
            harness.spin_until(lambda: len(harness.received) > 0, timeout=2.0)
            # Samples before the alignment were corrected as level (offset 0):
            # the depth filter restarts on the 0.5 m step (depth_reset_gate_m).
            for _ in range(10):
                harness.publish_imu(pitch_deg=30.0)
                harness.publish_depth(3.0)
                harness.spin_for(0.01)
            assert harness.received[-1].depth_m == pytest.approx(3.5, abs=0.05)
        finally:
            harness.shutdown()
