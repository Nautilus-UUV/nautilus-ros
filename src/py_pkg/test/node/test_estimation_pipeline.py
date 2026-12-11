"""Tier 2 end-to-end test of the Stage 1 estimation chain.

    /imu/left + /imu/right -> imu_prefilter_node -> /imu/filtered ->
    /external/pressure + /init/dive -> salinity_node -> /depth  -> attitude_node
                                                     -> /estimation/attitude

All three nodes run in one executor with a tester that feeds raw sensor data
for a vehicle pitched nose-down 10 deg at 4 m depth, with the right IMU
mounted upside down, and checks the attitude state at the end of the chain.
"""

import math
import time

import numpy as np
import pytest
from nautilus_msgs.msg import AttitudeState, DiveInit
from py_pkg.attitude.attitude_node import AttitudeNode
from py_pkg.imu_prefilter.imu_prefilter import ImuPrefilter
from py_pkg.math_utils import quaternion_to_roll_pitch
from py_pkg.rotation import rpy_to_matrix
from py_pkg.salinity.salinity_node import SalinityNode
from py_pkg.uuv_ros_core import (
    UUVTopics,
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu
from std_msgs.msg import Int32

from _attitude_helpers import specific_force

RHO_G = 1000.0 * 9.806
SURFACE_PA = 98_500.0
PITCH = math.radians(-10.0)
RIGHT_MOUNT = rpy_to_matrix(math.pi, 0.0, 0.0)  # right IMU upside down


class _Tester(Node):
    def __init__(self):
        super().__init__("estimation_pipeline_tester")
        self.received: list[AttitudeState] = []
        self.left = create_publisher_for_topic(self, UUVTopics.IMU_LEFT)
        self.right = create_publisher_for_topic(self, UUVTopics.IMU_RIGHT)
        self.pressure = create_publisher_for_topic(self, UUVTopics.EXTERNAL_PRESSURE)
        self.dive_init = create_publisher_for_topic(self, UUVTopics.DIVE_INIT)
        create_subscription_for_topic(self, UUVTopics.ESTIMATION_ATTITUDE, self.received.append)
        self.k = 0

    def publish_imus(self):
        self.k += 1
        f_base = np.array(specific_force(0.0, PITCH)) + 1e-5 * math.sin(self.k)
        for pub, f in ((self.left, f_base), (self.right, RIGHT_MOUNT.T @ f_base)):
            msg = Imu()
            msg.header.stamp = self.get_clock().now().to_msg()
            a = msg.linear_acceleration
            a.x, a.y, a.z = (float(v) for v in f)
            pub.publish(msg)


@pytest.fixture
def pipeline(tmp_path):
    nodes = [
        ImuPrefilter(
            parameter_overrides=[
                Parameter("calibrate_on_start", value=False),
                Parameter("gyro_bias_file", value=str(tmp_path / "bias.yaml")),
                Parameter("right.mount_rpy_deg", value=[180.0, 0.0, 0.0]),
            ]
        ),
        SalinityNode(),
        AttitudeNode(
            parameter_overrides=[
                Parameter("init_window_s", value=0.1),
                Parameter("publish_rate_hz", value=0.0),
            ]
        ),
    ]
    tester = _Tester()
    executor = SingleThreadedExecutor()
    for n in (*nodes, tester):
        executor.add_node(n)
    try:
        yield executor, tester
    finally:
        for n in (*nodes, tester):
            executor.remove_node(n)
            n.destroy_node()
        executor.shutdown()


def _spin(executor, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.005)


def test_chain_end_to_end(pipeline):
    executor, t = pipeline
    _spin(executor, 0.2)  # discovery

    # At the surface: pressure readings, then the operator's dive init.
    for _ in range(10):
        t.pressure.publish(Int32(data=int(SURFACE_PA)))
        t.publish_imus()
        _spin(executor, 0.01)
    t.dive_init.publish(DiveInit(surface_pressure_pa=101_325.0))
    _spin(executor, 0.05)

    # Now at 4 m.
    for _ in range(60):
        t.pressure.publish(Int32(data=int(SURFACE_PA + 4.0 * RHO_G)))
        t.publish_imus()
        _spin(executor, 0.01)

    assert t.received, "no /estimation/attitude published"
    last = t.received[-1]
    q = last.orientation
    roll, pitch = quaternion_to_roll_pitch(q.x, q.y, q.z, q.w)
    assert math.degrees(roll) == pytest.approx(0.0, abs=0.5)
    assert math.degrees(pitch) == pytest.approx(-10.0, abs=0.5)
    assert last.depth_m == pytest.approx(4.0, abs=0.1)
    assert last.magnetometer_valid is False
