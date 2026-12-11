"""Tier 2 in-process rclpy tests for salinity_node.

The tester publishes /external/pressure (Int32, absolute Pa) and /init/dive,
and reads /depth and /water/density.

Contracts pinned here:
* before /init/dive: depth against the standard atmosphere, large variance;
* at /init/dive the surface reference is the node's own recent readings
  (falls back to the message value without usable readings);
* depth = (p - p_surface) / (rho g), DEFAULT density source;
* /water/density carries the default density.
"""

import pytest
from nautilus_msgs.msg import Depth, DiveInit, Float32Stamped
from py_pkg.physics import ATMOSPHERIC_PRESSURE_PA
from py_pkg.salinity.salinity_node import SalinityNode
from py_pkg.uuv_ros_core import (
    UUVTopics,
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Int32

from conftest import NodeHarness

RHO_G = 1000.0 * 9.806  # defaults: fresh water, gravity_mps2


class _SalinityTester(Node):
    def __init__(self):
        super().__init__("salinity_node_tester")
        self.depths: list[Depth] = []
        self.densities: list[Float32Stamped] = []
        self.pressure_pub = create_publisher_for_topic(self, UUVTopics.EXTERNAL_PRESSURE)
        self.dive_init_pub = create_publisher_for_topic(self, UUVTopics.DIVE_INIT)
        create_subscription_for_topic(self, UUVTopics.DEPTH, self.depths.append)
        create_subscription_for_topic(self, UUVTopics.WATER_DENSITY, self.densities.append)

    def publish_pressure(self, pa: float) -> None:
        self.pressure_pub.publish(Int32(data=int(pa)))

    def publish_dive_init(self, surface_pa: float) -> None:
        msg = DiveInit()
        msg.surface_pressure_pa = float(surface_pa)
        self.dive_init_pub.publish(msg)


@pytest.fixture
def h():
    overrides = [
        Parameter("density_publish_period_s", value=0.05),
        # Off: the tests step the pressure by metres in one sample (the gate
        # has its own Tier 1 tests).
        Parameter("pressure_outlier_gate_pa", value=0.0),
    ]
    harness = NodeHarness(lambda: SalinityNode(parameter_overrides=overrides), _SalinityTester)
    harness.spin_for(0.1)  # discovery
    try:
        yield harness
    finally:
        harness.shutdown()


def _pressure(h, pa, n=1):
    for _ in range(n):
        h.publish_pressure(pa)
        h.spin_for(0.02)


def test_topics(h):
    subs = {s.topic_name for s in h.node.subscriptions}
    assert {UUVTopics.EXTERNAL_PRESSURE, UUVTopics.EXTERNAL_TEMPERATURE, UUVTopics.DIVE_INIT} <= subs
    pubs = {p.topic_name for p in h.node.publishers}
    assert {UUVTopics.DEPTH, UUVTopics.WATER_DENSITY} <= pubs


def test_unreferenced_depth(h):
    _pressure(h, ATMOSPHERIC_PRESSURE_PA + 2 * RHO_G)
    h.spin_until(lambda: h.depths)
    d = h.depths[-1]
    assert d.depth_m == pytest.approx(2.0, abs=1e-3)
    assert d.variance == pytest.approx(100.0)
    assert d.density_source == Depth.DENSITY_DEFAULT


def test_surface_from_own_readings(h):
    _pressure(h, 98_000, n=10)
    h.publish_dive_init(101_325.0)  # message value differs: own readings win
    h.spin_for(0.1)
    h.depths.clear()
    _pressure(h, 98_000 + 5 * RHO_G)
    h.spin_until(lambda: h.depths)
    assert h.depths[-1].depth_m == pytest.approx(5.0, abs=1e-3)
    assert h.depths[-1].variance < 1e-3


def test_surface_from_message_without_readings(h):
    h.publish_dive_init(99_000.0)
    h.spin_for(0.1)
    _pressure(h, 99_000 + 1 * RHO_G)
    h.spin_until(lambda: h.depths)
    assert h.depths[-1].depth_m == pytest.approx(1.0, abs=1e-3)


def test_density_published(h):
    h.spin_until(lambda: h.densities, timeout=2.0)
    assert h.densities[-1].data == pytest.approx(1000.0)
