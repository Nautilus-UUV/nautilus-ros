"""Tier 2 in-process rclpy tests for salinity_node.

The tester publishes /external/pressure (Int32, absolute Pa) and /init/dive,
and reads /depth and /water/density.

Contracts pinned here:
* before /init/dive: depth against the standard atmosphere, large variance;
* at /init/dive the surface reference is the node's own recent readings
  (falls back to the message value without usable readings);
* depth = (p - p_surface) / (rho g), DEFAULT density source;
* /water/density carries the default density;
* with recent salinity + temperature the density is MEASURED (EOS-80), and
  it falls back to DEFAULT when they are missing, out of range, or MEASURED
  is switched off.
"""

import pytest
from nautilus_msgs.msg import Depth, DiveInit, Float32Stamped
from py_pkg.physics import ATMOSPHERIC_PRESSURE_PA
from py_pkg.salinity.depth_conversion import seawater_density
from py_pkg.salinity.salinity_node import SalinityNode
from py_pkg.uuv_ros_core import (
    UUVTopics,
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Temperature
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
        self.salinity_pub = create_publisher_for_topic(self, UUVTopics.EXTERNAL_SALINITY)
        self.temperature_pub = create_publisher_for_topic(self, UUVTopics.EXTERNAL_TEMPERATURE)
        create_subscription_for_topic(self, UUVTopics.DEPTH, self.depths.append)
        create_subscription_for_topic(self, UUVTopics.WATER_DENSITY, self.densities.append)

    def publish_pressure(self, pa: float) -> None:
        self.pressure_pub.publish(Int32(data=int(pa)))

    def publish_water(self, salinity_psu: float, temperature_c: float) -> None:
        self.salinity_pub.publish(Float32Stamped(data=float(salinity_psu)))
        self.temperature_pub.publish(Temperature(temperature=float(temperature_c)))

    def publish_dive_init(self, surface_pa: float) -> None:
        msg = DiveInit()
        msg.surface_pressure_pa = float(surface_pa)
        self.dive_init_pub.publish(msg)


def _make(extra=()):
    overrides = [
        Parameter("density_publish_period_s", value=0.05),
        # Off: the tests step the pressure by metres in one sample (the gate
        # has its own Tier 1 tests).
        Parameter("pressure_outlier_gate_pa", value=0.0),
        *extra,
    ]
    harness = NodeHarness(lambda: SalinityNode(parameter_overrides=overrides), _SalinityTester)
    harness.spin_for(0.1)  # discovery
    return harness


@pytest.fixture
def h():
    harness = _make()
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
    assert {
        UUVTopics.EXTERNAL_PRESSURE,
        UUVTopics.EXTERNAL_TEMPERATURE,
        UUVTopics.EXTERNAL_SALINITY,
        UUVTopics.DIVE_INIT,
    } <= subs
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


def test_density_stamped_with_pressure_sample_time(h):
    _pressure(h, 101_325.0)
    h.spin_until(lambda: h.depths)
    depth_stamp = h.depths[-1].header.stamp
    h.densities.clear()
    h.spin_until(lambda: h.densities, timeout=2.0)
    assert h.densities[-1].header.stamp == depth_stamp


class TestMeasuredDensity:
    def _depth_at(self, h, depth_m=10.0):
        h.publish_dive_init(100_000.0)
        h.spin_for(0.05)
        h.depths.clear()
        _pressure(h, 100_000.0 + depth_m * RHO_G)
        h.spin_until(lambda: h.depths)
        return h.depths[-1]

    def test_measured_from_salinity_and_temperature(self, h):
        h.publish_water(35.0, 10.0)
        h.spin_for(0.05)
        d = self._depth_at(h)
        assert d.density_source == Depth.DENSITY_MEASURED
        rho = seawater_density(35.0, 10.0, 10.0 * RHO_G)
        assert d.depth_m == pytest.approx(10.0 * 1000.0 / rho, abs=1e-3)
        h.densities.clear()
        h.spin_until(lambda: h.densities)
        assert h.densities[-1].data == pytest.approx(rho, abs=1e-3)

    def test_default_without_salinity(self, h):
        h.temperature_pub.publish(Temperature(temperature=10.0))
        h.spin_for(0.05)
        assert self._depth_at(h).density_source == Depth.DENSITY_DEFAULT

    def test_default_when_out_of_range(self, h):
        h.publish_water(60.0, 10.0)  # beyond the EOS-80 range
        h.spin_for(0.05)
        d = self._depth_at(h)
        assert d.density_source == Depth.DENSITY_DEFAULT
        assert d.depth_m == pytest.approx(10.0, abs=1e-3)

    def test_switched_off(self):
        h = _make([Parameter("use_measured_density", value=False)])
        try:
            h.publish_water(35.0, 10.0)
            h.spin_for(0.05)
            assert self._depth_at(h).density_source == Depth.DENSITY_DEFAULT
        finally:
            h.shutdown()
