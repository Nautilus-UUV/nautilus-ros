#!/usr/bin/env python3
"""salinity_node: the single point where pressure (Pa) becomes depth (m).

Subscribes:
    /external/pressure     absolute water pressure (std_msgs/Int32, Pa)
    /external/temperature  water temperature (cached for the future MEASURED mode)
    /init/dive             dive init: triggers the surface-pressure capture
Publishes:
    /depth          nautilus_msgs/Depth, m positive down, with variance
    /water/density  nautilus_msgs/Float32Stamped, kg/m^3 (BCU feedforward)

Stage 1 runs in DEFAULT density mode only: a constant density from the
parameter file, until the salinity sensor is integrated (PROFILE and MEASURED
are reserved in the Depth message but not implemented; there is no
/external/salinity topic yet).

Surface reference: when ``/init/dive`` arrives the node averages its own
pressure readings over the last ``surface_window_s``; see
``depth_conversion.SurfaceCapture`` for the fallback to the message value.
Until then depth is computed against the standard atmosphere and published
with ``unreferenced_variance_m2`` so consumers can tell it is not referenced.

``/external/pressure`` is Int32 without a header, so ``/depth`` is stamped
with the arrival time of the pressure sample.
"""

from __future__ import annotations

import rclpy
from nautilus_msgs.msg import Depth, Float32Stamped
from rclpy.node import Node

from py_pkg.physics import GRAVITY_M_S2, WATER_DENSITY_KG_M3
from py_pkg.salinity.depth_conversion import (
    DepthConverter,
    PressureOutlierGate,
    SurfaceCapture,
)
from py_pkg.uuv_ros_core.node_factory import (
    create_publisher_for_topic,
    create_subscription_for_topic,
)
from py_pkg.uuv_ros_core.node_runtime import spin_node
from py_pkg.uuv_ros_core.params import Param, declare_params
from py_pkg.uuv_ros_core.topics import UUVTopics

NODE_NAME = "salinity_node"

PARAMS = (
    Param("default_density_kg_m3", WATER_DENSITY_KG_M3, "kg/m^3", "water density used in DEFAULT mode (fresh ~1000, sea ~1025)"),
    Param("gravity_mps2", GRAVITY_M_S2, "m/s^2", "local gravity used in depth = dp / (rho * g)"),
    Param("pressure_quantization_pa", 100.0, "Pa", "resolution of the external pressure reading; enters the depth variance as q^2/12"),
    Param("pressure_noise_std_pa", 10.0, "Pa", "external pressure sensor noise std at rest; enters the depth variance"),
    Param("unreferenced_variance_m2", 100.0, "m^2", "depth variance published until a surface reference is registered"),
    Param("surface_window_s", 3.0, "s", "pressure readings this far back are averaged into the surface reference at /init/dive"),
    Param("surface_min_samples", 5, "samples", "fewest readings in the window for the capture to be used"),
    Param("surface_max_spread_pa", 500.0, "Pa", "max - min of the readings in the window above this rejects the capture (waves, motion)"),
    Param("surface_plausible_min_pa", 90000.0, "Pa", "lowest absolute pressure accepted as a surface reference"),
    Param("surface_plausible_max_pa", 110000.0, "Pa", "highest absolute pressure accepted as a surface reference"),
    Param("pressure_outlier_gate_pa", 20000.0, "Pa", "a sample jumping more than this from the last accepted one is dropped. <= 0 disables"),
    Param("pressure_outlier_max_consecutive", 5, "samples", "after this many rejections in a row the new level is accepted"),
    Param("density_publish_period_s", 1.0, "s", "period of /water/density"),
)


class SalinityNode(Node):
    """Converts absolute external pressure to depth and publishes water density."""

    def __init__(self, **kwargs):
        super().__init__(NODE_NAME, **kwargs)
        p = declare_params(self, PARAMS)
        self.converter = DepthConverter(
            density_kg_m3=p["default_density_kg_m3"],
            gravity_mps2=p["gravity_mps2"],
            pressure_quantization_pa=p["pressure_quantization_pa"],
            pressure_noise_std_pa=p["pressure_noise_std_pa"],
            unreferenced_variance_m2=p["unreferenced_variance_m2"],
        )
        self.surface = SurfaceCapture(
            window_s=p["surface_window_s"],
            min_samples=p["surface_min_samples"],
            max_spread_pa=p["surface_max_spread_pa"],
            plausible_min_pa=p["surface_plausible_min_pa"],
            plausible_max_pa=p["surface_plausible_max_pa"],
        )
        self.gate = PressureOutlierGate(
            p["pressure_outlier_gate_pa"], p["pressure_outlier_max_consecutive"]
        )
        self.density_source = Depth.DENSITY_DEFAULT
        self.temperature_c: float | None = None

        create_subscription_for_topic(self, UUVTopics.EXTERNAL_PRESSURE, self._on_pressure)
        create_subscription_for_topic(self, UUVTopics.EXTERNAL_TEMPERATURE, self._on_temperature)
        create_subscription_for_topic(self, UUVTopics.DIVE_INIT, self._on_dive_init)
        self.depth_pub = create_publisher_for_topic(self, UUVTopics.DEPTH)
        self.density_pub = create_publisher_for_topic(self, UUVTopics.WATER_DENSITY)
        self.create_timer(p["density_publish_period_s"], self._publish_density)

        self.get_logger().info(
            f"salinity node started: DEFAULT density {self.converter.density_kg_m3:.1f} kg/m^3; "
            f"{UUVTopics.EXTERNAL_PRESSURE} -> {UUVTopics.DEPTH} + {UUVTopics.WATER_DENSITY}"
        )

    def _now(self):
        return self.get_clock().now()

    def _on_pressure(self, msg) -> None:
        stamp = self._now()
        pressure = float(msg.data)
        if not self.gate.accept(pressure):
            self.get_logger().warning(
                f"external pressure outlier dropped: {pressure:.0f} Pa",
                throttle_duration_sec=5.0,
            )
            return
        self.surface.add(stamp.nanoseconds * 1e-9, pressure)

        out = Depth()
        out.header.stamp = stamp.to_msg()
        out.depth_m = self.converter.depth_m(pressure)
        out.variance = self.converter.variance_m2()
        out.density_source = self.density_source
        self.depth_pub.publish(out)

    def _on_temperature(self, msg) -> None:
        self.temperature_c = float(msg.temperature)

    def _on_dive_init(self, msg) -> None:
        result = self.surface.capture(self._now().nanoseconds * 1e-9, float(msg.surface_pressure_pa))
        if result is None:
            self.get_logger().error(
                f"dive init: no usable surface pressure (own readings unusable, message "
                f"value {msg.surface_pressure_pa:.0f} Pa implausible); keeping "
                f"{self.converter.surface_pa:.0f} Pa"
            )
            return
        self.converter.set_surface(result.pressure_pa)
        self.get_logger().info(
            f"dive init: surface reference {result.pressure_pa:.0f} Pa ({result.source})"
        )

    def _publish_density(self) -> None:
        out = Float32Stamped()
        out.header.stamp = self._now().to_msg()
        out.data = float(self.converter.density_kg_m3)
        self.density_pub.publish(out)


def main():
    rclpy.init()
    node = SalinityNode()
    spin_node(node)


if __name__ == "__main__":
    main()
