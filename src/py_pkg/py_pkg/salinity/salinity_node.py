#!/usr/bin/env python3
"""salinity_node: the single point where pressure (Pa) becomes depth (m).

Subscribes:
    /external/pressure     absolute water pressure (std_msgs/Int32, Pa)
    /external/temperature  water temperature (sensor_msgs/Temperature, degC)
    /external/salinity     practical salinity (nautilus_msgs/Float32Stamped,
                           PSU); hardcoded on the embedded side in Stage 1
    /init/dive             dive init: triggers the surface-pressure capture
Publishes:
    /depth          nautilus_msgs/Depth, m positive down, with variance
    /water/density  nautilus_msgs/Float32Stamped, kg/m^3 (BCU feedforward)

Density modes (reported in Depth.density_source):
* MEASURED: density from live salinity, temperature and pressure with the
  UNESCO EOS-80 equation of state. Used while ``use_measured_density`` is
  true and both salinity and temperature are recent and in range.
* DEFAULT: constant ``default_density_kg_m3``. Fallback whenever MEASURED
  is not possible, and the only mode with ``use_measured_density: false``.
* PROFILE (density integrated over the profile recorded on descent) is
  reserved in the message but not implemented.

Depth uses the density at the vehicle, not the mean density of the water
column above it; the difference is what PROFILE mode will remove.

Surface reference: when ``/init/dive`` arrives the node averages its own
pressure readings over the last ``surface_window_s``; see
``depth_conversion.SurfaceCapture`` for the fallback to the message value.
Until then depth is computed against the standard atmosphere and published
with ``unreferenced_variance_m2`` so consumers can tell it is not referenced.

``/external/pressure`` is Int32 without a header, so ``/depth`` is stamped
with the arrival time of the pressure sample, and ``/water/density`` with that
of the last pressure sample its density was computed for.
"""

from __future__ import annotations

import rclpy
from nautilus_msgs.msg import Depth, Float32Stamped
from rclpy.node import Node

from py_pkg.physics import GRAVITY_M_S2, WATER_DENSITY_KG_M3
from py_pkg.salinity.depth_conversion import (
    EOS80_SALINITY_RANGE_PSU,
    EOS80_TEMPERATURE_RANGE_C,
    DepthConverter,
    PressureOutlierGate,
    SurfaceCapture,
    seawater_density,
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
    Param("use_measured_density", True, "", "compute density from /external/salinity + /external/temperature + pressure (MEASURED); false = always DEFAULT"),
    Param("default_density_kg_m3", WATER_DENSITY_KG_M3, "kg/m^3", "water density used in DEFAULT mode and as fallback (fresh ~1000, sea ~1025)"),
    Param("salinity_max_age_s", 5.0, "s", "a salinity sample older than this is not used (falls back to DEFAULT)"),
    Param("temperature_max_age_s", 5.0, "s", "a temperature sample older than this is not used (falls back to DEFAULT)"),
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
        self._use_measured = p["use_measured_density"]
        self._default_density = p["default_density_kg_m3"]
        self._salinity_max_age = p["salinity_max_age_s"]
        self._temperature_max_age = p["temperature_max_age_s"]
        self.density_source = Depth.DENSITY_DEFAULT
        self._fallback_reason = ""
        self.salinity_psu: float | None = None
        self._salinity_arrival: float | None = None
        self.temperature_c: float | None = None
        self._temperature_arrival: float | None = None
        self._last_pressure_stamp = None

        create_subscription_for_topic(self, UUVTopics.EXTERNAL_PRESSURE, self._on_pressure)
        create_subscription_for_topic(self, UUVTopics.EXTERNAL_TEMPERATURE, self._on_temperature)
        create_subscription_for_topic(self, UUVTopics.EXTERNAL_SALINITY, self._on_salinity)
        create_subscription_for_topic(self, UUVTopics.DIVE_INIT, self._on_dive_init)
        self.depth_pub = create_publisher_for_topic(self, UUVTopics.DEPTH)
        self.density_pub = create_publisher_for_topic(self, UUVTopics.WATER_DENSITY)
        self.create_timer(p["density_publish_period_s"], self._publish_density)

        self.get_logger().info(
            f"salinity node started: density "
            f"{'MEASURED (fallback ' if self._use_measured else 'DEFAULT ('}"
            f"{self._default_density:.1f} kg/m^3); {UUVTopics.EXTERNAL_PRESSURE} -> "
            f"{UUVTopics.DEPTH} + {UUVTopics.WATER_DENSITY}"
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
        now = stamp.nanoseconds * 1e-9
        self._last_pressure_stamp = stamp
        self.surface.add(now, pressure)
        self._update_density(now, pressure - self.converter.surface_pa)

        out = Depth()
        out.header.stamp = stamp.to_msg()
        out.depth_m = self.converter.depth_m(pressure)
        out.variance = self.converter.variance_m2()
        out.density_source = self.density_source
        self.depth_pub.publish(out)

    def _on_temperature(self, msg) -> None:
        self.temperature_c = float(msg.temperature)
        self._temperature_arrival = self._now().nanoseconds * 1e-9

    def _on_salinity(self, msg) -> None:
        self.salinity_psu = float(msg.data)
        self._salinity_arrival = self._now().nanoseconds * 1e-9

    def _measured_unusable(self, now: float) -> str:
        """Why MEASURED can't be used right now ("" if it can)."""
        if not self._use_measured:
            return "use_measured_density is false"
        for name, value, arrival, max_age, (lo, hi), unit in (
            ("salinity", self.salinity_psu, self._salinity_arrival, self._salinity_max_age, EOS80_SALINITY_RANGE_PSU, "PSU"),
            ("temperature", self.temperature_c, self._temperature_arrival, self._temperature_max_age, EOS80_TEMPERATURE_RANGE_C, "degC"),
        ):
            if value is None:
                return f"no {name} received"
            if now - arrival > max_age:
                return f"{name} stale ({now - arrival:.1f} s)"
            if not lo <= value <= hi:
                return f"{name} out-of-range ({value:.2f} {unit}, valid {lo:g}..{hi:g})"
        return ""

    def _update_density(self, now: float, sea_pressure_pa: float) -> None:
        reason = self._measured_unusable(now)
        if reason:
            source, density = Depth.DENSITY_DEFAULT, self._default_density
        else:
            source = Depth.DENSITY_MEASURED
            density = seawater_density(self.salinity_psu, self.temperature_c, sea_pressure_pa)
        self.converter.density_kg_m3 = density
        # Log on a change of source or of the *kind* of reason ("salinity
        # stale", not the age that changes every sample).
        kind = " ".join(reason.split()[:2])
        if source != self.density_source or (reason and kind != self._fallback_reason):
            if source == Depth.DENSITY_MEASURED:
                self.get_logger().info(
                    f"density MEASURED: {density:.2f} kg/m^3 (S {self.salinity_psu:.2f} PSU, "
                    f"T {self.temperature_c:.2f} degC)"
                )
            elif self._use_measured:
                self.get_logger().warning(f"density DEFAULT {density:.1f} kg/m^3: {reason}")
        self.density_source = source
        self._fallback_reason = kind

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
        # Stamped with the pressure sample the density was last computed for
        # (sample time, not publish time); publish time until one arrived.
        out = Float32Stamped()
        stamp = self._last_pressure_stamp if self._last_pressure_stamp is not None else self._now()
        out.header.stamp = stamp.to_msg()
        out.data = float(self.converter.density_kg_m3)
        self.density_pub.publish(out)


def main():
    rclpy.init()
    node = SalinityNode()
    spin_node(node)


if __name__ == "__main__":
    main()
