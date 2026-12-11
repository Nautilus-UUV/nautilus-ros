"""Tier 1 tests for salinity_node's pressure -> depth logic (no ROS)."""

import pytest
from py_pkg.physics import ATMOSPHERIC_PRESSURE_PA
from py_pkg.salinity.depth_conversion import (
    DepthConverter,
    PressureOutlierGate,
    SurfaceCapture,
    seawater_density,
)


def _capture():
    return SurfaceCapture(
        window_s=3.0,
        min_samples=5,
        max_spread_pa=500.0,
        plausible_min_pa=90_000.0,
        plausible_max_pa=110_000.0,
    )


class TestSurfaceCapture:
    def test_averages_own_readings(self):
        c = _capture()
        for k in range(10):
            c.add(k * 0.1, 98_000.0 + (k % 2) * 100.0)
        r = c.capture(1.0, message_pa=101_325.0)
        assert r.source == "measured"
        assert r.pressure_pa == pytest.approx(98_050.0)

    def test_old_readings_dropped(self):
        c = _capture()
        for k in range(10):
            c.add(k * 0.1, 50_000.0)  # garbage long ago
        for k in range(10):
            c.add(100.0 + k * 0.1, 99_000.0)
        assert c.capture(101.0, 0.0).pressure_pa == pytest.approx(99_000.0)

    def test_too_few_readings_uses_message(self):
        c = _capture()
        c.add(0.0, 98_000.0)
        r = c.capture(0.1, message_pa=99_500.0)
        assert (r.pressure_pa, r.source) == (99_500.0, "message")

    def test_waves_use_message(self):
        c = _capture()
        for k in range(10):
            c.add(k * 0.1, 98_000.0 + (k % 2) * 2_000.0)
        assert c.capture(1.0, message_pa=99_500.0).source == "message"

    def test_restart_at_depth_uses_message(self):
        # Node restarted mid-dive and receives the latched /init/dive: its own
        # readings are at 20 m, not a surface pressure.
        c = _capture()
        for k in range(10):
            c.add(k * 0.1, 300_000.0)
        assert c.capture(1.0, message_pa=99_500.0).source == "message"

    def test_nothing_plausible(self):
        assert _capture().capture(0.0, message_pa=0.0) is None


class TestOutlierGate:
    def test_single_spike_dropped(self):
        g = PressureOutlierGate(gate_pa=20_000.0, max_consecutive=3)
        assert g.accept(150_000.0)
        assert not g.accept(400_000.0)
        assert g.accept(151_000.0)

    def test_persistent_step_accepted(self):
        g = PressureOutlierGate(gate_pa=20_000.0, max_consecutive=3)
        g.accept(100_000.0)
        results = [g.accept(200_000.0) for _ in range(4)]
        assert results == [False, False, False, True]

    def test_disabled(self):
        g = PressureOutlierGate(gate_pa=0.0, max_consecutive=3)
        g.accept(100_000.0)
        assert g.accept(900_000.0)


class TestDepthConverter:
    def _conv(self):
        return DepthConverter(
            density_kg_m3=1000.0,
            gravity_mps2=9.81,
            pressure_quantization_pa=100.0,
            pressure_noise_std_pa=10.0,
            unreferenced_variance_m2=100.0,
        )

    def test_unreferenced_uses_standard_atmosphere_and_large_variance(self):
        c = self._conv()
        assert c.depth_m(ATMOSPHERIC_PRESSURE_PA + 9810.0) == pytest.approx(1.0)
        assert c.variance_m2() == 100.0

    def test_referenced_depth_and_variance(self):
        c = self._conv()
        c.set_surface(98_000.0)
        assert c.depth_m(98_000.0 + 5 * 9810.0) == pytest.approx(5.0)
        assert c.depth_m(97_000.0) < 0.0  # above the registered surface
        expected = (100.0**2 / 12 + 10.0**2) / 9810.0**2
        assert c.variance_m2() == pytest.approx(expected)


class TestSeawaterDensity:
    # Check values of the UNESCO 1981 equation of state (UNESCO technical
    # paper 44, Fofonoff & Millard 1983): (S PSU, T degC, p bar) -> kg/m^3.
    @pytest.mark.parametrize(
        "S,T,p_bar,expected",
        [
            (0, 5, 0, 999.96675),
            (0, 5, 1000, 1044.12802),
            (0, 25, 0, 997.04796),
            (0, 25, 1000, 1037.90204),
            (35, 5, 0, 1027.67547),
            (35, 5, 1000, 1069.48914),
            (35, 25, 0, 1023.34306),
            (35, 25, 1000, 1062.53817),
        ],
    )
    def test_unesco_check_values(self, S, T, p_bar, expected):
        assert seawater_density(S, T, p_bar * 1e5) == pytest.approx(expected, abs=1e-5)

    def test_negative_sea_pressure_clipped(self):
        assert seawater_density(35, 10, -500.0) == seawater_density(35, 10, 0.0)
