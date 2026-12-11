"""Pure (ROS-free) logic of ``salinity_node``: absolute pressure -> depth.

depth = (p_abs - p_surface) / (rho * g)

* :class:`SurfaceCapture` takes p_surface as the average of the node's own
  pressure readings over the last few seconds when ``/init/dive`` arrives.
  If those readings are too few, too spread out or not plausible as surface
  pressure (e.g. the node restarted mid-dive and receives the latched
  ``/init/dive`` at depth), the value in the message is used instead.
* :class:`PressureOutlierGate` drops single implausible jumps.
* :class:`DepthConverter` does the conversion and the variance.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from py_pkg.physics import ATMOSPHERIC_PRESSURE_PA


@dataclass(frozen=True)
class SurfaceReferenceResult:
    pressure_pa: float
    source: str  # "measured" (own readings) or "message" (DiveInit value)


class SurfaceCapture:
    """Keeps a short history of pressure readings to average at dive init."""

    def __init__(
        self,
        window_s: float,
        min_samples: int,
        max_spread_pa: float,
        plausible_min_pa: float,
        plausible_max_pa: float,
    ) -> None:
        self.window_s = window_s
        self.min_samples = min_samples
        self.max_spread_pa = max_spread_pa
        self.plausible_min_pa = plausible_min_pa
        self.plausible_max_pa = plausible_max_pa
        self._samples: deque[tuple[float, float]] = deque()

    def add(self, t: float, pressure_pa: float) -> None:
        self._samples.append((t, pressure_pa))
        while self._samples and t - self._samples[0][0] > self.window_s:
            self._samples.popleft()

    def plausible(self, pressure_pa: float) -> bool:
        return self.plausible_min_pa <= pressure_pa <= self.plausible_max_pa

    def capture(self, now: float, message_pa: float) -> SurfaceReferenceResult | None:
        """Surface reference at dive init, or None if nothing usable."""
        recent = [p for t, p in self._samples if now - t <= self.window_s]
        if (
            len(recent) >= self.min_samples
            and max(recent) - min(recent) <= self.max_spread_pa
        ):
            mean = sum(recent) / len(recent)
            if self.plausible(mean):
                return SurfaceReferenceResult(mean, "measured")
        if self.plausible(message_pa):
            return SurfaceReferenceResult(float(message_pa), "message")
        return None


class PressureOutlierGate:
    """Rejects a sample that jumps more than ``gate_pa`` from the last accepted.

    After ``max_consecutive`` rejections in a row the new level is accepted
    anyway, so a real step (or a wrong first sample) can't lock the gate.
    ``gate_pa <= 0`` disables the gate.
    """

    def __init__(self, gate_pa: float, max_consecutive: int) -> None:
        self.gate_pa = gate_pa
        self.max_consecutive = max_consecutive
        self._last: float | None = None
        self._rejected = 0

    def accept(self, pressure_pa: float) -> bool:
        if self._last is None or self.gate_pa <= 0.0 or abs(pressure_pa - self._last) <= self.gate_pa:
            ok = True
        else:
            self._rejected += 1
            ok = self._rejected > self.max_consecutive
        if ok:
            self._last = pressure_pa
            self._rejected = 0
        return ok


class DepthConverter:
    """Absolute pressure -> depth (m, positive down) with its variance."""

    def __init__(
        self,
        density_kg_m3: float,
        gravity_mps2: float,
        pressure_quantization_pa: float,
        pressure_noise_std_pa: float,
        unreferenced_variance_m2: float,
    ) -> None:
        self.density_kg_m3 = density_kg_m3
        self.gravity_mps2 = gravity_mps2
        self.pressure_quantization_pa = pressure_quantization_pa
        self.pressure_noise_std_pa = pressure_noise_std_pa
        self.unreferenced_variance_m2 = unreferenced_variance_m2
        # Standard atmosphere until a surface reference is registered.
        self.surface_pa = ATMOSPHERIC_PRESSURE_PA
        self.referenced = False

    def set_surface(self, surface_pa: float) -> None:
        self.surface_pa = float(surface_pa)
        self.referenced = True

    @property
    def pa_per_m(self) -> float:
        return self.density_kg_m3 * self.gravity_mps2

    def depth_m(self, pressure_pa: float) -> float:
        return (pressure_pa - self.surface_pa) / self.pa_per_m

    def variance_m2(self) -> float:
        """Depth variance: uniform quantisation (q^2/12) plus sensor noise.

        Before the surface is registered the depth can be off by the whole
        surface-pressure error, so a large fixed variance is reported instead.
        """
        if not self.referenced:
            return self.unreferenced_variance_m2
        var_pa = self.pressure_quantization_pa**2 / 12.0 + self.pressure_noise_std_pa**2
        return var_pa / self.pa_per_m**2


# ---------------------------------------------------------------------------
# Seawater density (MEASURED mode)
# ---------------------------------------------------------------------------
# UNESCO 1981 international equation of state of seawater (EOS-80), as given
# in UNESCO technical paper 44 (Fofonoff & Millard, 1983). Valid for
# practical salinity 0..42 PSU, temperature -2..40 degC, sea pressure
# 0..1000 bar. Temperature is on the IPTS-68 scale; the ITS-90 difference
# (T68 = 1.00024 T90) changes density by < 0.001 kg/m^3 here and is ignored.

EOS80_SALINITY_RANGE_PSU = (0.0, 42.0)
EOS80_TEMPERATURE_RANGE_C = (-2.0, 40.0)


def seawater_density(salinity_psu: float, temperature_c: float, sea_pressure_pa: float = 0.0) -> float:
    """Density (kg/m^3) of seawater from salinity, temperature and pressure.

    ``sea_pressure_pa`` is the pressure of the water above (absolute minus
    surface), not absolute pressure. Negative values are clipped to 0.
    """
    S, T = salinity_psu, temperature_c
    p = max(sea_pressure_pa, 0.0) / 1e5  # bar
    S15 = S**1.5

    # Density at one atmosphere.
    rho_w = (
        999.842594
        + 6.793952e-2 * T
        - 9.095290e-3 * T**2
        + 1.001685e-4 * T**3
        - 1.120083e-6 * T**4
        + 6.536332e-9 * T**5
    )
    rho_0 = (
        rho_w
        + S * (0.824493 - 4.0899e-3 * T + 7.6438e-5 * T**2 - 8.2467e-7 * T**3 + 5.3875e-9 * T**4)
        + S15 * (-5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T**2)
        + 4.8314e-4 * S**2
    )
    if p == 0.0:
        return rho_0

    # Secant bulk modulus K(S, T, p) in bar.
    K_w = 19652.21 + 148.4206 * T - 2.327105 * T**2 + 1.360477e-2 * T**3 - 5.155288e-5 * T**4
    K_0 = (
        K_w
        + S * (54.6746 - 0.603459 * T + 1.09987e-2 * T**2 - 6.1670e-5 * T**3)
        + S15 * (7.944e-2 + 1.6483e-2 * T - 5.3009e-4 * T**2)
    )
    A = (
        3.239908 + 1.43713e-3 * T + 1.16092e-4 * T**2 - 5.77905e-7 * T**3
        + S * (2.2838e-3 - 1.0981e-5 * T - 1.6078e-6 * T**2)
        + 1.91075e-4 * S15
    )
    B = 8.50935e-5 - 6.12293e-6 * T + 5.2787e-8 * T**2 + S * (-9.9348e-7 + 2.0816e-8 * T + 9.1697e-10 * T**2)
    K = K_0 + A * p + B * p**2
    return rho_0 / (1.0 - p / K)
