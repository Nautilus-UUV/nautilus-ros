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
