"""Integer-tick deterministic clock and exact decimation scheduler."""

from __future__ import annotations

import math


class SimClock:
    """Fixed-step simulation clock immune to cumulative floating-point drift."""

    def __init__(self, physics_hz: int) -> None:
        if isinstance(physics_hz, bool) or not isinstance(physics_hz, int) or physics_hz <= 0:
            raise ValueError(f"physics_hz must be a positive integer, got {physics_hz!r}")
        self.physics_hz: int = physics_hz
        self.dt_s: float = 1.0 / physics_hz
        self.tick: int = 0
        self._strides: dict[str, int] = {}

    @property
    def time_s(self) -> float:
        """Exact elapsed simulation time in seconds derived from integer ticks."""
        return self.tick / self.physics_hz

    def register_rate(self, name: str, rate_hz: int) -> None:
        """Register a periodic subsystem whose rate evenly divides physics_hz."""
        if not name or not name.strip():
            raise ValueError("rate name must be non-empty")
        if isinstance(rate_hz, bool) or not isinstance(rate_hz, int) or rate_hz <= 0:
            raise ValueError(f"rate_hz for {name!r} must be a positive integer, got {rate_hz!r}")
        if rate_hz > self.physics_hz or (self.physics_hz % rate_hz) != 0:
            raise ValueError(
                f"rate_hz={rate_hz} for {name!r} must evenly divide physics_hz={self.physics_hz}"
            )
        self._strides[name] = self.physics_hz // rate_hz

    def is_due(self, name: str) -> bool:
        """Return True on ticks aligned with the registered subsystem stride."""
        if name not in self._strides:
            raise KeyError(f"Unregistered clock rate {name!r}")
        return (self.tick % self._strides[name]) == 0

    def stride_s(self, name: str) -> float:
        """Return the sampling period in seconds for a registered subsystem."""
        if name not in self._strides:
            raise KeyError(f"Unregistered clock rate {name!r}")
        return self._strides[name] * self.dt_s

    def step(self) -> int:
        """Advance simulation clock by one physics tick and return the new tick."""
        self.tick += 1
        return self.tick

    def total_ticks(self, duration_s: float) -> int:
        """Convert a positive duration in seconds into an integer tick count."""
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError(f"duration_s must be finite and positive, got {duration_s!r}")
        return round(duration_s * self.physics_hz)
