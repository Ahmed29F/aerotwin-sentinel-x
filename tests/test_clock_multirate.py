"""Tests for integer-tick SimClock drift immunity and multi-rate strides."""

from __future__ import annotations

import pytest

from aerotwin.core.clock import SimClock


def test_simclock_zero_cumulative_float_drift() -> None:
    clock = SimClock(physics_hz=400)
    for _ in range(10_000):
        clock.step()
    assert clock.tick == 10_000
    assert clock.time_s == 25.0


def test_simclock_multirate_trigger_counts_over_one_second() -> None:
    clock = SimClock(physics_hz=400)
    clock.register_rate("imu", 200)
    clock.register_rate("baro", 50)
    clock.register_rate("gps", 10)
    clock.register_rate("telemetry", 40)

    counts = {"imu": 0, "baro": 0, "gps": 0, "telemetry": 0}
    for _ in range(clock.total_ticks(1.0)):
        for name in counts:
            if clock.is_due(name):
                counts[name] += 1
        clock.step()

    assert counts == {"imu": 200, "baro": 50, "gps": 10, "telemetry": 40}


def test_simclock_rejects_non_dividing_rate() -> None:
    clock = SimClock(physics_hz=400)
    with pytest.raises(ValueError):
        clock.register_rate("telemetry", 30)
    with pytest.raises(ValueError):
        clock.register_rate("too_fast", 800)
    with pytest.raises(KeyError):
        clock.is_due("unregistered")
