"""Tests for multi-rate SensorSuite noise statistics, GPS latency, and determinism."""

from __future__ import annotations

import numpy as np

from aerotwin.core.clock import SimClock
from aerotwin.core.rng import SeedBank
from aerotwin.core.telemetry import RigidBodyState
from aerotwin.core.units import GRAVITY_MPS2
from aerotwin.sensors.suite import SensorNoiseConfig, SensorSuite


def _setup_clock() -> SimClock:
    clock = SimClock(physics_hz=400)
    clock.register_rate("imu", 200)
    clock.register_rate("baro", 50)
    clock.register_rate("gps", 10)
    return clock


def test_zero_noise_reproduces_truth_with_gps_delay() -> None:
    clock = _setup_clock()
    suite = SensorSuite(SensorNoiseConfig.zero_noise(gps_latency_ticks=20), SeedBank(42))
    spec_force = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)

    gps_readings = []
    for tick in range(81):
        state = RigidBodyState(
            tick=tick,
            time_s=clock.time_s,
            pos_ned_m=(float(tick) * 0.1, 0.0, -10.0),
            vel_ned_mps=(40.0, 0.0, 0.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_radps=(0.0, 0.0, 0.0),
        )
        obs = suite.sample(state, spec_force, clock)
        if obs.imu_accel_body_mps2 is not None:
            np.testing.assert_allclose(obs.imu_accel_body_mps2, [0.0, 0.0, -GRAVITY_MPS2])
        if obs.baro_alt_m is not None:
            assert obs.baro_alt_m == 10.0
        if obs.gps_pos_ned_m is not None:
            gps_readings.append((tick, obs.gps_pos_ned_m[0]))
        clock.step()

    # At tick 40 (GPS due) with 20-tick latency, GPS reports position from tick 20 (= 2.0m).
    assert gps_readings[1] == (40, 2.0)
    assert gps_readings[2] == (80, 6.0)


def test_empirical_noise_std_matches_configuration() -> None:
    clock = _setup_clock()
    cfg = SensorNoiseConfig(
        imu_accel_std_mps2=0.08,
        imu_accel_bias_rw=0.0,
        imu_gyro_std_radps=0.004,
        imu_gyro_bias_rw=0.0,
        baro_alt_std_m=0.18,
        baro_drift_rw=0.0,
        gps_xy_std_m=0.40,
        gps_z_std_m=0.75,
        gps_latency_ticks=0,
        mag_yaw_std_rad=0.02,
    )
    suite = SensorSuite(cfg, SeedBank(7))
    spec_force = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)
    state = RigidBodyState(
        tick=0,
        time_s=0.0,
        pos_ned_m=(0.0, 0.0, -10.0),
        vel_ned_mps=(0.0, 0.0, 0.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega_body_radps=(0.0, 0.0, 0.0),
    )

    imu_x_samples = []
    gps_x_samples = []
    # Run 80,000 ticks (200 s) -> 40,000 IMU samples and 2,000 GPS samples.
    for tick in range(80_000):
        state.tick = tick
        state.time_s = clock.time_s
        obs = suite.sample(state, spec_force, clock)
        if obs.imu_accel_body_mps2 is not None:
            imu_x_samples.append(obs.imu_accel_body_mps2[0])
        if obs.gps_pos_ned_m is not None:
            gps_x_samples.append(obs.gps_pos_ned_m[0])
        clock.step()

    assert len(gps_x_samples) == 2000
    assert abs(float(np.std(imu_x_samples)) - 0.08) < 0.08 * 0.15
    assert abs(float(np.std(gps_x_samples)) - 0.40) < 0.40 * 0.15


def test_sensor_suite_reproducible_across_identical_seeds() -> None:
    def _collect(seed: int) -> list[tuple[float, float, float] | None]:
        clock = _setup_clock()
        suite = SensorSuite(SensorNoiseConfig(), SeedBank(seed))
        spec_force = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)
        out = []
        for tick in range(200):
            state = RigidBodyState(
                tick=tick,
                time_s=clock.time_s,
                pos_ned_m=(0.0, 0.0, -5.0),
                vel_ned_mps=(0.0, 0.0, 0.0),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_body_radps=(0.0, 0.0, 0.0),
            )
            out.append(suite.sample(state, spec_force, clock).gps_pos_ned_m)
            clock.step()
        return out

    assert _collect(123) == _collect(123)
