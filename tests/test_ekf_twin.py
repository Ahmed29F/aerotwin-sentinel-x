"""Tests for the 9-state DigitalTwinEKF accuracy, covariance PSD, and GPS quarantine."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aerotwin.core.clock import SimClock
from aerotwin.core.config import ExperimentConfig
from aerotwin.core.rng import SeedBank
from aerotwin.core.telemetry import SensorObservation
from aerotwin.physics.controller import CascadedPIDController
from aerotwin.physics.quadrotor import Quadrotor6DoF
from aerotwin.sensors.suite import SensorNoiseConfig, SensorSuite
from aerotwin.twin.ekf import DigitalTwinEKF

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_quadrotor.yaml"


def test_ekf_nominal_flight_rmse_and_positive_definite_covariance() -> None:
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)
    clock = SimClock(cfg.simulation.physics_hz)
    clock.register_rate("imu", cfg.simulation.imu_hz)
    clock.register_rate("baro", cfg.simulation.baro_hz)
    clock.register_rate("gps", cfg.simulation.gps_hz)

    sim = Quadrotor6DoF(cfg.vehicle, initial_pos_ned=(0.0, 0.0, -5.0))
    controller = CascadedPIDController(cfg.vehicle)
    sensors = SensorSuite(SensorNoiseConfig(), SeedBank(42))
    ekf = DigitalTwinEKF(cfg.vehicle, initial_pos_ned=(0.0, 0.0, -5.0), gps_latency_ticks=20)
    target = np.array([8.0, 4.0, -10.0], dtype=np.float64)

    sq_errors = []
    for _ in range(clock.total_ticks(10.0)):
        est_pos, est_vel, est_quat, est_omega = ekf.to_controller_state()
        cmd = controller.compute(
            pos_ned=est_pos,
            vel_ned=est_vel,
            quat_wxyz=est_quat,
            omega_body=est_omega,
            target_pos_ned=target,
            dt_s=clock.dt_s,
        )
        sim.step(cmd.rotor_speeds_radps, clock.dt_s)
        truth = sim.to_rigid_body_state(clock.tick, clock.time_s)
        obs = sensors.sample(truth, sim.last_specific_force_body, clock)
        ekf.predict(clock.dt_s, cmd, obs, imu_trusted=True)
        ekf.update(obs, gps_trusted=True, baro_trusted=True)

        err = sim.pos_ned - ekf.state_vector[0:3]
        sq_errors.append(float(np.dot(err, err)))
        clock.step()

    rmse = float(np.sqrt(np.mean(sq_errors)))
    assert rmse < 0.6
    cov = ekf.covariance
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(cov))) > 0.0


def test_ekf_gps_jump_spikes_nis_and_quarantine_isolates_estimate() -> None:
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)
    clock = SimClock(cfg.simulation.physics_hz)
    clock.register_rate("imu", cfg.simulation.imu_hz)
    clock.register_rate("baro", cfg.simulation.baro_hz)
    clock.register_rate("gps", cfg.simulation.gps_hz)

    sim = Quadrotor6DoF(cfg.vehicle, initial_pos_ned=(0.0, 0.0, -10.0))
    controller = CascadedPIDController(cfg.vehicle)
    sensors = SensorSuite(SensorNoiseConfig(), SeedBank(11))
    ekf = DigitalTwinEKF(cfg.vehicle, initial_pos_ned=(0.0, 0.0, -10.0), gps_latency_ticks=20)
    target = np.array([0.0, 0.0, -10.0], dtype=np.float64)

    # Settle for 2 seconds.
    for _ in range(clock.total_ticks(2.0)):
        est_pos, est_vel, est_quat, est_omega = ekf.to_controller_state()
        cmd = controller.compute(est_pos, est_vel, est_quat, est_omega, target, clock.dt_s)
        sim.step(cmd.rotor_speeds_radps, clock.dt_s)
        obs = sensors.sample(
            sim.to_rigid_body_state(clock.tick, clock.time_s),
            sim.last_specific_force_body,
            clock,
        )
        ekf.predict(clock.dt_s, cmd, obs, imu_trusted=True)
        ekf.update(obs, gps_trusted=True, baro_trusted=True)
        clock.step()

    std_before_quarantine = float(np.linalg.norm(np.sqrt(np.diag(ekf.covariance)[0:3])))

    # Inject +8m North GPS spoof while quarantining GPS in the EKF.
    spoof_obs = SensorObservation(
        tick=clock.tick,
        time_s=clock.time_s,
        gps_pos_ned_m=(float(sim.pos_ned[0] + 8.0), float(sim.pos_ned[1]), float(sim.pos_ned[2])),
    )
    ekf.update(spoof_obs, gps_trusted=False, baro_trusted=True)
    assert ekf.nis_gps > 50.0
    assert float(np.linalg.norm(ekf.state_vector[0:3] - sim.pos_ned)) < 1.0

    # Continue predicting with GPS quarantined; position uncertainty must expand.
    for _ in range(clock.total_ticks(1.5)):
        est_pos, est_vel, est_quat, est_omega = ekf.to_controller_state()
        cmd = controller.compute(est_pos, est_vel, est_quat, est_omega, target, clock.dt_s)
        sim.step(cmd.rotor_speeds_radps, clock.dt_s)
        obs = sensors.sample(
            sim.to_rigid_body_state(clock.tick, clock.time_s),
            sim.last_specific_force_body,
            clock,
        )
        ekf.predict(clock.dt_s, cmd, obs, imu_trusted=True)
        ekf.update(obs, gps_trusted=False, baro_trusted=True)
        clock.step()

    std_after_quarantine = float(np.linalg.norm(np.sqrt(np.diag(ekf.covariance)[0:3])))
    assert std_after_quarantine > std_before_quarantine
