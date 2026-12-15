"""Closed-loop simulation runner tying 6-DoF physics, EKF Twin, Cyber Lab, ML, and Safety."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aerotwin.core.clock import SimClock
from aerotwin.core.config import ExperimentConfig
from aerotwin.core.rng import SeedBank
from aerotwin.cyber.perturbations import (
    CyberPerturbationLab,
    PerturbationConfig,
    PerturbationType,
)
from aerotwin.intelligence.detector import (
    DetectionDecision,
    HybridAnomalyDetector,
    ResidualState,
)
from aerotwin.physics.controller import CascadedPIDController, WaypointMission
from aerotwin.physics.quadrotor import Quadrotor6DoF
from aerotwin.safety.engine import SafetyDecisionEngine
from aerotwin.sensors.suite import SensorNoiseConfig, SensorSuite
from aerotwin.storage.registry import ExperimentRegistry
from aerotwin.twin.ekf import DigitalTwinEKF


@dataclass(slots=True)
class SimulationResult:
    """Completed simulation metrics and decimated telemetry frames for UI/replay."""

    scenario: str
    failover_enabled: bool
    metrics: dict[str, Any]
    frames: list[dict[str, Any]]
    run_id: str | None = None


class SimulationRunner:
    """Orchestrates deterministic nominal training and closed-loop scenario evaluation."""

    @staticmethod
    def fit_nominal_detector(
        config: ExperimentConfig,
        duration_s: float = 12.0,
    ) -> HybridAnomalyDetector:
        """Train HybridAnomalyDetector on a clean nominal closed-loop patrol run."""
        clock = SimClock(config.simulation.physics_hz)
        clock.register_rate("imu", config.simulation.imu_hz)
        clock.register_rate("baro", config.simulation.baro_hz)
        clock.register_rate("gps", config.simulation.gps_hz)
        clock.register_rate("telemetry", config.simulation.telemetry_hz)

        noise_cfg = SensorNoiseConfig()
        sensors = SensorSuite(noise_cfg, SeedBank(config.experiment.seed + 101))
        sim = Quadrotor6DoF(config.vehicle, initial_pos_ned=(0.0, 0.0, -5.0))
        mission = WaypointMission()
        controller = CascadedPIDController(config.vehicle)
        ekf = DigitalTwinEKF(
            config.vehicle,
            initial_pos_ned=(0.0, 0.0, -5.0),
            gps_latency_ticks=noise_cfg.gps_latency_ticks,
        )
        res_state = ResidualState()

        feature_rows: list[np.ndarray] = []
        for _ in range(clock.total_ticks(duration_s)):
            est_pos, est_vel, est_quat, est_omega = ekf.to_controller_state()
            target = mission.current_target(est_pos)
            cmd = controller.compute(
                est_pos, est_vel, est_quat, est_omega, target, clock.dt_s
            )
            sim.step(cmd.rotor_speeds_radps, clock.dt_s)
            truth = sim.to_rigid_body_state(clock.tick, clock.time_s)
            obs = sensors.sample(truth, sim.last_specific_force_body, clock)
            ekf.predict(clock.dt_s, cmd, obs, imu_trusted=True)
            ekf.update(obs, gps_trusted=True, baro_trusted=True)

            if clock.is_due("telemetry"):
                feature_rows.append(res_state.extract(ekf, obs))
            clock.step()

        detector = HybridAnomalyDetector(seed=config.experiment.seed)
        detector.fit(np.vstack(feature_rows))
        return detector

    @classmethod
    def run_scenario(
        cls,
        config: ExperimentConfig,
        scenario: PerturbationType = "nominal",
        failover_enabled: bool = True,
        detector: HybridAnomalyDetector | None = None,
        start_time_s: float = 6.0,
        end_time_s: float | None = None,
        duration_s: float | None = None,
        seed_override: int | None = None,
        record_registry_db: Path | None = None,
        replay_stride_hz: int = 10,
    ) -> SimulationResult:
        """Execute a full 400 Hz closed-loop scenario and compute evaluation metrics."""
        effective_duration = duration_s if duration_s is not None else config.experiment.duration_s
        effective_seed = seed_override if seed_override is not None else config.experiment.seed
        attack_end = end_time_s if end_time_s is not None else effective_duration

        if detector is None:
            detector = cls.fit_nominal_detector(config)
        detector.reset_runtime()

        clock = SimClock(config.simulation.physics_hz)
        clock.register_rate("imu", config.simulation.imu_hz)
        clock.register_rate("baro", config.simulation.baro_hz)
        clock.register_rate("gps", config.simulation.gps_hz)
        clock.register_rate("telemetry", config.simulation.telemetry_hz)
        clock.register_rate("replay", replay_stride_hz)

        noise_cfg = SensorNoiseConfig()
        sensors = SensorSuite(noise_cfg, SeedBank(effective_seed))
        sim = Quadrotor6DoF(config.vehicle, initial_pos_ned=(0.0, 0.0, -5.0))
        mission = WaypointMission()
        controller = CascadedPIDController(config.vehicle)
        ekf = DigitalTwinEKF(
            config.vehicle,
            initial_pos_ned=(0.0, 0.0, -5.0),
            gps_latency_ticks=noise_cfg.gps_latency_ticks,
        )
        cyber = CyberPerturbationLab(
            PerturbationConfig(
                scenario=scenario,
                start_time_s=start_time_s,
                end_time_s=attack_end,
            )
        )
        safety = SafetyDecisionEngine(failover_enabled=failover_enabled)
        res_state = ResidualState()

        run_id: str | None = None
        registry: ExperimentRegistry | None = None
        if record_registry_db is not None:
            registry = ExperimentRegistry(record_registry_db)
            run_id = registry.start_run(config=config)

        tp = fp = tn = fn = 0
        first_attack_time: float | None = None
        first_detect_time: float | None = None
        sq_errors: list[float] = []
        max_deviation_m = 0.0
        frames: list[dict[str, Any]] = []
        last_gps_obs: list[float] | None = None
        last_decision = DetectionDecision(
            anomaly_score=0.0,
            is_anomalous=False,
            predicted_channel="none",
            top_factors=(),
        )

        try:
            for _ in range(clock.total_ticks(effective_duration)):
                est_pos, est_vel, est_quat, est_omega = ekf.to_controller_state()
                target = mission.current_target(est_pos)
                cmd = controller.compute(
                    est_pos, est_vel, est_quat, est_omega, target, clock.dt_s
                )
                eff, motor_attack, _ = cyber.motor_efficiency(clock.time_s)
                sim.step(cmd.rotor_speeds_radps, clock.dt_s, motor_efficiency=eff)
                truth = sim.to_rigid_body_state(clock.tick, clock.time_s)
                raw_obs = sensors.sample(truth, sim.last_specific_force_body, clock)
                obs, obs_attack, _ = cyber.apply_to_observation(raw_obs)

                if obs.gps_pos_ned_m is not None:
                    last_gps_obs = [
                        round(obs.gps_pos_ned_m[0], 3),
                        round(obs.gps_pos_ned_m[1], 3),
                        round(obs.gps_pos_ned_m[2], 3),
                    ]

                attack_active = obs_attack or motor_attack
                if attack_active and first_attack_time is None:
                    first_attack_time = clock.time_s

                ekf.predict(clock.dt_s, cmd, obs, imu_trusted=safety.imu_trusted)
                ekf.update(
                    obs,
                    gps_trusted=safety.gps_trusted,
                    baro_trusted=safety.baro_trusted,
                )

                if clock.is_due("telemetry"):
                    feats = res_state.extract(ekf, obs)
                    last_decision = detector.evaluate(feats)
                    safety.evaluate(
                        clock.time_s, truth.pos_ned_m, last_decision, mission
                    )

                    if attack_active:
                        if last_decision.is_anomalous:
                            tp += 1
                            if first_detect_time is None:
                                first_detect_time = clock.time_s
                        else:
                            fn += 1
                    else:
                        if last_decision.is_anomalous:
                            fp += 1
                        else:
                            tn += 1

                    err_vec = sim.pos_ned - ekf.state_vector[0:3]
                    err_norm = float(np.linalg.norm(err_vec))
                    sq_errors.append(err_norm * err_norm)
                    if err_norm > max_deviation_m:
                        max_deviation_m = err_norm

                if clock.is_due("replay"):
                    twin = ekf.estimate(
                        tick=clock.tick,
                        time_s=clock.time_s,
                        anomaly_score=last_decision.anomaly_score,
                        safety_mode=safety.mode,
                        attack_active=attack_active,
                    )
                    frames.append(
                        {
                            "t": round(clock.time_s, 3),
                            "truth_pos": [round(v, 3) for v in truth.pos_ned_m],
                            "truth_quat": [round(v, 4) for v in truth.quat_wxyz],
                            "twin_pos": [round(v, 3) for v in twin.est_pos_ned_m],
                            "twin_euler": [round(v, 4) for v in twin.est_euler_rad],
                            "pos_std": [round(v, 3) for v in twin.pos_std_ned_m],
                            "target_pos": [round(float(v), 3) for v in target],
                            "gps_obs": last_gps_obs,
                            "nis_gps": round(twin.nis_gps, 2),
                            "nis_baro": round(twin.nis_baro, 2),
                            "imu_res": round(twin.imu_residual_norm, 3),
                            "gps_res": round(ekf.gps_residual_norm, 3),
                            "anomaly_score": round(last_decision.anomaly_score, 3),
                            "is_anomalous": last_decision.is_anomalous,
                            "attack_active": attack_active,
                            "channel": last_decision.predicted_channel,
                            "factors": list(last_decision.top_factors),
                            "trust": {
                                "gps": round(twin.sensor_trust_gps, 3),
                                "imu": round(twin.sensor_trust_imu, 3),
                                "baro": round(twin.sensor_trust_baro, 3),
                            },
                            "safety_mode": safety.mode,
                            "geofence_breached": safety.geofence_breached,
                            "rotors": [round(v, 1) for v in cmd.rotor_speeds_radps],
                        }
                    )

                clock.step()

            precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if scenario == "nominal" else 0.0)
            recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
            f1 = (
                (2.0 * precision * recall / (precision + recall))
                if (precision + recall) > 0.0
                else 0.0
            )
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            latency_ms = (
                round((first_detect_time - first_attack_time) * 1000.0, 1)
                if (first_attack_time is not None and first_detect_time is not None)
                else None
            )
            rmse_pos_m = math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0

            metrics: dict[str, Any] = {
                "scenario": scenario,
                "failover_enabled": failover_enabled,
                "seed": effective_seed,
                "duration_s": effective_duration,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "detection_latency_ms": latency_ms,
                "rmse_pos_m": round(rmse_pos_m, 4),
                "max_deviation_m": round(max_deviation_m, 4),
                "geofence_breached": safety.geofence_breached,
                "failover_triggered": safety.failover_triggered,
                "mission_safe": not safety.geofence_breached,
            }
            if registry is not None and run_id is not None:
                registry.complete_run(run_id, metrics)
            return SimulationResult(
                scenario=scenario,
                failover_enabled=failover_enabled,
                metrics=metrics,
                frames=frames,
                run_id=run_id,
            )
        except Exception as exc:
            if registry is not None and run_id is not None:
                registry.fail_run(run_id, str(exc))
            raise
