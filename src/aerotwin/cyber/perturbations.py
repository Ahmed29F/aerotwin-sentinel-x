"""Isolated synthetic sensor and actuator perturbation scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from aerotwin.core.telemetry import SensorObservation

PerturbationType = Literal[
    "nominal",
    "stealth_gps_drift",
    "gps_replay_freeze",
    "imu_bias_injection",
    "actuator_degradation",
]

SCENARIO_CATALOG: dict[str, dict[str, str]] = {
    "nominal": {
        "label": "Nominal Patrol",
        "channel": "none",
        "description": "Baseline closed-loop patrol with stochastic sensor noise only.",
    },
    "stealth_gps_drift": {
        "label": "Stealth GPS Drift",
        "channel": "gps",
        "description": "Gradual ramp spoofing of horizontal GPS position starting at t=6.0s.",
    },
    "gps_replay_freeze": {
        "label": "GPS Replay / Freeze",
        "channel": "gps",
        "description": "Freezes and replays stale pre-attack GPS coordinates.",
    },
    "imu_bias_injection": {
        "label": "IMU Bias Injection",
        "channel": "imu",
        "description": "Injects persistent accelerometer and gyroscope biases on body axes.",
    },
    "actuator_degradation": {
        "label": "Actuator Degradation",
        "channel": "actuator",
        "description": "Reduces Rotor 0 thrust efficiency by 35% mid-flight.",
    },
}


@dataclass(slots=True)
class PerturbationConfig:
    """Configuration for a bounded, isolated perturbation window."""

    scenario: PerturbationType = "nominal"
    start_time_s: float = 6.0
    end_time_s: float = 18.0
    severity: float = 1.0


class CyberPerturbationLab:
    """Applies isolated synthetic perturbations to sensor streams and motor efficiency."""

    def __init__(self, cfg: PerturbationConfig) -> None:
        if cfg.scenario not in SCENARIO_CATALOG:
            raise ValueError(f"Unsupported scenario {cfg.scenario!r}")
        if cfg.severity < 0.0:
            raise ValueError(f"severity must be >= 0.0, got {cfg.severity}")
        self.cfg = cfg
        self._last_clean_gps: tuple[float, float, float] | None = None
        self._frozen_gps: tuple[float, float, float] | None = None

    def is_active(self, time_s: float) -> bool:
        """Return True if the configured non-nominal perturbation is active at time_s."""
        if self.cfg.scenario == "nominal":
            return False
        return self.cfg.start_time_s <= time_s <= self.cfg.end_time_s

    def apply_to_observation(
        self, obs: SensorObservation
    ) -> tuple[SensorObservation, bool, str | None]:
        """Return possibly perturbed SensorObservation, active flag, and ground-truth label."""
        active = self.is_active(obs.time_s)
        scenario = self.cfg.scenario

        if not active and obs.gps_pos_ned_m is not None:
            self._last_clean_gps = obs.gps_pos_ned_m
            self._frozen_gps = None

        if not active:
            return obs, False, None

        if scenario == "stealth_gps_drift":
            if obs.gps_pos_ned_m is not None:
                elapsed = max(0.0, obs.time_s - self.cfg.start_time_s)
                dx = 0.9 * elapsed * self.cfg.severity
                dy = 0.6 * elapsed * self.cfg.severity
                gx, gy, gz = obs.gps_pos_ned_m
                perturbed = SensorObservation(
                    tick=obs.tick,
                    time_s=obs.time_s,
                    imu_accel_body_mps2=obs.imu_accel_body_mps2,
                    imu_gyro_body_radps=obs.imu_gyro_body_radps,
                    baro_alt_m=obs.baro_alt_m,
                    gps_pos_ned_m=(gx + dx, gy + dy, gz),
                    mag_yaw_rad=obs.mag_yaw_rad,
                )
                return perturbed, True, "stealth_gps_drift"
            return obs, True, "stealth_gps_drift"

        if scenario == "gps_replay_freeze":
            if obs.gps_pos_ned_m is not None:
                if self._frozen_gps is None:
                    self._frozen_gps = (
                        self._last_clean_gps
                        if self._last_clean_gps is not None
                        else obs.gps_pos_ned_m
                    )
                perturbed = SensorObservation(
                    tick=obs.tick,
                    time_s=obs.time_s,
                    imu_accel_body_mps2=obs.imu_accel_body_mps2,
                    imu_gyro_body_radps=obs.imu_gyro_body_radps,
                    baro_alt_m=obs.baro_alt_m,
                    gps_pos_ned_m=self._frozen_gps,
                    mag_yaw_rad=obs.mag_yaw_rad,
                )
                return perturbed, True, "gps_replay_freeze"
            return obs, True, "gps_replay_freeze"

        if scenario == "imu_bias_injection":
            if obs.imu_accel_body_mps2 is not None and obs.imu_gyro_body_radps is not None:
                ax, ay, az = obs.imu_accel_body_mps2
                gx, gy, gz = obs.imu_gyro_body_radps
                sev = self.cfg.severity
                perturbed = SensorObservation(
                    tick=obs.tick,
                    time_s=obs.time_s,
                    imu_accel_body_mps2=(ax + 2.4 * sev, ay - 1.8 * sev, az),
                    imu_gyro_body_radps=(gx + 0.18 * sev, gy - 0.12 * sev, gz),
                    baro_alt_m=obs.baro_alt_m,
                    gps_pos_ned_m=obs.gps_pos_ned_m,
                    mag_yaw_rad=obs.mag_yaw_rad,
                )
                return perturbed, True, "imu_bias_injection"
            return obs, True, "imu_bias_injection"

        if scenario == "actuator_degradation":
            return obs, True, "actuator_degradation"

        return obs, False, None

    def motor_efficiency(
        self, time_s: float
    ) -> tuple[tuple[float, float, float, float], bool, str | None]:
        """Return per-rotor thrust/torque efficiency multipliers at time_s."""
        if self.cfg.scenario == "actuator_degradation" and self.is_active(time_s):
            rotor0_eff = max(0.55, 1.0 - 0.35 * self.cfg.severity)
            return (rotor0_eff, 1.0, 1.0, 1.0), True, "actuator_degradation"
        return (1.0, 1.0, 1.0, 1.0), False, None
