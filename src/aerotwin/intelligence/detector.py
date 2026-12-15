"""Hybrid physics-residual + IsolationForest anomaly detector with attribution."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from aerotwin.core.telemetry import SensorObservation
from aerotwin.twin.ekf import DigitalTwinEKF

FEATURE_NAMES: tuple[str, ...] = (
    "nis_gps_clipped",
    "gps_res_norm",
    "gps_res_ema",
    "nis_baro_clipped",
    "imu_accel_res_norm",
    "imu_accel_res_ema",
    "imu_gyro_res_norm",
    "gps_static_delta",
    "twin_gps_div_ema",
)


@dataclass(slots=True)
class ResidualState:
    """Stateful feature tracker updated at the telemetry evaluation cadence."""

    gps_res_ema: float = 0.0
    imu_accel_res_ema: float = 0.0
    twin_gps_div_ema: float = 0.0
    last_gps_fix: tuple[float, float, float] | None = None
    last_gps_delta: float = 1.0
    gps_fix_count: int = 0

    def extract(self, ekf: DigitalTwinEKF, obs: SensorObservation) -> np.ndarray:
        """Update smoothed residual tracking and return 9-element feature vector."""
        if obs.gps_pos_ned_m is not None:
            if self.last_gps_fix is not None:
                dx = obs.gps_pos_ned_m[0] - self.last_gps_fix[0]
                dy = obs.gps_pos_ned_m[1] - self.last_gps_fix[1]
                dz = obs.gps_pos_ned_m[2] - self.last_gps_fix[2]
                self.last_gps_delta = math.sqrt(dx * dx + dy * dy + dz * dz)
            self.last_gps_fix = obs.gps_pos_ned_m
            self.gps_fix_count += 1
            self.gps_res_ema = 0.70 * self.gps_res_ema + 0.30 * ekf.gps_residual_norm
            self.twin_gps_div_ema = (
                0.65 * self.twin_gps_div_ema + 0.35 * ekf.twin_gps_divergence_m
            )

        self.imu_accel_res_ema = 0.90 * self.imu_accel_res_ema + 0.10 * ekf.imu_accel_residual_norm

        static_delta = self.last_gps_delta if self.gps_fix_count >= 2 else 1.0
        return np.array(
            [
                min(ekf.nis_gps, 100.0),
                min(ekf.gps_residual_norm, 20.0),
                min(self.gps_res_ema, 20.0),
                min(ekf.nis_baro, 50.0),
                min(ekf.imu_accel_residual_norm, 20.0),
                min(self.imu_accel_res_ema, 20.0),
                min(ekf.imu_gyro_residual_norm, 5.0),
                min(static_delta, 10.0),
                min(self.twin_gps_div_ema, 20.0),
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class DetectionDecision:
    """Output of hybrid anomaly detection and fault-channel attribution."""

    anomaly_score: float
    is_anomalous: bool
    predicted_channel: str
    top_factors: tuple[str, ...]


class HybridAnomalyDetector:
    """Combines IsolationForest on standardized residuals with physics chi-square bounds."""

    def __init__(self, seed: int = 42, decision_threshold: float = 0.50) -> None:
        self._seed = seed
        self._threshold = decision_threshold
        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=40,
            contamination=0.01,
            random_state=seed,
        )
        self._fitted = False
        self._mean = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self._scale = np.ones(len(FEATURE_NAMES), dtype=np.float64)
        self._consec_hits = 0
        self._eval_step = 0
        self._cached_ml_score = 0.0

    def reset_runtime(self) -> None:
        """Reset temporal hysteresis and ML cadence cache before a new run."""
        self._consec_hits = 0
        self._eval_step = 0
        self._cached_ml_score = 0.0

    def fit(self, nominal_features: np.ndarray) -> None:
        """Fit StandardScaler and IsolationForest on nominal flight residual vectors."""
        arr = np.asarray(nominal_features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(FEATURE_NAMES) or arr.shape[0] < 20:
            raise ValueError(
                f"Expected shape (N>=20, {len(FEATURE_NAMES)}), got {arr.shape}"
            )
        scaled = self._scaler.fit_transform(arr)
        self._model.fit(scaled)
        self._mean = np.asarray(self._scaler.mean_, dtype=np.float64)
        self._scale = np.maximum(np.asarray(self._scaler.scale_, dtype=np.float64), 1e-6)
        self._fitted = True
        self.reset_runtime()

    def evaluate(self, features: np.ndarray) -> DetectionDecision:
        """Score a residual vector, apply 3-frame persistence, and attribute root channel."""
        if not self._fitted:
            raise RuntimeError("HybridAnomalyDetector must be fitted before evaluation")

        # Update IsolationForest every 4th telemetry tick (10 Hz) to cut single-row overhead.
        if (self._eval_step % 4) == 0:
            scaled = ((features - self._mean) / self._scale).reshape(1, -1)
            raw_df = float(self._model.decision_function(scaled)[0])
            self._cached_ml_score = float(np.clip(0.45 - 1.8 * raw_df, 0.0, 1.0))
        self._eval_step += 1
        ml_score = self._cached_ml_score

        nis_gps = float(features[0])
        gps_ema = float(features[2])
        nis_baro = float(features[3])
        imu_ema = float(features[5])
        imu_gyro = float(features[6])
        gps_delta = float(features[7])
        twin_gps_ema = float(features[8])

        stat_gps = float(np.clip((nis_gps - 13.0) / 18.0, 0.0, 1.0))
        stat_gps_ema = float(np.clip((gps_ema - 1.55) / 2.2, 0.0, 1.0))
        stat_twin_gps = float(np.clip((twin_gps_ema - 1.75) / 1.50, 0.0, 1.0))
        stat_imu = float(np.clip((imu_ema - 0.58) / 0.85, 0.0, 1.0))
        stat_baro = float(np.clip((nis_baro - 9.5) / 12.0, 0.0, 1.0))
        stat_freeze = 0.90 if gps_delta < 1e-4 else 0.0

        stat_score = max(
            stat_gps, stat_gps_ema, stat_twin_gps, stat_imu, stat_baro, stat_freeze
        )
        combined_score = float(np.clip(0.35 * ml_score + 0.65 * stat_score, 0.0, 1.0))

        if combined_score >= self._threshold:
            self._consec_hits += 1
        else:
            self._consec_hits = 0

        is_anomalous = self._consec_hits >= 3

        channel = "none"
        if is_anomalous:
            # Check IMU/actuator residuals before GPS-twin divergence so rotor faults
            # (which also cause twin divergence) are attributed to actuator, not GPS.
            if imu_ema > 0.58:
                if imu_ema > 1.75 or imu_gyro > 0.14:
                    channel = "imu"
                else:
                    channel = "actuator"
            elif (
                gps_delta < 1e-4
                or nis_gps > 14.0
                or gps_ema > 1.6
                or twin_gps_ema > 1.85
            ):
                channel = "gps"
            elif nis_baro > 10.0:
                channel = "baro"
            else:
                channel = "actuator"

        z_scores = np.abs((features - self._mean) / self._scale)
        if gps_delta < 1e-4:
            z_scores[7] = max(z_scores[7], 12.0)
        top_idx = np.argsort(z_scores)[::-1][:2]
        top_factors = tuple(f"{FEATURE_NAMES[i]} (z={z_scores[i]:.1f})" for i in top_idx)

        return DetectionDecision(
            anomaly_score=combined_score,
            is_anomalous=is_anomalous,
            predicted_channel=channel,
            top_factors=top_factors,
        )
