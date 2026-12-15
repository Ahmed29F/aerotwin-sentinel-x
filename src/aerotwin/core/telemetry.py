"""Hot-path telemetry structs separating Ground Truth from Observations and Estimates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

Vec3 = tuple[float, float, float]
QuatWxyz = tuple[float, float, float, float]
Rotor4 = tuple[float, float, float, float]


def _as_vec3(raw: Any) -> Vec3:
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _as_vec4(raw: Any) -> tuple[float, float, float, float]:
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


@dataclass(slots=True)
class RigidBodyState:
    """Exact simulated physical ground truth in NED world and FRD body frames."""

    tick: int
    time_s: float
    pos_ned_m: Vec3
    vel_ned_mps: Vec3
    quat_wxyz: QuatWxyz
    omega_body_radps: Vec3

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "time_s": self.time_s,
            "pos_ned_m": list(self.pos_ned_m),
            "vel_ned_mps": list(self.vel_ned_mps),
            "quat_wxyz": list(self.quat_wxyz),
            "omega_body_radps": list(self.omega_body_radps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RigidBodyState:
        return cls(
            tick=int(data["tick"]),
            time_s=float(data["time_s"]),
            pos_ned_m=_as_vec3(data["pos_ned_m"]),
            vel_ned_mps=_as_vec3(data["vel_ned_mps"]),
            quat_wxyz=_as_vec4(data["quat_wxyz"]),
            omega_body_radps=_as_vec3(data["omega_body_radps"]),
        )


@dataclass(slots=True)
class ControlInput:
    """Commanded angular speeds for the four rotors in rad/s."""

    rotor_speeds_radps: Rotor4

    def to_dict(self) -> dict[str, Any]:
        return {"rotor_speeds_radps": list(self.rotor_speeds_radps)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ControlInput:
        return cls(rotor_speeds_radps=_as_vec4(data["rotor_speeds_radps"]))


@dataclass(slots=True)
class SensorObservation:
    """Noisy, delayed, and potentially faulted sensor measurements."""

    tick: int
    time_s: float
    imu_accel_body_mps2: Vec3 | None = None
    imu_gyro_body_radps: Vec3 | None = None
    baro_alt_m: float | None = None
    gps_pos_ned_m: Vec3 | None = None
    mag_yaw_rad: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "time_s": self.time_s,
            "imu_accel_body_mps2": (
                list(self.imu_accel_body_mps2) if self.imu_accel_body_mps2 is not None else None
            ),
            "imu_gyro_body_radps": (
                list(self.imu_gyro_body_radps) if self.imu_gyro_body_radps is not None else None
            ),
            "baro_alt_m": self.baro_alt_m,
            "gps_pos_ned_m": (
                list(self.gps_pos_ned_m) if self.gps_pos_ned_m is not None else None
            ),
            "mag_yaw_rad": self.mag_yaw_rad,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensorObservation:
        accel = data.get("imu_accel_body_mps2")
        gyro = data.get("imu_gyro_body_radps")
        baro = data.get("baro_alt_m")
        gps = data.get("gps_pos_ned_m")
        mag = data.get("mag_yaw_rad")
        return cls(
            tick=int(data["tick"]),
            time_s=float(data["time_s"]),
            imu_accel_body_mps2=_as_vec3(accel) if accel is not None else None,
            imu_gyro_body_radps=_as_vec3(gyro) if gyro is not None else None,
            baro_alt_m=float(baro) if baro is not None else None,
            gps_pos_ned_m=_as_vec3(gps) if gps is not None else None,
            mag_yaw_rad=float(mag) if mag is not None else None,
        )


@dataclass(slots=True)
class TwinEstimate:
    """Digital Twin state estimate, posterior uncertainty, and anomaly score."""

    tick: int
    time_s: float
    est_pos_ned_m: Vec3
    est_vel_ned_mps: Vec3
    pos_std_ned_m: Vec3
    anomaly_score: float = 0.0
    est_euler_rad: Vec3 = (0.0, 0.0, 0.0)
    nis_gps: float = 0.0
    nis_baro: float = 0.0
    imu_residual_norm: float = 0.0
    sensor_trust_gps: float = 1.0
    sensor_trust_imu: float = 1.0
    sensor_trust_baro: float = 1.0
    safety_mode: str = "NOMINAL"
    attack_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "time_s": self.time_s,
            "est_pos_ned_m": list(self.est_pos_ned_m),
            "est_vel_ned_mps": list(self.est_vel_ned_mps),
            "pos_std_ned_m": list(self.pos_std_ned_m),
            "anomaly_score": self.anomaly_score,
            "est_euler_rad": list(self.est_euler_rad),
            "nis_gps": self.nis_gps,
            "nis_baro": self.nis_baro,
            "imu_residual_norm": self.imu_residual_norm,
            "sensor_trust_gps": self.sensor_trust_gps,
            "sensor_trust_imu": self.sensor_trust_imu,
            "sensor_trust_baro": self.sensor_trust_baro,
            "safety_mode": self.safety_mode,
            "attack_active": self.attack_active,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TwinEstimate:
        euler_raw = data.get("est_euler_rad")
        return cls(
            tick=int(data["tick"]),
            time_s=float(data["time_s"]),
            est_pos_ned_m=_as_vec3(data["est_pos_ned_m"]),
            est_vel_ned_mps=_as_vec3(data["est_vel_ned_mps"]),
            pos_std_ned_m=_as_vec3(data["pos_std_ned_m"]),
            anomaly_score=float(data.get("anomaly_score", 0.0)),
            est_euler_rad=_as_vec3(euler_raw) if euler_raw is not None else (0.0, 0.0, 0.0),
            nis_gps=float(data.get("nis_gps", 0.0)),
            nis_baro=float(data.get("nis_baro", 0.0)),
            imu_residual_norm=float(data.get("imu_residual_norm", 0.0)),
            sensor_trust_gps=float(data.get("sensor_trust_gps", 1.0)),
            sensor_trust_imu=float(data.get("sensor_trust_imu", 1.0)),
            sensor_trust_baro=float(data.get("sensor_trust_baro", 1.0)),
            safety_mode=str(data.get("safety_mode", "NOMINAL")),
            attack_active=bool(data.get("attack_active", False)),
        )


@dataclass(slots=True)
class TelemetryFrame:
    """Single synchronized snapshot for logging, WebSocket streaming, and static replay."""

    ground_truth: RigidBodyState
    control: ControlInput
    observation: SensorObservation
    twin_estimate: TwinEstimate | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth": self.ground_truth.to_dict(),
            "control": self.control.to_dict(),
            "observation": self.observation.to_dict(),
            "twin_estimate": (
                self.twin_estimate.to_dict() if self.twin_estimate is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TelemetryFrame:
        twin_raw = data.get("twin_estimate")
        return cls(
            ground_truth=RigidBodyState.from_dict(data["ground_truth"]),
            control=ControlInput.from_dict(data["control"]),
            observation=SensorObservation.from_dict(data["observation"]),
            twin_estimate=TwinEstimate.from_dict(twin_raw) if twin_raw is not None else None,
        )
