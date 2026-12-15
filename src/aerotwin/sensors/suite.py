"""Multi-rate UAV sensor suite with bias random walk, noise, and GPS latency."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from aerotwin.core.clock import SimClock
from aerotwin.core.rng import SeedBank
from aerotwin.core.telemetry import RigidBodyState, SensorObservation
from aerotwin.core.units import quat_to_euler_zyx, wrap_angle_rad


@dataclass(frozen=True, slots=True)
class SensorNoiseConfig:
    """MEMS IMU, barometer, magnetometer, and GPS noise/latency parameters."""

    imu_accel_std_mps2: float = 0.08
    imu_accel_bias_rw: float = 0.002
    imu_gyro_std_radps: float = 0.004
    imu_gyro_bias_rw: float = 0.0002
    baro_alt_std_m: float = 0.18
    baro_drift_rw: float = 0.003
    gps_xy_std_m: float = 0.40
    gps_z_std_m: float = 0.75
    gps_latency_ticks: int = 20
    mag_yaw_std_rad: float = 0.02

    @classmethod
    def zero_noise(cls, gps_latency_ticks: int = 20) -> SensorNoiseConfig:
        """Return a deterministic noiseless configuration for baseline verification."""
        return cls(
            imu_accel_std_mps2=0.0,
            imu_accel_bias_rw=0.0,
            imu_gyro_std_radps=0.0,
            imu_gyro_bias_rw=0.0,
            baro_alt_std_m=0.0,
            baro_drift_rw=0.0,
            gps_xy_std_m=0.0,
            gps_z_std_m=0.0,
            gps_latency_ticks=gps_latency_ticks,
            mag_yaw_std_rad=0.0,
        )


class SensorSuite:
    """Generates multi-rate noisy observations from ground-truth rigid-body states."""

    def __init__(self, noise_cfg: SensorNoiseConfig, seed_bank: SeedBank) -> None:
        if noise_cfg.gps_latency_ticks < 0:
            raise ValueError("gps_latency_ticks must be >= 0")
        self.cfg = noise_cfg
        self._imu_rng = seed_bank.stream("imu")
        self._baro_rng = seed_bank.stream("baro")
        self._gps_rng = seed_bank.stream("gps")
        self._mag_rng = seed_bank.stream("mag")

        self._accel_bias = np.zeros(3, dtype=np.float64)
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._baro_bias = 0.0
        self._gps_buffer: deque[tuple[float, float, float]] = deque(
            maxlen=noise_cfg.gps_latency_ticks + 1
        )

    def sample(
        self,
        state: RigidBodyState,
        specific_force_body: np.ndarray,
        clock: SimClock,
    ) -> SensorObservation:
        """Sample sensors due on the current simulation tick."""
        self._gps_buffer.append(state.pos_ned_m)

        accel_meas = None
        gyro_meas = None
        if clock.is_due("imu"):
            imu_sqrt_dt = math.sqrt(clock.stride_s("imu"))
            if self.cfg.imu_accel_bias_rw > 0.0:
                self._accel_bias += self._imu_rng.normal(
                    0.0, self.cfg.imu_accel_bias_rw * imu_sqrt_dt, size=3
                )
            if self.cfg.imu_gyro_bias_rw > 0.0:
                self._gyro_bias += self._imu_rng.normal(
                    0.0, self.cfg.imu_gyro_bias_rw * imu_sqrt_dt, size=3
                )

            accel_noise = (
                self._imu_rng.normal(0.0, self.cfg.imu_accel_std_mps2, size=3)
                if self.cfg.imu_accel_std_mps2 > 0.0
                else np.zeros(3, dtype=np.float64)
            )
            gyro_noise = (
                self._imu_rng.normal(0.0, self.cfg.imu_gyro_std_radps, size=3)
                if self.cfg.imu_gyro_std_radps > 0.0
                else np.zeros(3, dtype=np.float64)
            )

            accel_vec = (
                np.asarray(specific_force_body, dtype=np.float64)
                + self._accel_bias
                + accel_noise
            )
            gyro_vec = (
                np.asarray(state.omega_body_radps, dtype=np.float64)
                + self._gyro_bias
                + gyro_noise
            )
            accel_meas = (float(accel_vec[0]), float(accel_vec[1]), float(accel_vec[2]))
            gyro_meas = (float(gyro_vec[0]), float(gyro_vec[1]), float(gyro_vec[2]))

        baro_meas = None
        mag_meas = None
        if clock.is_due("baro"):
            baro_sqrt_dt = math.sqrt(clock.stride_s("baro"))
            if self.cfg.baro_drift_rw > 0.0:
                self._baro_bias += float(
                    self._baro_rng.normal(0.0, self.cfg.baro_drift_rw * baro_sqrt_dt)
                )
            baro_noise = (
                float(self._baro_rng.normal(0.0, self.cfg.baro_alt_std_m))
                if self.cfg.baro_alt_std_m > 0.0
                else 0.0
            )
            # Altitude is positive up, opposite to NED Down position.
            baro_meas = -state.pos_ned_m[2] + self._baro_bias + baro_noise

            _, _, true_yaw = quat_to_euler_zyx(state.quat_wxyz)
            mag_noise = (
                float(self._mag_rng.normal(0.0, self.cfg.mag_yaw_std_rad))
                if self.cfg.mag_yaw_std_rad > 0.0
                else 0.0
            )
            mag_meas = wrap_angle_rad(true_yaw + mag_noise)

        gps_meas = None
        if clock.is_due("gps"):
            delayed_pos = self._gps_buffer[0]
            nx = (
                float(self._gps_rng.normal(0.0, self.cfg.gps_xy_std_m))
                if self.cfg.gps_xy_std_m > 0.0
                else 0.0
            )
            ny = (
                float(self._gps_rng.normal(0.0, self.cfg.gps_xy_std_m))
                if self.cfg.gps_xy_std_m > 0.0
                else 0.0
            )
            nz = (
                float(self._gps_rng.normal(0.0, self.cfg.gps_z_std_m))
                if self.cfg.gps_z_std_m > 0.0
                else 0.0
            )
            gps_meas = (delayed_pos[0] + nx, delayed_pos[1] + ny, delayed_pos[2] + nz)

        return SensorObservation(
            tick=state.tick,
            time_s=state.time_s,
            imu_accel_body_mps2=accel_meas,
            imu_gyro_body_radps=gyro_meas,
            baro_alt_m=baro_meas,
            gps_pos_ned_m=gps_meas,
            mag_yaw_rad=mag_meas,
        )
