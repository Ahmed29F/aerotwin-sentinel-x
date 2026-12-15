"""9-state Physics-Informed Extended Kalman Filter (EKF) Digital Twin."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from aerotwin.core.config import VehicleParams
from aerotwin.core.telemetry import ControlInput, SensorObservation, TwinEstimate
from aerotwin.core.units import (
    GRAVITY_MPS2,
    euler_zyx_to_quat,
    quat_to_rotation_matrix,
    wrap_angle_rad,
)
from aerotwin.physics.quadrotor import ControlAllocator, Quadrotor6DoF


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


class DigitalTwinEKF:
    """Tracks [p_N, p_E, p_D, v_N, v_E, v_D, roll, pitch, yaw] with physical residuals."""

    def __init__(
        self,
        params: VehicleParams,
        initial_pos_ned: tuple[float, float, float] = (0.0, 0.0, 0.0),
        gps_latency_ticks: int = 20,
    ) -> None:
        self._params = params
        self._allocator = ControlAllocator(params)
        self._inertia = np.array(
            [params.ixx_kgm2, params.iyy_kgm2, params.izz_kgm2],
            dtype=np.float64,
        )
        self._inv_inertia = 1.0 / self._inertia
        self._drag = np.array(params.linear_drag_n_s_per_m, dtype=np.float64)
        self._gravity_ned = np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)

        self._x = np.zeros(9, dtype=np.float64)
        self._x[0:3] = np.asarray(initial_pos_ned, dtype=np.float64)

        self._p = np.diag([0.25, 0.25, 0.25, 0.1, 0.1, 0.1, 0.02, 0.02, 0.04]).astype(np.float64)

        self._pos_history: deque[np.ndarray] = deque(maxlen=max(1, gps_latency_ticks + 1))
        self._pos_history.append(self._x[0:3].copy())

        # Parallel GPS-isolated 6-DoF physics twin prevents frog-boiling by slow GPS ramps.
        self._physics_twin = Quadrotor6DoF(
            params,
            initial_pos_ned=initial_pos_ned,
            enable_ground_plane=True,
        )
        self._twin_pos_history: deque[np.ndarray] = deque(maxlen=max(1, gps_latency_ticks + 1))
        self._twin_pos_history.append(self._physics_twin.pos_ned)

        self._last_imu_accel = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)
        self._last_imu_gyro = np.zeros(3, dtype=np.float64)
        self._omega_model = np.zeros(3, dtype=np.float64)
        self._prev_trusted_gyro = np.zeros(3, dtype=np.float64)
        self._has_prev_gyro = False

        self._r_gps = np.diag([0.50**2, 0.50**2, 0.90**2]).astype(np.float64)
        self._r_baro = 0.25**2
        self._r_mag = 0.04**2

        self._h_gps = np.zeros((3, 9), dtype=np.float64)
        self._h_gps[:, 0:3] = np.eye(3, dtype=np.float64)

        self._h_baro = np.zeros((1, 9), dtype=np.float64)
        self._h_baro[0, 2] = -1.0

        self._h_mag = np.zeros((1, 9), dtype=np.float64)
        self._h_mag[0, 8] = 1.0

        self.nis_gps: float = 0.0
        self.nis_baro: float = 0.0
        self.gps_residual_norm: float = 0.0
        self.imu_accel_residual_norm: float = 0.0
        self.imu_gyro_residual_norm: float = 0.0
        self.twin_gps_divergence_m: float = 0.0

        self.trust_gps: float = 1.0
        self.trust_imu: float = 1.0
        self.trust_baro: float = 1.0

    @property
    def state_vector(self) -> np.ndarray:
        return self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._p.copy()

    def predict(
        self,
        dt_s: float,
        control: ControlInput,
        obs: SensorObservation,
        imu_trusted: bool = True,
    ) -> None:
        """Propagate Digital Twin state and compute IMU vs. rigid-body physics residuals."""
        thrust_cmd, tau_cmd = self._allocator.rotors_to_wrench(control.rotor_speeds_radps)
        rot_b2n = quat_to_rotation_matrix(
            euler_zyx_to_quat(float(self._x[6]), float(self._x[7]), float(self._x[8]))
        )

        # Physics-predicted body specific force from commanded thrust and aerodynamic drag.
        drag_body = rot_b2n.T @ (self._drag * self._x[3:6] / self._params.mass_kg)
        f_model = np.array([0.0, 0.0, -thrust_cmd / self._params.mass_kg], dtype=np.float64)
        f_model = f_model - drag_body

        gyro_coup = np.cross(self._omega_model, self._inertia * self._omega_model)
        omega_dot_model = (tau_cmd - gyro_coup) * self._inv_inertia
        self._omega_model = self._omega_model + omega_dot_model * dt_s

        if obs.imu_accel_body_mps2 is not None and obs.imu_gyro_body_radps is not None:
            meas_accel = np.asarray(obs.imu_accel_body_mps2, dtype=np.float64)
            meas_gyro = np.asarray(obs.imu_gyro_body_radps, dtype=np.float64)

            self.imu_accel_residual_norm = float(np.linalg.norm(meas_accel - f_model))
            if self._has_prev_gyro:
                dt_imu = max(dt_s, 1e-4)
                # Compare measured gyro step against commanded rigid-body angular acceleration.
                step_coup = np.cross(
                    self._prev_trusted_gyro, self._inertia * self._prev_trusted_gyro
                )
                expected_gyro_step = self._prev_trusted_gyro + (
                    (tau_cmd - step_coup) * self._inv_inertia
                ) * (2.0 * dt_imu)
                self.imu_gyro_residual_norm = float(np.linalg.norm(meas_gyro - expected_gyro_step))
            else:
                self.imu_gyro_residual_norm = float(np.linalg.norm(meas_gyro - self._omega_model))

            if imu_trusted:
                self._last_imu_accel = meas_accel
                self._last_imu_gyro = meas_gyro
                self._prev_trusted_gyro = meas_gyro.copy()
                self._omega_model = 0.85 * self._omega_model + 0.15 * meas_gyro
                self._has_prev_gyro = True

            instant_trust = math.exp(
                -0.9 * max(0.0, self.imu_accel_residual_norm - 0.85)
                - 6.0 * max(0.0, self.imu_gyro_residual_norm - 0.06)
            )
            self.trust_imu = 0.90 * self.trust_imu + 0.10 * instant_trust

        if imu_trusted:
            f_use = self._last_imu_accel
            omega_use = self._last_imu_gyro
            q_vel = 0.18**2 * dt_s
            q_att = 0.025**2 * dt_s
        else:
            # Dead-reckoning fallback on twin dynamics when IMU is quarantined.
            f_use = f_model
            omega_use = self._omega_model
            q_vel = 1.40**2 * dt_s
            q_att = 0.15**2 * dt_s

        a_ned = rot_b2n @ f_use + self._gravity_ned
        self._x[0:3] = self._x[0:3] + self._x[3:6] * dt_s + 0.5 * a_ned * (dt_s * dt_s)
        self._x[3:6] = self._x[3:6] + a_ned * dt_s

        self._physics_twin.step(control.rotor_speeds_radps, dt_s)
        self._twin_pos_history.append(self._physics_twin.pos_ned)

        roll, pitch, yaw = float(self._x[6]), float(self._x[7]), float(self._x[8])
        sin_r, cos_r = math.sin(roll), math.cos(roll)
        cos_p = math.cos(pitch)
        if abs(cos_p) < 0.1:
            cos_p = math.copysign(0.1, cos_p) if cos_p != 0.0 else 0.1
        tan_p = math.sin(pitch) / cos_p

        p_rate, q_rate, r_rate = float(omega_use[0]), float(omega_use[1]), float(omega_use[2])
        roll_dot = p_rate + q_rate * sin_r * tan_p + r_rate * cos_r * tan_p
        pitch_dot = q_rate * cos_r - r_rate * sin_r
        yaw_dot = (q_rate * sin_r + r_rate * cos_r) / cos_p

        self._x[6] = wrap_angle_rad(roll + roll_dot * dt_s)
        self._x[7] = float(np.clip(pitch + pitch_dot * dt_s, -1.45, 1.45))
        self._x[8] = wrap_angle_rad(yaw + yaw_dot * dt_s)

        f_jac = np.eye(9, dtype=np.float64)
        f_jac[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt_s
        f_jac[3:6, 6:9] = -rot_b2n @ _skew(f_use) * dt_s

        q_proc = np.diag(
            [
                1e-5 * dt_s,
                1e-5 * dt_s,
                1e-5 * dt_s,
                q_vel,
                q_vel,
                q_vel,
                q_att,
                q_att,
                q_att,
            ]
        )
        self._p = f_jac @ self._p @ f_jac.T + q_proc
        self._p = 0.5 * (self._p + self._p.T) + 1e-9 * np.eye(9, dtype=np.float64)

        self._pos_history.append(self._x[0:3].copy())

    def update(
        self,
        obs: SensorObservation,
        gps_trusted: bool = True,
        baro_trusted: bool = True,
    ) -> None:
        """Compute measurement innovations (NIS) and apply Kalman updates for trusted channels."""
        if obs.gps_pos_ned_m is not None:
            z_gps = np.asarray(obs.gps_pos_ned_m, dtype=np.float64)
            aligned_pos = self._pos_history[0]
            innov_gps = z_gps - aligned_pos
            s_gps = self._p[0:3, 0:3] + self._r_gps
            self.nis_gps = float(innov_gps.T @ np.linalg.solve(s_gps, innov_gps))
            self.gps_residual_norm = float(np.linalg.norm(innov_gps))
            self.twin_gps_divergence_m = float(np.linalg.norm(z_gps - self._twin_pos_history[0]))

            gps_inst_trust = math.exp(
                -0.08 * max(0.0, self.nis_gps - 9.5)
                - 0.55 * max(0.0, self.twin_gps_divergence_m - 1.8)
            )
            self.trust_gps = 0.75 * self.trust_gps + 0.25 * gps_inst_trust

            if gps_trusted:
                k_gps = np.linalg.solve(s_gps.T, self._p[:, 0:3].T).T
                self._x = self._x + k_gps @ innov_gps
                self._x[6] = wrap_angle_rad(float(self._x[6]))
                self._x[7] = float(np.clip(self._x[7], -1.45, 1.45))
                self._x[8] = wrap_angle_rad(float(self._x[8]))
                i_kh = np.eye(9, dtype=np.float64) - k_gps @ self._h_gps
                self._p = i_kh @ self._p @ i_kh.T + k_gps @ self._r_gps @ k_gps.T
                self._p = 0.5 * (self._p + self._p.T)
            else:
                # Re-anchor state toward the GPS-isolated 6-DoF physics twin while
                # letting P expand honestly to reflect the loss of external GNSS.
                blend = 0.35
                self._x[0:3] = (1.0 - blend) * self._x[0:3] + blend * self._physics_twin.pos_ned
                self._x[3:6] = (1.0 - blend) * self._x[3:6] + blend * self._physics_twin.vel_ned

        if obs.baro_alt_m is not None:
            innov_baro = float(obs.baro_alt_m) + float(self._x[2])
            s_baro = float(self._p[2, 2]) + self._r_baro
            self.nis_baro = (innov_baro * innov_baro) / s_baro

            baro_inst_trust = math.exp(-0.12 * max(0.0, self.nis_baro - 7.0))
            self.trust_baro = 0.85 * self.trust_baro + 0.15 * baro_inst_trust

            if baro_trusted:
                k_baro = (self._p @ self._h_baro.T) / s_baro
                self._x = self._x + (k_baro[:, 0] * innov_baro)
                i_kh = np.eye(9, dtype=np.float64) - k_baro @ self._h_baro
                self._p = i_kh @ self._p @ i_kh.T + (k_baro @ k_baro.T) * self._r_baro
                self._p = 0.5 * (self._p + self._p.T)

        if obs.mag_yaw_rad is not None:
            innov_yaw = wrap_angle_rad(float(obs.mag_yaw_rad) - float(self._x[8]))
            s_mag = float(self._p[8, 8]) + self._r_mag
            k_mag = (self._p @ self._h_mag.T) / s_mag
            self._x = self._x + (k_mag[:, 0] * innov_yaw)
            self._x[8] = wrap_angle_rad(float(self._x[8]))
            i_kh = np.eye(9, dtype=np.float64) - k_mag @ self._h_mag
            self._p = i_kh @ self._p @ i_kh.T + (k_mag @ k_mag.T) * self._r_mag
            self._p = 0.5 * (self._p + self._p.T)

    def to_controller_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return estimated (pos_ned, vel_ned, quat_wxyz, omega_body) for closed-loop GNC."""
        quat = euler_zyx_to_quat(float(self._x[6]), float(self._x[7]), float(self._x[8]))
        return (
            self._x[0:3].copy(),
            self._x[3:6].copy(),
            quat,
            self._last_imu_gyro.copy(),
        )

    def estimate(
        self,
        tick: int,
        time_s: float,
        anomaly_score: float = 0.0,
        safety_mode: str = "NOMINAL",
        attack_active: bool = False,
    ) -> TwinEstimate:
        """Build a Telemetry-compatible Digital Twin estimate snapshot."""
        std_xyz = np.sqrt(np.maximum(np.diag(self._p)[0:3], 1e-12))
        return TwinEstimate(
            tick=tick,
            time_s=time_s,
            est_pos_ned_m=(float(self._x[0]), float(self._x[1]), float(self._x[2])),
            est_vel_ned_mps=(float(self._x[3]), float(self._x[4]), float(self._x[5])),
            pos_std_ned_m=(float(std_xyz[0]), float(std_xyz[1]), float(std_xyz[2])),
            anomaly_score=float(anomaly_score),
            est_euler_rad=(float(self._x[6]), float(self._x[7]), float(self._x[8])),
            nis_gps=float(self.nis_gps),
            nis_baro=float(self.nis_baro),
            imu_residual_norm=float(self.imu_accel_residual_norm),
            sensor_trust_gps=float(self.trust_gps),
            sensor_trust_imu=float(self.trust_imu),
            sensor_trust_baro=float(self.trust_baro),
            safety_mode=safety_mode,
            attack_active=attack_active,
        )
