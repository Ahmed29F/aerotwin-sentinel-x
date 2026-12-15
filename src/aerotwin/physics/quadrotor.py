"""6-DoF rigid-body quadrotor dynamics integrated with 4th-order Runge-Kutta."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from aerotwin.core.config import VehicleParams
from aerotwin.core.telemetry import RigidBodyState
from aerotwin.core.units import (
    GRAVITY_MPS2,
    normalize_quaternion,
    quat_to_rotation_matrix,
    validate_finite_vector,
)


class ControlAllocator:
    """Bidirectional X-frame quadrotor mixer between rotor speeds and body wrenches.

    Rotor layout in FRD body frame:
      R0: Front-Right (+x, +y), CCW
      R1: Rear-Left   (-x, -y), CCW
      R2: Front-Left  (+x, -y), CW
      R3: Rear-Right  (-x, +y), CW
    """

    def __init__(self, params: VehicleParams) -> None:
        self._params = params
        k_t = params.thrust_coeff_n_per_rad2s2
        k_q = params.torque_coeff_nm_per_rad2s2
        d = params.arm_length_m / math.sqrt(2.0)

        self._allocation = np.array(
            [
                [k_t, k_t, k_t, k_t],
                [-d * k_t, d * k_t, d * k_t, -d * k_t],
                [d * k_t, -d * k_t, d * k_t, -d * k_t],
                [-k_q, -k_q, k_q, k_q],
            ],
            dtype=np.float64,
        )
        self._inv_allocation = np.linalg.inv(self._allocation)
        self._max_omega_sq = params.max_rotor_rad_s**2

    def hover_rotor_speed(self) -> float:
        """Rotor speed in rad/s balancing gravitational weight across four equal rotors."""
        return math.sqrt(
            self._params.mass_kg
            * GRAVITY_MPS2
            / (4.0 * self._params.thrust_coeff_n_per_rad2s2)
        )

    def rotors_to_wrench(
        self,
        rotor_speeds_radps: ArrayLike,
        efficiency: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> tuple[float, np.ndarray]:
        """Map rotor speeds (rad/s) and per-rotor health to total thrust and body torques."""
        speeds = np.clip(
            validate_finite_vector(rotor_speeds_radps, 4, "rotor_speeds_radps"),
            0.0,
            self._params.max_rotor_rad_s,
        )
        eff = np.clip(validate_finite_vector(efficiency, 4, "efficiency"), 0.0, 1.0)
        omega_sq = eff * (speeds * speeds)
        wrench = self._allocation @ omega_sq
        return float(wrench[0]), wrench[1:4].copy()

    def wrench_to_rotors(
        self,
        thrust_n: float,
        tau_body_nm: ArrayLike,
    ) -> tuple[float, float, float, float]:
        """Solve for saturated rotor speeds (rad/s) given desired thrust and body moments."""
        tau = validate_finite_vector(tau_body_nm, 3, "tau_body_nm")
        wrench = np.array([float(thrust_n), tau[0], tau[1], tau[2]], dtype=np.float64)
        omega_sq = np.clip(self._inv_allocation @ wrench, 0.0, self._max_omega_sq)
        speeds = np.sqrt(omega_sq)
        return (float(speeds[0]), float(speeds[1]), float(speeds[2]), float(speeds[3]))


@dataclass(slots=True)
class _Derivatives:
    state_dot: np.ndarray
    accel_ned: np.ndarray


class Quadrotor6DoF:
    """Continuous-time 6-DoF quadrotor dynamics with RK4 integration."""

    def __init__(
        self,
        params: VehicleParams,
        initial_pos_ned: tuple[float, float, float] = (0.0, 0.0, 0.0),
        enable_ground_plane: bool = True,
    ) -> None:
        self.params = params
        self.allocator = ControlAllocator(params)
        self.enable_ground_plane = enable_ground_plane

        pos0 = validate_finite_vector(initial_pos_ned, 3, "initial_pos_ned")
        self._state = np.zeros(13, dtype=np.float64)
        self._state[0:3] = pos0
        self._state[6] = 1.0  # Identity quaternion [w=1, x=0, y=0, z=0]

        self._inertia = np.array(
            [params.ixx_kgm2, params.iyy_kgm2, params.izz_kgm2],
            dtype=np.float64,
        )
        self._inv_inertia = 1.0 / self._inertia
        self._drag = np.array(params.linear_drag_n_s_per_m, dtype=np.float64)
        self._gravity_ned = np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)
        self.last_specific_force_body = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)

    @property
    def pos_ned(self) -> np.ndarray:
        return self._state[0:3].copy()

    @property
    def vel_ned(self) -> np.ndarray:
        return self._state[3:6].copy()

    @property
    def quat_wxyz(self) -> np.ndarray:
        return self._state[6:10].copy()

    @property
    def omega_body(self) -> np.ndarray:
        return self._state[10:13].copy()

    def _derivatives(
        self,
        state: np.ndarray,
        thrust_n: float,
        tau_body_nm: np.ndarray,
        wind_accel_ned: np.ndarray,
    ) -> _Derivatives:
        vel = state[3:6]
        quat = normalize_quaternion(state[6:10])
        omega = state[10:13]

        rot_b2n = quat_to_rotation_matrix(quat)
        thrust_body = np.array([0.0, 0.0, -thrust_n], dtype=np.float64)
        accel_ned = (
            self._gravity_ned
            + (rot_b2n @ thrust_body) / self.params.mass_kg
            - (self._drag * vel) / self.params.mass_kg
            + wind_accel_ned
        )

        qw, qx, qy, qz = quat
        ox, oy, oz = omega
        q_dot = 0.5 * np.array(
            [
                -(qx * ox + qy * oy + qz * oz),
                qw * ox + qy * oz - qz * oy,
                qw * oy - qx * oz + qz * ox,
                qw * oz + qx * oy - qy * ox,
            ],
            dtype=np.float64,
        )

        # Euler rigid-body rotational equation: I * omega_dot = tau - omega x (I * omega).
        gyro_coupling = np.cross(omega, self._inertia * omega)
        omega_dot = (tau_body_nm - gyro_coupling) * self._inv_inertia

        dot = np.empty(13, dtype=np.float64)
        dot[0:3] = vel
        dot[3:6] = accel_ned
        dot[6:10] = q_dot
        dot[10:13] = omega_dot
        return _Derivatives(state_dot=dot, accel_ned=accel_ned)

    def step(
        self,
        rotor_speeds_radps: ArrayLike,
        dt_s: float,
        wind_accel_ned: tuple[float, float, float] = (0.0, 0.0, 0.0),
        motor_efficiency: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        """Advance rigid-body state by dt_s seconds using classical RK4."""
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be finite and positive, got {dt_s}")
        wind = validate_finite_vector(wind_accel_ned, 3, "wind_accel_ned")
        thrust_n, tau_body = self.allocator.rotors_to_wrench(
            rotor_speeds_radps, efficiency=motor_efficiency
        )

        s0 = self._state
        k1 = self._derivatives(s0, thrust_n, tau_body, wind)
        k2 = self._derivatives(s0 + 0.5 * dt_s * k1.state_dot, thrust_n, tau_body, wind)
        k3 = self._derivatives(s0 + 0.5 * dt_s * k2.state_dot, thrust_n, tau_body, wind)
        k4 = self._derivatives(s0 + dt_s * k3.state_dot, thrust_n, tau_body, wind)

        next_state = s0 + (dt_s / 6.0) * (
            k1.state_dot + 2.0 * k2.state_dot + 2.0 * k3.state_dot + k4.state_dot
        )
        next_state[6:10] = normalize_quaternion(next_state[6:10])

        if self.enable_ground_plane and next_state[2] >= 0.0 and next_state[5] > 0.0:
            next_state[2] = 0.0
            next_state[5] = 0.0

        self._state = next_state

        rot_b2n = quat_to_rotation_matrix(self._state[6:10])
        end_deriv = self._derivatives(self._state, thrust_n, tau_body, wind)
        self.last_specific_force_body = rot_b2n.T @ (end_deriv.accel_ned - self._gravity_ned)

    def to_rigid_body_state(self, tick: int, time_s: float) -> RigidBodyState:
        """Export current physical ground truth into a lightweight Telemetry struct."""
        s = self._state
        return RigidBodyState(
            tick=tick,
            time_s=time_s,
            pos_ned_m=(float(s[0]), float(s[1]), float(s[2])),
            vel_ned_mps=(float(s[3]), float(s[4]), float(s[5])),
            quat_wxyz=(float(s[6]), float(s[7]), float(s[8]), float(s[9])),
            omega_body_radps=(float(s[10]), float(s[11]), float(s[12])),
        )
