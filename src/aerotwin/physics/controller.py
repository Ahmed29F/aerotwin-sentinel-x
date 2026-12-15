"""Waypoint mission manager and cascaded PID GNC controller."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from aerotwin.core.config import VehicleParams
from aerotwin.core.telemetry import ControlInput
from aerotwin.core.units import GRAVITY_MPS2, quat_to_euler_zyx, wrap_angle_rad
from aerotwin.physics.quadrotor import ControlAllocator

DEFAULT_PATROL_WAYPOINTS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, -10.0),
    (14.0, 0.0, -10.0),
    (14.0, 14.0, -12.0),
    (0.0, 14.0, -10.0),
    (0.0, 0.0, -10.0),
)


class WaypointMission:
    """Ordered NED waypoint sequence with Safe Return-to-Home (RTH) override."""

    def __init__(
        self,
        waypoints: tuple[tuple[float, float, float], ...] = DEFAULT_PATROL_WAYPOINTS,
        acceptance_radius_m: float = 1.2,
    ) -> None:
        if not waypoints:
            raise ValueError("WaypointMission requires at least one waypoint")
        self._waypoints = [np.asarray(wp, dtype=np.float64) for wp in waypoints]
        self._acceptance_radius_m = float(acceptance_radius_m)
        self._index = 0
        self._rth_target: np.ndarray | None = None

    @property
    def active_index(self) -> int:
        return self._index

    @property
    def is_rth(self) -> bool:
        return self._rth_target is not None

    def current_target(self, pos_ned: ArrayLike) -> np.ndarray:
        """Advance waypoint if within acceptance radius and return active NED target."""
        if self._rth_target is not None:
            return self._rth_target.copy()

        pos = np.asarray(pos_ned, dtype=np.float64)
        target = self._waypoints[self._index]
        if self._index < len(self._waypoints) - 1:
            if float(np.linalg.norm(target - pos)) < self._acceptance_radius_m:
                self._index += 1
                target = self._waypoints[self._index]
        return target.copy()

    def trigger_rth(self, home_ned: tuple[float, float, float] = (0.0, 0.0, -8.0)) -> None:
        """Lock mission target to a safe Return-to-Home hover point."""
        self._rth_target = np.asarray(home_ned, dtype=np.float64)


class CascadedPIDController:
    """Outer NED position PID feeding an inner attitude/rate PD controller."""

    def __init__(self, params: VehicleParams) -> None:
        self._params = params
        self._allocator = ControlAllocator(params)

        self._kp_xy = 2.2
        self._kd_xy = 2.8
        self._ki_xy = 0.08
        self._kp_z = 3.5
        self._kd_z = 3.4
        self._ki_z = 0.25

        # Inner attitude gains produce desired body moments (N*m) directly.
        self._kp_att = 3.5
        self._kd_att = 0.55
        self._kp_yaw = 2.0
        self._kd_yaw = 0.45
        self._max_tilt_rad = 0.42

        self._int_xy = np.zeros(2, dtype=np.float64)
        self._int_z = 0.0

    def reset(self) -> None:
        """Clear accumulated integral terms between simulation runs."""
        self._int_xy.fill(0.0)
        self._int_z = 0.0

    def compute(
        self,
        pos_ned: ArrayLike,
        vel_ned: ArrayLike,
        quat_wxyz: ArrayLike,
        omega_body: ArrayLike,
        target_pos_ned: ArrayLike,
        dt_s: float,
        target_yaw_rad: float = 0.0,
    ) -> ControlInput:
        """Compute four saturated rotor speeds (rad/s) for the current control step."""
        pos = np.asarray(pos_ned, dtype=np.float64)
        vel = np.asarray(vel_ned, dtype=np.float64)
        omega = np.asarray(omega_body, dtype=np.float64)
        target = np.asarray(target_pos_ned, dtype=np.float64)

        pos_err = target - pos
        self._int_xy = np.clip(self._int_xy + pos_err[0:2] * dt_s, -1.5, 1.5)
        self._int_z = float(np.clip(self._int_z + pos_err[2] * dt_s, -2.0, 2.0))

        accel_n = (
            self._kp_xy * pos_err[0] - self._kd_xy * vel[0] + self._ki_xy * self._int_xy[0]
        )
        accel_e = (
            self._kp_xy * pos_err[1] - self._kd_xy * vel[1] + self._ki_xy * self._int_xy[1]
        )
        accel_d = self._kp_z * pos_err[2] - self._kd_z * vel[2] + self._ki_z * self._int_z

        roll, pitch, yaw = quat_to_euler_zyx(quat_wxyz)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        a_fwd = accel_n * cos_yaw + accel_e * sin_yaw
        a_right = -accel_n * sin_yaw + accel_e * cos_yaw
        vertical_specific = max(GRAVITY_MPS2 - accel_d, 2.0)

        # In FRD, positive pitch tilts nose up (-x thrust), positive roll tilts right (+y thrust).
        pitch_ref = float(
            np.clip(math.atan2(-a_fwd, vertical_specific), -self._max_tilt_rad, self._max_tilt_rad)
        )
        roll_ref = float(
            np.clip(math.atan2(a_right, vertical_specific), -self._max_tilt_rad, self._max_tilt_rad)
        )

        tilt_cos = max(math.cos(roll) * math.cos(pitch), 0.5)
        thrust_n = self._params.mass_kg * max(GRAVITY_MPS2 - accel_d, 1.0) / tilt_cos

        roll_err = wrap_angle_rad(roll_ref - roll)
        pitch_err = wrap_angle_rad(pitch_ref - pitch)
        yaw_err = wrap_angle_rad(target_yaw_rad - yaw)

        tau_x = self._kp_att * roll_err - self._kd_att * omega[0]
        tau_y = self._kp_att * pitch_err - self._kd_att * omega[1]
        tau_z = self._kp_yaw * yaw_err - self._kd_yaw * omega[2]

        rotors = self._allocator.wrench_to_rotors(thrust_n, np.array([tau_x, tau_y, tau_z]))
        return ControlInput(rotor_speeds_radps=rotors)
