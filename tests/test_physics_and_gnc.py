"""Physical invariant and closed-loop GNC tests for the 6-DoF quadrotor."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aerotwin.core.config import ExperimentConfig, VehicleParams
from aerotwin.core.units import GRAVITY_MPS2
from aerotwin.physics.controller import CascadedPIDController
from aerotwin.physics.quadrotor import Quadrotor6DoF

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_quadrotor.yaml"


def _default_params() -> VehicleParams:
    return ExperimentConfig.from_yaml(DEFAULT_YAML).vehicle


def test_free_fall_matches_analytic_gravity_with_zero_drag() -> None:
    base = _default_params().model_dump()
    base["linear_drag_n_s_per_m"] = (0.0, 0.0, 0.0)
    zero_drag_params = VehicleParams.model_validate(base)

    sim = Quadrotor6DoF(
        zero_drag_params,
        initial_pos_ned=(0.0, 0.0, -100.0),
        enable_ground_plane=False,
    )
    dt_s = 1.0 / 400.0
    for _ in range(400):
        sim.step((0.0, 0.0, 0.0, 0.0), dt_s)

    np.testing.assert_allclose(sim.pos_ned, [0.0, 0.0, -100.0 + 0.5 * GRAVITY_MPS2], atol=1e-4)
    np.testing.assert_allclose(sim.vel_ned, [0.0, 0.0, GRAVITY_MPS2], atol=1e-5)


def test_hover_equilibrium_holds_zero_velocity_and_attitude() -> None:
    params = _default_params()
    sim = Quadrotor6DoF(params, initial_pos_ned=(0.0, 0.0, -10.0), enable_ground_plane=False)
    hover_w = sim.allocator.hover_rotor_speed()
    dt_s = 1.0 / 400.0
    for _ in range(800):
        sim.step((hover_w, hover_w, hover_w, hover_w), dt_s)

    np.testing.assert_allclose(sim.pos_ned, [0.0, 0.0, -10.0], atol=1e-9)
    np.testing.assert_allclose(sim.vel_ned, [0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(sim.omega_body, [0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(sim.last_specific_force_body, [0.0, 0.0, -GRAVITY_MPS2], atol=1e-8)


def test_closed_loop_step_response_settles_at_target() -> None:
    params = _default_params()
    sim = Quadrotor6DoF(params, initial_pos_ned=(0.0, 0.0, 0.0))
    controller = CascadedPIDController(params)
    target = np.array([5.0, -5.0, -10.0], dtype=np.float64)
    dt_s = 1.0 / 400.0

    for _ in range(4000):
        cmd = controller.compute(
            pos_ned=sim.pos_ned,
            vel_ned=sim.vel_ned,
            quat_wxyz=sim.quat_wxyz,
            omega_body=sim.omega_body,
            target_pos_ned=target,
            dt_s=dt_s,
        )
        sim.step(cmd.rotor_speeds_radps, dt_s)

    final_err = float(np.linalg.norm(sim.pos_ned - target))
    assert final_err < 0.25
    assert abs(float(np.linalg.norm(sim.quat_wxyz)) - 1.0) < 1e-10
