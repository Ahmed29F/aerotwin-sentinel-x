"""Invariant tests for SI unit checks, quaternion canonicalization, and NED/FRD rotations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aerotwin.core.units import (
    GRAVITY_MPS2,
    euler_zyx_to_quat,
    normalize_quaternion,
    quat_to_rotation_matrix,
    validate_finite_vector,
)


def test_gravity_constant() -> None:
    assert math.isclose(GRAVITY_MPS2, 9.80665, rel_tol=0.0, abs_tol=1e-12)


def test_validate_finite_vector_rejects_bad_shape_and_non_finite() -> None:
    with pytest.raises(ValueError):
        validate_finite_vector([1.0, 2.0], 3, "vec")
    with pytest.raises(ValueError):
        validate_finite_vector([[1.0, 2.0, 3.0]], 3, "vec")
    with pytest.raises(ValueError):
        validate_finite_vector([1.0, float("nan"), 3.0], 3, "vec")
    with pytest.raises(ValueError):
        validate_finite_vector([1.0, float("inf"), 3.0], 3, "vec")


def test_normalize_quaternion_canonical_sign_and_zero_rejection() -> None:
    q_pos = normalize_quaternion([0.5, -0.5, 0.5, -0.5])
    q_neg = normalize_quaternion([-0.5, 0.5, -0.5, 0.5])
    assert q_pos[0] > 0.0
    np.testing.assert_allclose(q_pos, q_neg, atol=1e-12)

    q_zero_w = normalize_quaternion([0.0, -1.0, 0.0, 0.0])
    np.testing.assert_allclose(q_zero_w, [0.0, 1.0, 0.0, 0.0], atol=1e-12)

    with pytest.raises(ValueError):
        normalize_quaternion([0.0, 0.0, 0.0, 0.0])


def test_rotation_matrix_so3_invariants_across_random_quaternions() -> None:
    rng = np.random.default_rng(12345)
    identity = np.eye(3, dtype=np.float64)
    for _ in range(100):
        q_raw = rng.normal(size=4)
        rot = quat_to_rotation_matrix(q_raw)
        np.testing.assert_allclose(rot.T @ rot, identity, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)


def test_euler_zyx_known_axis_rotations_frd_to_ned() -> None:
    # +90 deg yaw turns body Forward (+X) to East (+Y in NED).
    rot_yaw = quat_to_rotation_matrix(euler_zyx_to_quat(0.0, 0.0, math.pi / 2.0))
    np.testing.assert_allclose(rot_yaw @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)

    # +90 deg pitch tilts nose up (-Z in NED).
    rot_pitch = quat_to_rotation_matrix(euler_zyx_to_quat(0.0, math.pi / 2.0, 0.0))
    np.testing.assert_allclose(
        rot_pitch @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, -1.0], atol=1e-12
    )

    # +90 deg roll tilts right wing (+Y body) down (+Z in NED).
    rot_roll = quat_to_rotation_matrix(euler_zyx_to_quat(math.pi / 2.0, 0.0, 0.0))
    np.testing.assert_allclose(rot_roll @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-12)
