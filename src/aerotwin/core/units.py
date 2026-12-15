"""SI physical constants and NED/FRD quaternion frame utilities."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

GRAVITY_MPS2: float = 9.80665
WORLD_FRAME: str = "NED"
BODY_FRAME: str = "FRD"
QUATERNION_ORDER: str = "wxyz"


def validate_finite_vector(vec: ArrayLike, expected_len: int, name: str) -> np.ndarray:
    """Validate that input converts to a finite 1D float64 vector of fixed length."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must have shape ({expected_len},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def normalize_quaternion(q: ArrayLike) -> np.ndarray:
    """Normalize a scalar-first quaternion [w, x, y, z] to canonical upper-hemisphere sign."""
    arr = validate_finite_vector(q, 4, "quaternion")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("quaternion norm is near zero and cannot be normalized")
    unit = arr / norm
    # Enforce a canonical sign so q and -q map to the same representation in logs and diffs.
    if abs(unit[0]) > 1e-12:
        if unit[0] < 0.0:
            unit = -unit
    else:
        for component in unit[1:]:
            if abs(component) > 1e-12:
                if component < 0.0:
                    unit = -unit
                break
    return unit


def euler_zyx_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Convert intrinsic ZYX (yaw-pitch-roll) angles in radians to [w, x, y, z]."""
    for label, angle in (("roll_rad", roll_rad), ("pitch_rad", pitch_rad), ("yaw_rad", yaw_rad)):
        if not math.isfinite(angle):
            raise ValueError(f"{label} must be finite, got {angle}")

    cr = math.cos(0.5 * roll_rad)
    sr = math.sin(0.5 * roll_rad)
    cp = math.cos(0.5 * pitch_rad)
    sp = math.sin(0.5 * pitch_rad)
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return normalize_quaternion(np.array([qw, qx, qy, qz], dtype=np.float64))


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians onto the half-open interval (-pi, pi]."""
    if not math.isfinite(angle):
        raise ValueError(f"angle must be finite, got {angle}")
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped == -math.pi else wrapped


def quat_to_euler_zyx(q: ArrayLike) -> tuple[float, float, float]:
    """Extract intrinsic ZYX (roll, pitch, yaw) radians from [w, x, y, z]."""
    w, x, y, z = normalize_quaternion(q)

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return (roll, pitch, yaw)


def quat_to_rotation_matrix(q: ArrayLike) -> np.ndarray:
    """Return the 3x3 body-to-NED direction cosine matrix for [w, x, y, z]."""
    w, x, y, z = normalize_quaternion(q)
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )
