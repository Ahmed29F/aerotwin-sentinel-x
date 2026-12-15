"""Pydantic v2 configuration contracts with strict SI and multi-rate validation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _check_finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return value


class SimulationConfig(BaseModel):
    """Multi-rate simulation frequencies in Hz."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    physics_hz: int = Field(gt=0)
    imu_hz: int = Field(gt=0)
    baro_hz: int = Field(gt=0)
    gps_hz: int = Field(gt=0)
    telemetry_hz: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_integer_divisors(self) -> SimulationConfig:
        rates = {
            "imu_hz": self.imu_hz,
            "baro_hz": self.baro_hz,
            "gps_hz": self.gps_hz,
            "telemetry_hz": self.telemetry_hz,
        }
        for name, rate in rates.items():
            if rate > self.physics_hz or (self.physics_hz % rate) != 0:
                raise ValueError(
                    f"{name}={rate} must be <= physics_hz={self.physics_hz} "
                    "and evenly divide physics_hz"
                )
        return self


class VehicleParams(BaseModel):
    """Rigid-body quadrotor parameters expressed exclusively in SI units."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mass_kg: float = Field(gt=0.0)
    arm_length_m: float = Field(gt=0.0)
    ixx_kgm2: float = Field(gt=0.0)
    iyy_kgm2: float = Field(gt=0.0)
    izz_kgm2: float = Field(gt=0.0)
    thrust_coeff_n_per_rad2s2: float = Field(gt=0.0)
    torque_coeff_nm_per_rad2s2: float = Field(gt=0.0)
    max_rotor_rad_s: float = Field(gt=0.0)
    linear_drag_n_s_per_m: tuple[float, float, float]

    @field_validator(
        "mass_kg",
        "arm_length_m",
        "ixx_kgm2",
        "iyy_kgm2",
        "izz_kgm2",
        "thrust_coeff_n_per_rad2s2",
        "torque_coeff_nm_per_rad2s2",
        "max_rotor_rad_s",
    )
    @classmethod
    def _validate_positive_finite(cls, value: float) -> float:
        return _check_finite(value, "vehicle scalar parameter")

    @field_validator("linear_drag_n_s_per_m")
    @classmethod
    def _validate_non_negative_drag(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        for idx, coeff in enumerate(value):
            _check_finite(coeff, f"linear_drag_n_s_per_m[{idx}]")
            if coeff < 0.0:
                raise ValueError(f"linear_drag_n_s_per_m[{idx}] must be >= 0, got {coeff}")
        return value


class ExperimentMetadata(BaseModel):
    """Top-level run metadata and deterministic execution bounds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    duration_s: float = Field(gt=0.0)

    @field_validator("name")
    @classmethod
    def _validate_non_blank_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("experiment.name must not be blank")
        return stripped

    @field_validator("duration_s")
    @classmethod
    def _validate_finite_duration(cls, value: float) -> float:
        return _check_finite(value, "duration_s")


class ExperimentConfig(BaseModel):
    """Root validated configuration contract for a simulation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment: ExperimentMetadata
    simulation: SimulationConfig
    vehicle: VehicleParams

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        """Load and validate an ExperimentConfig from a UTF-8 YAML file."""
        raw_text = path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping at root of {path}")
        return cls.model_validate(loaded)

    def to_canonical_json(self) -> str:
        """Serialize configuration into deterministic canonical JSON for hashing."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )

    def sha256(self) -> str:
        """Compute the SHA-256 hex digest of the canonical configuration JSON."""
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()
