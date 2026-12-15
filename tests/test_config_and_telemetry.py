"""Tests for YAML config contracts, SHA-256 hashing, and telemetry serialization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from aerotwin.core.config import ExperimentConfig
from aerotwin.core.telemetry import (
    ControlInput,
    RigidBodyState,
    SensorObservation,
    TelemetryFrame,
    TwinEstimate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_quadrotor.yaml"


def test_load_default_quadrotor_config_and_sha256_determinism() -> None:
    cfg_a = ExperimentConfig.from_yaml(DEFAULT_YAML)
    cfg_b = ExperimentConfig.from_yaml(DEFAULT_YAML)
    assert cfg_a.experiment.name == "baseline_hover_dryrun"
    assert cfg_a.simulation.physics_hz == 400
    assert cfg_a.simulation.telemetry_hz == 40
    assert cfg_a.sha256() == cfg_b.sha256()
    assert len(cfg_a.sha256()) == 64


def test_config_rejects_invalid_physics_and_non_dividing_rates() -> None:
    base = ExperimentConfig.from_yaml(DEFAULT_YAML).model_dump()

    bad_mass = json.loads(json.dumps(base))
    bad_mass["vehicle"]["mass_kg"] = -0.5
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_mass)

    bad_inertia = json.loads(json.dumps(base))
    bad_inertia["vehicle"]["izz_kgm2"] = 0.0
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_inertia)

    bad_rate = json.loads(json.dumps(base))
    bad_rate["simulation"]["telemetry_hz"] = 30
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_rate)

    extra_field = json.loads(json.dumps(base))
    extra_field["vehicle"]["unexpected"] = 1.0
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(extra_field)


def test_telemetry_frame_json_roundtrip_separates_truth_and_observation() -> None:
    frame = TelemetryFrame(
        ground_truth=RigidBodyState(
            tick=40,
            time_s=0.1,
            pos_ned_m=(1.0, -2.0, -5.0),
            vel_ned_mps=(0.2, 0.0, -0.1),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_radps=(0.01, -0.02, 0.0),
        ),
        control=ControlInput(rotor_speeds_radps=(550.0, 550.0, 550.0, 550.0)),
        observation=SensorObservation(
            tick=40,
            time_s=0.1,
            imu_accel_body_mps2=(0.05, -0.02, -9.81),
            imu_gyro_body_radps=(0.011, -0.019, 0.002),
            baro_alt_m=None,
            gps_pos_ned_m=(1.35, -1.72, -5.2),
        ),
        twin_estimate=TwinEstimate(
            tick=40,
            time_s=0.1,
            est_pos_ned_m=(1.04, -1.96, -5.02),
            est_vel_ned_mps=(0.21, -0.01, -0.09),
            pos_std_ned_m=(0.15, 0.15, 0.22),
            anomaly_score=0.12,
        ),
    )

    encoded = json.dumps(frame.to_dict())
    restored = TelemetryFrame.from_dict(json.loads(encoded))
    assert restored == frame
    assert restored.ground_truth.pos_ned_m != restored.observation.gps_pos_ned_m
    assert restored.observation.baro_alt_m is None
