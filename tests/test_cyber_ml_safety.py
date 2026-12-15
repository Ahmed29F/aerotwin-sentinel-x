"""End-to-end tests for CyberPerturbationLab, HybridAnomalyDetector, and Safety failover."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerotwin.core.config import ExperimentConfig
from aerotwin.cyber.perturbations import PerturbationType
from aerotwin.simulation.runner import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "configs" / "default_quadrotor.yaml"


@pytest.fixture(scope="module")
def fitted_detector():
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)
    return SimulationRunner.fit_nominal_detector(cfg, duration_s=12.0)


def test_nominal_flight_low_fpr_and_rmse(fitted_detector) -> None:
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)
    res = SimulationRunner.run_scenario(
        cfg,
        scenario="nominal",
        failover_enabled=True,
        detector=fitted_detector,
        duration_s=16.0,
    )
    assert res.metrics["fpr"] <= 0.05
    assert res.metrics["rmse_pos_m"] < 0.7
    assert res.metrics["mission_safe"] is True


@pytest.mark.parametrize(
    "scenario",
    [
        "stealth_gps_drift",
        "gps_replay_freeze",
        "imu_bias_injection",
        "actuator_degradation",
    ],
)
def test_attack_scenarios_detected_with_high_f1_and_low_latency(
    fitted_detector, scenario: PerturbationType
) -> None:
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)
    res = SimulationRunner.run_scenario(
        cfg,
        scenario=scenario,
        failover_enabled=True,
        detector=fitted_detector,
        start_time_s=6.0,
        duration_s=18.0,
    )
    assert res.metrics["recall"] >= 0.70, f"{scenario} metrics: {res.metrics}"
    assert res.metrics["f1"] >= 0.75, f"{scenario} metrics: {res.metrics}"
    assert res.metrics["detection_latency_ms"] is not None
    assert res.metrics["detection_latency_ms"] < 3500.0


def test_closed_loop_ablation_failover_reduces_gps_spoofing_deviation(fitted_detector) -> None:
    cfg = ExperimentConfig.from_yaml(DEFAULT_YAML)
    no_failover = SimulationRunner.run_scenario(
        cfg,
        scenario="stealth_gps_drift",
        failover_enabled=False,
        detector=fitted_detector,
        start_time_s=6.0,
        duration_s=18.0,
    )
    with_failover = SimulationRunner.run_scenario(
        cfg,
        scenario="stealth_gps_drift",
        failover_enabled=True,
        detector=fitted_detector,
        start_time_s=6.0,
        duration_s=18.0,
    )
    assert with_failover.metrics["failover_triggered"] is True
    assert with_failover.metrics["max_deviation_m"] < no_failover.metrics["max_deviation_m"]
