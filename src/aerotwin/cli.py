"""Command-line interface for AeroTwin-Sentinel X status checks and dry runs."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy

from aerotwin import __version__
from aerotwin.core.clock import SimClock
from aerotwin.core.config import ExperimentConfig
from aerotwin.core.logging import configure_logging
from aerotwin.core.rng import SeedBank
from aerotwin.core.telemetry import (
    ControlInput,
    RigidBodyState,
    SensorObservation,
    TelemetryFrame,
)
from aerotwin.core.units import (
    BODY_FRAME,
    GRAVITY_MPS2,
    QUATERNION_ORDER,
    WORLD_FRAME,
)
from aerotwin.storage.registry import ExperimentRegistry


def _detect_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        commit = result.stdout.strip()
        return commit if commit else "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"


def _apply_overrides(
    config: ExperimentConfig,
    seed: int | None,
    duration_s: float | None,
) -> ExperimentConfig:
    if seed is None and duration_s is None:
        return config
    raw = config.model_dump()
    if seed is not None:
        raw["experiment"]["seed"] = seed
    if duration_s is not None:
        raw["experiment"]["duration_s"] = duration_s
    return ExperimentConfig.model_validate(raw)


def _cmd_status() -> int:
    commit = _detect_git_commit()
    rows = [
        ("package", f"aerotwin-sentinel-x {__version__}"),
        ("python", platform.python_version()),
        ("numpy", np.__version__),
        ("scipy", scipy.__version__),
        ("git_commit", commit),
        ("frames", f"world={WORLD_FRAME}, body={BODY_FRAME}, quat={QUATERNION_ORDER}"),
        ("gravity_mps2", f"{GRAVITY_MPS2:.5f}"),
    ]
    width = max(len(k) for k, _ in rows)
    print("AeroTwin-Sentinel X Status")
    print("-" * 56)
    for key, val in rows:
        print(f"{key:<{width}} : {val}")
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    logger = configure_logging(level="INFO")
    config = ExperimentConfig.from_yaml(Path(args.config))
    config = _apply_overrides(config, seed=args.seed, duration_s=args.duration)

    clock = SimClock(physics_hz=config.simulation.physics_hz)
    clock.register_rate("imu", config.simulation.imu_hz)
    clock.register_rate("baro", config.simulation.baro_hz)
    clock.register_rate("gps", config.simulation.gps_hz)
    clock.register_rate("telemetry", config.simulation.telemetry_hz)

    seeds = SeedBank(master_seed=config.experiment.seed)
    registry = ExperimentRegistry(db_path=Path(args.db))
    git_commit = _detect_git_commit()
    run_id = registry.start_run(config=config, git_commit=git_commit)

    counts = {"physics": 0, "imu": 0, "baro": 0, "gps": 0, "telemetry": 0}
    sample_frames: list[TelemetryFrame] = []
    total_ticks = clock.total_ticks(config.experiment.duration_s)

    try:
        physics_rng = seeds.stream("physics")
        for _ in range(total_ticks):
            counts["physics"] += 1
            imu_due = clock.is_due("imu")
            baro_due = clock.is_due("baro")
            gps_due = clock.is_due("gps")
            telemetry_due = clock.is_due("telemetry")

            if imu_due:
                counts["imu"] += 1
            if baro_due:
                counts["baro"] += 1
            if gps_due:
                counts["gps"] += 1
            if telemetry_due:
                counts["telemetry"] += 1
                if len(sample_frames) < 5:
                    jitter = float(physics_rng.normal(0.0, 1e-6))
                    state = RigidBodyState(
                        tick=clock.tick,
                        time_s=clock.time_s,
                        pos_ned_m=(0.0, 0.0, jitter),
                        vel_ned_mps=(0.0, 0.0, 0.0),
                        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                        omega_body_radps=(0.0, 0.0, 0.0),
                    )
                    control = ControlInput(rotor_speeds_radps=(0.0, 0.0, 0.0, 0.0))
                    obs = SensorObservation(
                        tick=clock.tick,
                        time_s=clock.time_s,
                        imu_accel_body_mps2=(0.0, 0.0, -GRAVITY_MPS2) if imu_due else None,
                        imu_gyro_body_radps=(0.0, 0.0, 0.0) if imu_due else None,
                        baro_alt_m=0.0 if baro_due else None,
                        gps_pos_ned_m=(0.0, 0.0, 0.0) if gps_due else None,
                    )
                    sample_frames.append(
                        TelemetryFrame(ground_truth=state, control=control, observation=obs)
                    )
            clock.step()

        metrics = {
            "total_ticks": total_ticks,
            "simulated_duration_s": clock.time_s,
            "counts": counts,
            "sample_frames_captured": len(sample_frames),
            "rng_manifest": seeds.export_manifest(),
        }
        registry.complete_run(run_id=run_id, metrics=metrics)
        logger.info("Completed dry-run %s (%d ticks)", run_id, total_ticks)
    except Exception as exc:
        registry.fail_run(run_id=run_id, error_message=str(exc))
        raise

    print("")
    print("Dry-Run Summary")
    print("+----------------+------------+")
    print(f"| {'run_id':<14} | {run_id[:10]:<10} |")
    print(f"| {'seed':<14} | {config.experiment.seed:<10} |")
    print(f"| {'duration_s':<14} | {clock.time_s:<10.3f} |")
    for key in ("physics", "imu", "baro", "gps", "telemetry"):
        print(f"| {key + '_ticks':<14} | {counts[key]:<10} |")
    print("+----------------+------------+")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aerotwin",
        description="AeroTwin-Sentinel X local research simulation CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="Display environment, git, and frame contracts.")

    dry_run_parser = subparsers.add_parser(
        "dry-run",
        help="Execute a deterministic multi-rate timing and registry dry-run.",
    )
    dry_run_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default_quadrotor.yaml"),
        help="Path to experiment YAML configuration.",
    )
    dry_run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override master RNG seed.",
    )
    dry_run_parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Override simulation duration in seconds.",
    )
    dry_run_parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/runs/registry.db"),
        help="Path to SQLite experiment registry database.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "status":
        return _cmd_status()
    if args.command == "dry-run":
        return _cmd_dry_run(args)
    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
