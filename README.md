# AeroTwin-Sentinel X

Local-first deterministic simulation and experiment-tracking platform for UAV 6-DoF physics, digital twin state estimation, and isolated sensor anomaly research.

## Project Status: Phase 0 (Foundation)

Phase 0 establishes the non-negotiable engineering invariants before implementing rigid-body dynamics and flight control:

- **SI Units & Frame Contracts (`aerotwin.core.units`):** `NED` world frame, `FRD` body frame, `g = 9.80665 m/s^2`, scalar-first unit quaternions `[w, x, y, z]`, and finite-vector checks.
- **Stream-Isolated Determinism (`aerotwin.core.rng`):** `SeedBank` spawns isolated `PCG64` child streams (`physics`, `imu`, `baro`, `gps`, `mag`, `faults`, `ml`) from one master seed so fault draws do not perturb baseline sensor streams.
- **Drift-Free Multi-Rate Clock (`aerotwin.core.clock`):** Integer-tick `SimClock` driving `400 Hz` physics with exact integer strides for `200 Hz` IMU, `50 Hz` barometer, `10 Hz` GPS, and `40 Hz` telemetry export.
- **Typed Config & Hot-Path Telemetry (`aerotwin.core.config`, `aerotwin.core.telemetry`):** Frozen Pydantic v2 YAML config schemas with canonical SHA-256 hashing, paired with `@dataclass(slots=True)` telemetry containers separating `RigidBodyState` (ground truth) from `SensorObservation` and `TwinEstimate`.
- **Local Provenance (`aerotwin.storage.registry`):** SQLite WAL registry recording `run_id`, `git_commit`, `seed`, `config_sha256`, run status, and metrics.

## Planned Roadmap

1. **Phase 1:** 6-DoF RK4 rigid-body quadrotor physics and cascaded PID GNC loop.
2. **Phase 2:** Multi-rate stochastic sensor suite (`IMU`, `Baro`, `GPS`, `Mag`) with bias random walk and latency.
3. **Phase 3:** Digital Twin parallel model and Extended Kalman Filter (`EKF`) with innovation residuals (`NIS`).
4. **Phase 4:** Isolated cyber-perturbation lab (`GPS drift`, `IMU bias`, `replay`) + ML residual detector + safe failover controller.
5. **Phase 5:** `FastAPI` + `WebSocket` telemetry bridge, `Three.js` 3D digital twin + $3\sigma$ covariance visualizer, and static flight-recorder export.
6. **Phase 6:** Automated ablation benchmarks and research report export.

## Setup & Verification (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\pytest.exe -v

.\.venv\Scripts\python.exe -m aerotwin.cli status
.\.venv\Scripts\python.exe -m aerotwin.cli dry-run --seed 42 --duration 1.0
```

## Current Limitations

- Phase 0 includes no flight dynamics, closed-loop controller, sensor noise generators, EKF estimator, or ML anomaly detector yet; `dry-run` verifies clock strides, RNG seeding, telemetry serialization, and SQLite provenance only.
- No live hardware MAVLink bridge or external offensive tooling is included in this local research sandbox.
