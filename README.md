# AeroTwin-Sentinel X

Local-first deterministic simulation, physics-informed Digital Twin, and cyber-resilience research platform for autonomous multirotor UAVs.

## Architecture Overview

The system runs as a single modular-monolith Python package paired with a local `FastAPI` + `WebSocket` bridge and a standalone `Three.js` telemetry workbench:

- **Core Contracts (`aerotwin.core`):** `NED` world frame, `FRD` body frame, `g = 9.80665 m/s^2`, canonical scalar-first quaternions `[w, x, y, z]`, integer-tick `SimClock` (`400 Hz` physics with exact integer divisors for `200 Hz` IMU, `50 Hz` baro/mag, `10 Hz` GPS, `40 Hz` telemetry), and `SeedSequence`-isolated `PCG64` RNG streams.
- **6-DoF Physics & GNC (`aerotwin.physics`):** Classical RK4 rigid-body quadrotor dynamics, invertible X-frame control allocator, waypoint mission manager with Safe Return-to-Home (`RTH`), and cascaded outer-position / inner-attitude PID control.
- **Multi-Rate Sensor Suite (`aerotwin.sensors`):** MEMS IMU (`200 Hz`), barometer and magnetometer (`50 Hz`), and delayed GPS (`10 Hz`, `50 ms` latency) with $\sqrt{\Delta t}$-scaled random-walk bias drift.
- **Physics-Informed Digital Twin (`aerotwin.twin`):** 9-state Extended Kalman Filter (`[p_N, p_E, p_D, v_N, v_E, v_D, roll, pitch, yaw]`) running alongside a GPS-isolated 6-DoF physics twin to detect slow ramp spoofing that single-step EKF innovations absorb.
- **Isolated Cyber Lab, ML & Safety (`aerotwin.cyber`, `aerotwin.intelligence`, `aerotwin.safety`):** Bounded synthetic perturbations (`stealth_gps_drift`, `gps_replay_freeze`, `imu_bias_injection`, `actuator_degradation`), a 9-feature residual `IsolationForest` + chi-square detector with channel attribution, and autonomous sensor quarantine + RTH failover.
- **Visualization & Static Replay (`aerotwin.api`, `frontend/`):** Real-time `20 Hz` WebSocket streaming and a zero-backend static flight-recorder replay mode (`frontend/index.html` + `frontend/data/replay_bundle.js`) compatible with direct `file://` inspection and static hosting.

## Verified Closed-Loop Benchmarks

Results below come directly from `aerotwin benchmark` (`seed=42`, `duration=18.0 s`, perturbation onset `t=6.0 s`, full table in [BENCHMARKS.md](docs/BENCHMARKS.md)):

| Scenario | Failover | Precision | Recall | F1 | FPR | Latency | Pos RMSE | Max Dev | Safe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nominal` | ON | 1.000 | 1.000 | 1.000 | 0.000 | n/a | 0.28 m | 1.02 m | SAFE |
| `stealth_gps_drift` | OFF | 1.000 | 0.771 | 0.871 | 0.000 | 2750.0 ms | 6.14 m | 12.79 m | SAFE |
| `stealth_gps_drift` | ON | 1.000 | 0.771 | 0.871 | 0.000 | 2750.0 ms | 0.77 m | 3.23 m | SAFE |
| `gps_replay_freeze` | OFF | 1.000 | 0.996 | 0.998 | 0.000 | 50.0 ms | 232.21 m | 664.93 m | BREACH |
| `gps_replay_freeze` | ON | 1.000 | 0.996 | 0.998 | 0.000 | 50.0 ms | 0.36 m | 2.28 m | SAFE |
| `imu_bias_injection` | OFF | 1.000 | 0.990 | 0.995 | 0.000 | 125.0 ms | 1.39 m | 2.55 m | BREACH |
| `imu_bias_injection` | ON | 1.000 | 0.990 | 0.995 | 0.000 | 125.0 ms | 1.23 m | 3.39 m | BREACH |
| `actuator_degradation` | ON | 1.000 | 0.915 | 0.955 | 0.000 | 400.0 ms | 0.28 m | 1.02 m | SAFE |

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -e ".[dev]"

.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\pytest.exe -v

# Run a single scenario or regenerate the 10-run ablation benchmark suite:
.\.venv\Scripts\python.exe -m aerotwin.cli simulate --scenario stealth_gps_drift
.\.venv\Scripts\python.exe -m aerotwin.cli benchmark

# Launch the local FastAPI + WebSocket 3D Digital Twin bench on http://127.0.0.1:8000:
.\.venv\Scripts\python.exe -m aerotwin.cli serve --host 127.0.0.1 --port 8000
```

For serverless portfolio viewing (such as GitHub Pages or local `file://`), open `frontend/index.html` directly in any modern browser; the UI automatically falls back to `Static Replay` using `frontend/data/replay_bundle.js`.

## Known Limitations & Failure Modes

- **IMU Bias Geofence Excursion:** Although `imu_bias_injection` is detected in `125.0 ms` (`F1=0.995`) and IMU quarantine lowers position RMSE (`1.39 m` to `1.23 m`), the initial attitude transient prior to quarantine plus dead-reckoned attitude drift without optical flow can still push the airframe across the `30 m` horizontal geofence (`BREACH` in the benchmark table).
- **GPS-Isolated Twin Sensitivity to Unmodeled Wind:** Detection of `stealth_gps_drift` relies on divergence between GPS fixes and the GPS-isolated 6-DoF twin. Sustained ambient wind not observed by an airspeed sensor would shift the twin and require adaptive wind estimation or tighter drag modeling in future iterations.
- **Simulation Sandbox Scope:** No live hardware MAVLink serial/UDP bridge or external offensive tooling is included; all perturbations run inside the isolated local simulator.
