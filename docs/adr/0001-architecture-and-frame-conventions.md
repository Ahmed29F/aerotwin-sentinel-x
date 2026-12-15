# ADR-0001: Modular Monolith Architecture, Coordinate Frames, and Reproducibility Contracts

- **Status:** Accepted
- **Date:** 2026-12-15
- **Scope:** Phase 0 Foundation (`aerotwin-sentinel-x`)

## Context

AeroTwin-Sentinel X targets repeatable local-first research into quadrotor 6-DoF dynamics, EKF-based digital twin state estimation, and isolated sensor anomaly / cyber-perturbation detection. Running high-rate physics (`400 Hz`) alongside asynchronous sensor streams (`IMU 200 Hz`, `Baro 50 Hz`, `GPS 10 Hz`) requires deterministic timing, strict physical units, and zero-cost local execution on Windows 11.

## Decisions

### 1. Modular Monolith Before Distributed Services
All simulation, estimation, fault injection, and tracking modules live inside a single Python package (`src/aerotwin/`). Separating physics and estimation across network microservices adds IPC serialization latency and non-deterministic scheduling jitter without solving any bottleneck on a single workstation.

### 2. World/Body Frames and Quaternion Convention
- **World frame:** North-East-Down (`NED`), meters, right-handed.
- **Body frame:** Forward-Right-Down (`FRD`), meters, right-handed.
- **Attitude:** Scalar-first unit quaternions `[qw, qx, qy, qz]` canonicalized to the upper hemisphere (`qw >= 0` when `|qw| > 1e-12`) to prevent antipodal sign flips in logs and diffs.
- **Units:** Strict SI everywhere (`kg`, `m`, `s`, `rad`, `N`, `N*m`), with `g = 9.80665 m/s^2`.

### 3. Hot-Path Dataclasses vs. Boundary Pydantic
Pydantic v2 (`extra="forbid"`, `frozen=True`) validates YAML configurations once at process startup. Inside the `400 Hz` loop, telemetry structs (`RigidBodyState`, `ControlInput`, `SensorObservation`, `TwinEstimate`, `TelemetryFrame`) use `@dataclass(slots=True)` to eliminate per-tick dictionary allocations and schema validation overhead.

### 4. Integer-Tick Multi-Rate Scheduler
Accumulating floating-point `t += 0.0025` introduces drift over long runs and breaks modulo triggers. `SimClock` advances an integer `tick` counter and derives `time_s = tick / physics_hz`. Subsystem rates must evenly divide `physics_hz` (for `400 Hz`: `imu=200`, `baro=50`, `gps=10`, `telemetry=40`). Non-dividing rates are rejected at configuration load time.

### 5. Stream-Isolated RNG via SeedSequence
`SeedBank` spawns one independent `PCG64` child stream per subsystem (`physics`, `imu`, `baro`, `gps`, `mag`, `faults`, `ml`). Enabling or modifying a fault injector draws only from `faults`, leaving `physics` and nominal sensor noise realizations bit-identical across A/B runs.

### 6. Future Serverless Replay Export
To demonstrate experiments in static web portfolios without requiring visitors to run a local Python backend, telemetry snapshots implement explicit `to_dict()` / `from_dict()` serialization as the basis for a planned `.atsx.json` flight-recorder export in Phase 5.

## Consequences

- Every subsystem boundary enforces explicit SI types and deterministic seeds.
- Adding a new sensor stream requires choosing an integer divisor of `physics_hz`.
- SQLite connections in `ExperimentRegistry` are explicitly closed on every operation (`contextlib.closing`) to prevent Windows file-handle locks during test cleanup and concurrent reads.
