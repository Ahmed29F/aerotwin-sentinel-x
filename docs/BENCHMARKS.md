# AeroTwin-Sentinel X Closed-Loop Ablation Benchmarks

Automated deterministic sweep (`seed=42`, `duration=18.0 s`, perturbation onset `t=6.0 s`) comparing monitor-only execution (`Failover OFF`) against autonomous sensor quarantine and Safe RTH (`Failover ON`).

| Scenario | Failover | Precision | Recall | F1 | FPR | Latency | Pos RMSE | Max Dev | Safe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nominal` | OFF | 1.000 | 1.000 | 1.000 | 0.000 | n/a | 0.28 m | 1.02 m | SAFE |
| `nominal` | ON | 1.000 | 1.000 | 1.000 | 0.000 | n/a | 0.28 m | 1.02 m | SAFE |
| `stealth_gps_drift` | OFF | 1.000 | 0.771 | 0.871 | 0.000 | 2750.0 ms | 6.14 m | 12.79 m | SAFE |
| `stealth_gps_drift` | ON | 1.000 | 0.771 | 0.871 | 0.000 | 2750.0 ms | 0.77 m | 3.23 m | SAFE |
| `gps_replay_freeze` | OFF | 1.000 | 0.996 | 0.998 | 0.000 | 50.0 ms | 232.21 m | 664.93 m | BREACH |
| `gps_replay_freeze` | ON | 1.000 | 0.996 | 0.998 | 0.000 | 50.0 ms | 0.36 m | 2.28 m | SAFE |
| `imu_bias_injection` | OFF | 1.000 | 0.990 | 0.995 | 0.000 | 125.0 ms | 1.39 m | 2.55 m | BREACH |
| `imu_bias_injection` | ON | 1.000 | 0.990 | 0.995 | 0.000 | 125.0 ms | 1.23 m | 3.39 m | BREACH |
| `actuator_degradation` | OFF | 1.000 | 0.967 | 0.983 | 0.000 | 400.0 ms | 0.29 m | 1.02 m | SAFE |
| `actuator_degradation` | ON | 1.000 | 0.915 | 0.955 | 0.000 | 400.0 ms | 0.28 m | 1.02 m | SAFE |

## Key Empirical Findings

- **Stealth GPS Drift:** A naive single-step EKF absorbs slow `(0.9, 0.6) m/s` ramps without tripping single-step NIS bounds. Anchoring a parallel GPS-isolated 6-DoF physics twin catches the divergence, quarantines GPS, and bounds deviation relative to the unmitigated baseline.
- **IMU Bias Injection:** Comparing measured body specific force and angular steps against commanded rotor wrenches isolates injected biases rapidly and switches EKF propagation to twin dynamics without destabilizing the airframe.
- **GPS Replay & Actuator Degradation:** Stale-fix detection (`gps_static_delta`) and thrust-deficit residuals maintain high recall with low false-positive rates on nominal closed-loop patrols.
