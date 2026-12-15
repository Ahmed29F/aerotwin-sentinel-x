"""FastAPI REST endpoints, static UI serving, and interactive 20 Hz WebSocket stream."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aerotwin import __version__
from aerotwin.core.clock import SimClock
from aerotwin.core.config import ExperimentConfig
from aerotwin.core.rng import SeedBank
from aerotwin.cyber.perturbations import (
    SCENARIO_CATALOG,
    CyberPerturbationLab,
    PerturbationConfig,
    PerturbationType,
)
from aerotwin.intelligence.detector import (
    DetectionDecision,
    HybridAnomalyDetector,
    ResidualState,
)
from aerotwin.physics.controller import CascadedPIDController, WaypointMission
from aerotwin.physics.quadrotor import Quadrotor6DoF
from aerotwin.safety.engine import SafetyDecisionEngine
from aerotwin.sensors.suite import SensorNoiseConfig, SensorSuite
from aerotwin.simulation.runner import SimulationRunner
from aerotwin.storage.registry import ExperimentRegistry
from aerotwin.twin.ekf import DigitalTwinEKF


class SimulateRequest(BaseModel):
    """Payload for batch closed-loop scenario execution."""

    scenario: PerturbationType = "stealth_gps_drift"
    seed: int = Field(default=42, ge=0)
    duration_s: float = Field(default=18.0, gt=1.0, le=60.0)
    failover_enabled: bool = True
    start_time_s: float = Field(default=6.0, ge=0.0)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_short_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        return out.stdout.strip() or "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"


def create_app(
    config_path: Path | None = None,
    db_path: Path | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the AeroTwin-Sentinel X FastAPI application."""
    root = _repo_root()
    resolved_config = config_path or (root / "configs" / "default_quadrotor.yaml")
    resolved_db = db_path or (root / "data" / "runs" / "registry.db")
    resolved_frontend = frontend_dir or (root / "frontend")
    benchmarks_path = root / "data" / "benchmarks" / "ablation_results.json"

    app = FastAPI(title="AeroTwin-Sentinel X", version=__version__)

    state_cache: dict[str, Any] = {"detector": None}

    def _get_config() -> ExperimentConfig:
        return ExperimentConfig.from_yaml(resolved_config)

    def _get_detector(cfg: ExperimentConfig) -> HybridAnomalyDetector:
        if state_cache["detector"] is None:
            state_cache["detector"] = SimulationRunner.fit_nominal_detector(cfg, duration_s=12.0)
        return state_cache["detector"]

    @app.get("/api/health")
    def api_health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "git_commit": _git_short_commit(),
        }

    @app.get("/api/scenarios")
    def api_scenarios() -> dict[str, dict[str, str]]:
        return SCENARIO_CATALOG

    @app.get("/api/runs")
    def api_runs() -> list[dict[str, Any]]:
        registry = ExperimentRegistry(resolved_db)
        return [
            {
                "run_id": r.run_id,
                "name": r.name,
                "created_utc": r.created_utc,
                "seed": r.seed,
                "status": r.status,
                "metrics": json.loads(r.metrics_json) if r.metrics_json else None,
            }
            for r in registry.list_runs(limit=20)
        ]

    @app.get("/api/benchmarks")
    def api_benchmarks() -> JSONResponse:
        if benchmarks_path.exists():
            payload = json.loads(benchmarks_path.read_text(encoding="utf-8"))
            return JSONResponse(payload)
        return JSONResponse({"runs": []})

    @app.post("/api/simulate")
    def api_simulate(req: SimulateRequest) -> dict[str, Any]:
        cfg = _get_config()
        detector = _get_detector(cfg)
        result = SimulationRunner.run_scenario(
            cfg,
            scenario=req.scenario,
            failover_enabled=req.failover_enabled,
            detector=detector,
            start_time_s=req.start_time_s,
            duration_s=req.duration_s,
            seed_override=req.seed,
            record_registry_db=resolved_db,
            replay_stride_hz=10,
        )
        return {
            "run_id": result.run_id,
            "metrics": result.metrics,
            "frames": result.frames,
        }

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        cfg = _get_config()
        detector = _get_detector(cfg)
        detector.reset_runtime()

        def _build_session(failover_enabled: bool = True) -> dict[str, Any]:
            clock = SimClock(cfg.simulation.physics_hz)
            clock.register_rate("imu", cfg.simulation.imu_hz)
            clock.register_rate("baro", cfg.simulation.baro_hz)
            clock.register_rate("gps", cfg.simulation.gps_hz)
            clock.register_rate("telemetry", cfg.simulation.telemetry_hz)

            noise_cfg = SensorNoiseConfig()
            sensors = SensorSuite(noise_cfg, SeedBank(cfg.experiment.seed))
            sim = Quadrotor6DoF(cfg.vehicle, initial_pos_ned=(0.0, 0.0, -5.0))
            mission = WaypointMission()
            controller = CascadedPIDController(cfg.vehicle)
            ekf = DigitalTwinEKF(
                cfg.vehicle,
                initial_pos_ned=(0.0, 0.0, -5.0),
                gps_latency_ticks=noise_cfg.gps_latency_ticks,
            )
            cyber = CyberPerturbationLab(PerturbationConfig(scenario="nominal"))
            safety = SafetyDecisionEngine(failover_enabled=failover_enabled)
            res_state = ResidualState()
            detector.reset_runtime()
            return {
                "clock": clock,
                "sensors": sensors,
                "sim": sim,
                "mission": mission,
                "controller": controller,
                "ekf": ekf,
                "cyber": cyber,
                "safety": safety,
                "res_state": res_state,
                "paused": False,
                "last_gps_obs": None,
                "last_decision": DetectionDecision(
                    anomaly_score=0.0,
                    is_anomalous=False,
                    predicted_channel="none",
                    top_factors=(),
                ),
                "target": np.array([0.0, 0.0, -10.0], dtype=np.float64),
                "attack_active": False,
            }

        session = _build_session(failover_enabled=True)
        # 20 physics ticks at 400 Hz yields a smooth 20 Hz real-time telemetry stream.
        ticks_per_frame = cfg.simulation.physics_hz // 20

        try:
            while True:
                try:
                    msg = await asyncio.wait_for(websocket.receive_json(), timeout=0.02)
                    cmd_name = msg.get("cmd")
                    if cmd_name == "pause":
                        session["paused"] = True
                    elif cmd_name == "start":
                        session["paused"] = False
                        if "failover" in msg:
                            session["safety"].failover_enabled = bool(msg["failover"])
                        if "scenario" in msg and msg["scenario"] in SCENARIO_CATALOG:
                            scen = msg["scenario"]
                            now_t = session["clock"].time_s
                            session["cyber"] = CyberPerturbationLab(
                                PerturbationConfig(
                                    scenario=scen,
                                    start_time_s=now_t,
                                    end_time_s=now_t + 30.0,
                                )
                            )
                    elif cmd_name == "reset":
                        failover = session["safety"].failover_enabled
                        session = _build_session(failover_enabled=failover)
                    elif cmd_name == "inject":
                        scen = msg.get("scenario", "stealth_gps_drift")
                        if scen in SCENARIO_CATALOG:
                            now_t = session["clock"].time_s
                            session["cyber"] = CyberPerturbationLab(
                                PerturbationConfig(
                                    scenario=scen,
                                    start_time_s=now_t,
                                    end_time_s=now_t + 30.0,
                                )
                            )
                            session["paused"] = False
                    elif cmd_name == "clear_attack":
                        session["cyber"] = CyberPerturbationLab(
                            PerturbationConfig(scenario="nominal")
                        )
                        session["safety"].gps_trusted = True
                        session["safety"].imu_trusted = True
                        session["safety"].baro_trusted = True
                        session["safety"].mode = "NOMINAL"
                        session["safety"].failover_triggered = False
                        session["mission"] = WaypointMission()
                        detector.reset_runtime()
                    elif cmd_name == "toggle_failover":
                        session["safety"].failover_enabled = bool(msg.get("enabled", True))
                except TimeoutError:
                    pass

                if session["paused"]:
                    await asyncio.sleep(0.05)
                    continue

                clock: SimClock = session["clock"]
                sim: Quadrotor6DoF = session["sim"]
                ekf: DigitalTwinEKF = session["ekf"]
                controller: CascadedPIDController = session["controller"]
                mission: WaypointMission = session["mission"]
                sensors: SensorSuite = session["sensors"]
                cyber: CyberPerturbationLab = session["cyber"]
                safety: SafetyDecisionEngine = session["safety"]
                res_state: ResidualState = session["res_state"]

                last_rotors = (0.0, 0.0, 0.0, 0.0)
                for _ in range(ticks_per_frame):
                    est_pos, est_vel, est_quat, est_omega = ekf.to_controller_state()
                    target = mission.current_target(est_pos)
                    session["target"] = target
                    cmd = controller.compute(
                        est_pos, est_vel, est_quat, est_omega, target, clock.dt_s
                    )
                    last_rotors = cmd.rotor_speeds_radps
                    eff, motor_attack, _ = cyber.motor_efficiency(clock.time_s)
                    sim.step(cmd.rotor_speeds_radps, clock.dt_s, motor_efficiency=eff)
                    truth = sim.to_rigid_body_state(clock.tick, clock.time_s)
                    raw_obs = sensors.sample(truth, sim.last_specific_force_body, clock)
                    obs, obs_attack, _ = cyber.apply_to_observation(raw_obs)

                    if obs.gps_pos_ned_m is not None:
                        session["last_gps_obs"] = [
                            round(obs.gps_pos_ned_m[0], 3),
                            round(obs.gps_pos_ned_m[1], 3),
                            round(obs.gps_pos_ned_m[2], 3),
                        ]
                    session["attack_active"] = obs_attack or motor_attack

                    ekf.predict(clock.dt_s, cmd, obs, imu_trusted=safety.imu_trusted)
                    ekf.update(
                        obs,
                        gps_trusted=safety.gps_trusted,
                        baro_trusted=safety.baro_trusted,
                    )

                    if clock.is_due("telemetry"):
                        feats = res_state.extract(ekf, obs)
                        session["last_decision"] = detector.evaluate(feats)
                        safety.evaluate(
                            clock.time_s,
                            truth.pos_ned_m,
                            session["last_decision"],
                            mission,
                        )
                    clock.step()

                truth = sim.to_rigid_body_state(clock.tick, clock.time_s)
                last_decision: DetectionDecision = session["last_decision"]
                twin = ekf.estimate(
                    tick=clock.tick,
                    time_s=clock.time_s,
                    anomaly_score=last_decision.anomaly_score,
                    safety_mode=safety.mode,
                    attack_active=session["attack_active"],
                )
                payload = {
                    "t": round(clock.time_s, 3),
                    "scenario": cyber.cfg.scenario,
                    "failover_enabled": safety.failover_enabled,
                    "truth_pos": [round(v, 3) for v in truth.pos_ned_m],
                    "truth_quat": [round(v, 4) for v in truth.quat_wxyz],
                    "twin_pos": [round(v, 3) for v in twin.est_pos_ned_m],
                    "twin_euler": [round(v, 4) for v in twin.est_euler_rad],
                    "pos_std": [round(v, 3) for v in twin.pos_std_ned_m],
                    "target_pos": [round(float(v), 3) for v in session["target"]],
                    "gps_obs": session["last_gps_obs"],
                    "nis_gps": round(twin.nis_gps, 2),
                    "nis_baro": round(twin.nis_baro, 2),
                    "imu_res": round(twin.imu_residual_norm, 3),
                    "gps_res": round(ekf.gps_residual_norm, 3),
                    "anomaly_score": round(last_decision.anomaly_score, 3),
                    "is_anomalous": last_decision.is_anomalous,
                    "attack_active": session["attack_active"],
                    "channel": last_decision.predicted_channel,
                    "factors": list(last_decision.top_factors),
                    "trust": {
                        "gps": round(twin.sensor_trust_gps, 3),
                        "imu": round(twin.sensor_trust_imu, 3),
                        "baro": round(twin.sensor_trust_baro, 3),
                    },
                    "safety_mode": safety.mode,
                    "geofence_breached": safety.geofence_breached,
                    "rotors": [round(v, 1) for v in last_rotors],
                }
                await websocket.send_json(payload)
                await asyncio.sleep(0.03)
        except WebSocketDisconnect:
            return

    if resolved_frontend.exists():

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(resolved_frontend / "index.html")

        app.mount("/", StaticFiles(directory=str(resolved_frontend), html=True), name="frontend")

    return app
