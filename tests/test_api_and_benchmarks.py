"""API REST and WebSocket integration tests using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aerotwin.api.server import create_app


def test_api_health_scenarios_and_simulate(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_test.db")
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    scenarios = client.get("/api/scenarios")
    assert scenarios.status_code == 200
    assert "stealth_gps_drift" in scenarios.json()

    sim_resp = client.post(
        "/api/simulate",
        json={
            "scenario": "stealth_gps_drift",
            "seed": 42,
            "duration_s": 10.0,
            "failover_enabled": True,
            "start_time_s": 4.0,
        },
    )
    assert sim_resp.status_code == 200
    data = sim_resp.json()
    assert data["run_id"] is not None
    assert data["metrics"]["scenario"] == "stealth_gps_drift"
    assert len(data["frames"]) > 50

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    assert len(runs.json()) == 1

    benchmarks = client.get("/api/benchmarks")
    assert benchmarks.status_code == 200
    assert len(benchmarks.json().get("runs", [])) == 10


def test_websocket_live_stream_and_attack_injection(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "ws_test.db")
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        frame1 = ws.receive_json()
        assert "truth_pos" in frame1
        assert "twin_pos" in frame1
        assert frame1["attack_active"] is False

        ws.send_json({"cmd": "inject", "scenario": "imu_bias_injection"})
        saw_attack = False
        for _ in range(10):
            frame = ws.receive_json()
            if frame["attack_active"]:
                saw_attack = True
                break
        assert saw_attack is True
