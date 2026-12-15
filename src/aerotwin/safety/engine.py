"""Safety decision engine managing sensor trust, quarantine, and RTH failover."""

from __future__ import annotations

import math
from dataclasses import dataclass

from aerotwin.intelligence.detector import DetectionDecision
from aerotwin.physics.controller import WaypointMission


@dataclass(frozen=True, slots=True)
class SafetyStatus:
    """Current operational safety posture and trusted sensor masks."""

    mode: str
    gps_trusted: bool
    imu_trusted: bool
    baro_trusted: bool
    geofence_breached: bool
    failover_triggered: bool
    failover_time_s: float | None


class SafetyDecisionEngine:
    """Enforces geofence limits and executes sensor-quarantine RTH on verified anomalies."""

    def __init__(
        self,
        failover_enabled: bool = True,
        max_horizontal_m: float = 30.0,
        max_altitude_m: float = 35.0,
    ) -> None:
        self.failover_enabled = failover_enabled
        self.max_horizontal_m = max_horizontal_m
        self.max_altitude_m = max_altitude_m

        self.mode: str = "NOMINAL"
        self.gps_trusted: bool = True
        self.imu_trusted: bool = True
        self.baro_trusted: bool = True
        self.geofence_breached: bool = False
        self.failover_triggered: bool = False
        self.failover_time_s: float | None = None

    def evaluate(
        self,
        time_s: float,
        true_pos_ned: tuple[float, float, float],
        decision: DetectionDecision,
        mission: WaypointMission,
    ) -> SafetyStatus:
        """Update geofence status and apply quarantine + RTH if failover is enabled."""
        horiz_dist = math.hypot(true_pos_ned[0], true_pos_ned[1])
        altitude = -true_pos_ned[2]
        if horiz_dist > self.max_horizontal_m or altitude > self.max_altitude_m:
            self.geofence_breached = True

        if decision.is_anomalous:
            if self.failover_enabled:
                if not self.failover_triggered:
                    self.failover_triggered = True
                    self.failover_time_s = time_s
                self.mode = "ISOLATED_RTH"
                mission.trigger_rth(home_ned=(0.0, 0.0, -8.0))

                if decision.predicted_channel == "gps":
                    self.gps_trusted = False
                elif decision.predicted_channel == "imu":
                    self.imu_trusted = False
                elif decision.predicted_channel == "baro":
                    self.baro_trusted = False
            else:
                self.mode = "DEGRADED_MONITOR"

        return SafetyStatus(
            mode=self.mode,
            gps_trusted=self.gps_trusted,
            imu_trusted=self.imu_trusted,
            baro_trusted=self.baro_trusted,
            geofence_breached=self.geofence_breached,
            failover_triggered=self.failover_triggered,
            failover_time_s=self.failover_time_s,
        )
