"""Every tunable number in one place.

Scoring constants live here. A few run-time settings
can be overridden with environment variables; they are read once at import.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"
SCENARIO_DIR = FIXTURES / "scenarios"
STATIC_DIR = FIXTURES / "static"
STATIC_WEB = ROOT / "static"
DATA_DIR = Path(os.environ.get("DANGER_MAP_DATA", ROOT / "data"))

CENTER = (30.4400, -84.2918)
HALF_SIDE_M = 1500.0
H3_RES = 9
SAMPLE_GRID = 3

LEON_SAME = {"012073"}
LEON_UGC = {"FLC073", "FLZ017"}

MODE_ENV = os.environ.get("SCENARIO", "").strip().lower()
RECOMPUTE_SECONDS = int(os.environ.get("RECOMPUTE_SECONDS", "300"))
DEMO_STEP_SECONDS = int(os.environ.get("DEMO_STEP_SECONDS", "45"))
LIVE_REFRESH_MIN_SECONDS = int(os.environ.get("LIVE_REFRESH_MIN_SECONDS", "60"))
HTTP_TIMEOUT_S = float(os.environ.get("HTTP_TIMEOUT_S", "20"))
USER_AGENT = os.environ.get("USER_AGENT", "ponder-danger-map/0.1")
SIMULATE_METERS_LIVE = os.environ.get("SIMULATE_METERS", "0") == "1"
ALLOW_SOURCE_KILL = os.environ.get("ALLOW_SOURCE_KILL", "0") == "1"

SCENARIOS = ["calm", "approach", "landfall", "aftermath"]

STALE_FACTOR = 3

WEIGHTS = {"alerts": 0.30, "wind": 0.25, "flood": 0.25, "outage": 0.10, "roads": 0.10}
SUBSCORE_ORDER = ["alerts", "wind", "flood", "outage", "roads"]
SUBSCORE_LABELS = {
    "alerts": "Weather alerts",
    "wind": "Wind",
    "flood": "Flooding",
    "outage": "Power outage",
    "roads": "Roads",
}

SEVERITY_POINTS = {"Extreme": 10.0, "Severe": 8.0, "Moderate": 5.0, "Minor": 2.0}
FUTURE_PENALTY = 2.0

WIND_BREAKS = [(20.0, 0.0), (39.0, 4.0), (58.0, 6.0), (74.0, 8.0), (110.0, 10.0)]
FORECAST_HOURS = 6

RAIN_BREAKS = [(0.0, 0.0), (0.25, 2.0), (1.0, 6.0), (2.0, 8.0), (3.0, 10.0)]
SFHA_BONUS = 2.0
SFHA_MIN_RAIN_SCORE = 3.0
SFHA_MIN_FRACTION = 0.30
GAUGE_FLOORS = {"minor": 6.0, "moderate": 8.0, "major": 10.0}
GAUGE_NEAR_M = 500.0
GAUGE_SFHA_RADIUS_M = 1500.0
GAUGE_MAX_OBS_AGE_S = 3 * 3600

OUTAGE_AGE_POINTS = [(4 * 3600, 4.0), (24 * 3600, 6.0)]
OUTAGE_OLD_POINTS = 8.0
OUTAGE_UNKNOWN_START_POINTS = 4.0
METER_FLOOR = 6.0
METER_MIN_RESPONDING = 0.50

ROAD_RADIUS_M = 500.0
ROAD_POINTS = 6.0
ROAD_FLOOD_POINTS = 8.0

MAX_SHARE = 0.6
MEAN_SHARE = 0.4
VULN_EXTRA = 0.2
FLOOR_SCORE = 9
FLOOR_EVENTS = {
    "Tornado Warning",
    "Hurricane Warning",
    "Storm Surge Warning",
    "Extreme Wind Warning",
}

CONF_HIGH = 0.8
CONF_MEDIUM = 0.5

REPORT_TTL_SECONDS = int(os.environ.get("REPORT_TTL_SECONDS", "1800"))
REPORT_MAX = 8
REPORT_POINTS = {"outage": 6, "downed_line": 7, "flood": 7, "road_closure": 6, "wind": 6, "fire": 7,
                 "evacuation": 5, "medical": 7, "trapped": 7, "help": 7}
REPORT_TRUST = {"DANGER": 1.0, "VERIFIED": 1.0, "LIKELY": 0.7, "UNVERIFIED": 0.3}
REPORT_ZONE_TRUST_CAP = 0.7
REPORT_EXTRA_MAX = 2
REPORTS_KEY = "reports"
REPORTS_LABEL = "Resident reports"
REPORT_EXPIRY_CHECK_SECONDS = 30
POSTS_KEEP_SECONDS = 24 * 3600
POSTS_KEEP_MAX = 2000
