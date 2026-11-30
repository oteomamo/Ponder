"""Canonical tables.

These are the column names `generate_scenario` emits and every tool defaults
to. Real data rarely matches: tools find columns through `data.roles()` and
accept `*_field` overrides, so these names are defaults, never requirements.

All times are ISO-8601 UTC. `time` is when the thing happened; `received_time`
(optional) is when the system learned of it, and is what `as_of` replays against.
"""

from __future__ import annotations

ASSETS = {
    "asset_id": "unique node id, e.g. SUB01, FDR01-03, LAT01-03-07, TX01-03-07-02",
    "kind": "substation | feeder | lateral | transformer",
    "parent_id": "upstream asset_id (empty for a substation)",
    "name": "human-readable name",
    "lat": "degrees",
    "lon": "degrees",
    "customers": "premises served directly by this node (transformers only; 0 elsewhere)",
    "feeder_id": "ancestor feeder (denormalised for grouping)",
    "substation_id": "ancestor substation",
}

FACILITIES = {
    "facility_id": "unique id",
    "name": "facility name",
    "kind": "hospital | 911_center | police | fire | water_treatment | nursing_home | school | shelter",
    "asset_id": "transformer that serves it",
    "lat": "degrees",
    "lon": "degrees",
    "priority": "1 (highest) to 3",
}

METERS = {
    "event_id": "unique id",
    "meter_id": "smart meter",
    "asset_id": "transformer the meter hangs off",
    "event_type": "LAST_GASP | POWER_RESTORE | PING_OK | PING_NO_RESPONSE",
    "time": "event time",
    "received_time": "arrival time at the head end (late and out of order in a storm)",
    "voltage_v": "service voltage for PING_OK (120 V nominal)",
    "collector_id": "communications collector the message came through",
}

SCADA = {
    "point_id": "unique measurement point, e.g. FDR01-03.amps",
    "asset_id": "device measured (feeder or substation)",
    "feeder_id": "feeder",
    "rtu_id": "remote terminal unit reporting the point",
    "gateway_id": "communications gateway the RTU sits behind",
    "kind": "amps | kv | mw | status | hz",
    "time": "sample time",
    "value": "reading (status: 1 closed, 0 open)",
    "quality": "ONLINE | COMM_LOST | FORCED | OVER_RANGE",
}

WEATHER = {
    "station_id": "observation point",
    "time": "observation time",
    "lat": "degrees",
    "lon": "degrees",
    "wind_mph": "sustained wind",
    "gust_mph": "gust",
    "rain_in": "rain in the last hour",
}

TRACK = {
    "time": "advisory time",
    "lat": "storm centre",
    "lon": "storm centre",
    "vmax_mph": "maximum sustained wind",
    "rmw_km": "radius of maximum wind",
}

REPORTS = {
    "report_id": "unique id",
    "time": "when it was posted or called in",
    "received_time": "when it reached the utility",
    "source": "account, caller or crew id",
    "source_type": "social | customer_call | 911 | crew | drone | media | official",
    "text": "what was said",
    "lat": "degrees (may be missing)",
    "lon": "degrees (may be missing)",
    "asset_id": "asset named or resolved (may be missing)",
    "repost_of": "report_id this one repeats (may be missing)",
    "media_id": "attached media (may be missing)",
    "lang": "en | es | ht",
}

MEDIA = {
    "media_id": "unique id",
    "sha256": "hash of the file bytes",
    "phash": "64-bit perceptual hash, hex",
    "capture_time": "from metadata (may be missing)",
    "capture_lat": "from metadata (may be missing)",
    "capture_lon": "from metadata (may be missing)",
    "first_seen": "earliest time this image is known to have existed anywhere",
    "credentials": "valid | absent | invalid (content credentials)",
}

OFFICIAL = {
    "statement_id": "unique id",
    "time": "issue time",
    "channel": "web | app | sms | email | social | ivr | press",
    "sender": "official sender id: domain, handle, short code or phone number",
    "text": "the statement",
    "topic": "what it is about, e.g. restoration, safety, billing",
    "area": "area it applies to (may be missing)",
    "supersedes": "statement_id this one replaces (may be missing)",
    "expires_at": "when it stops applying (may be missing)",
    "signature": "base64 Ed25519 signature",
    "key_id": "id of the signing key",
    "verify_code": "short code a customer can text in",
    "kind": "statement level, e.g. ORDER, WARNING, ALL_CLEAR, CLOSED, OPEN (may be missing)",
}

MESSAGES = {
    "message_id": "unique id",
    "time": "when it was seen",
    "channel": "claimed channel",
    "sender": "claimed sender id",
    "text": "content or transcript",
    "signature": "signature carried with it (may be missing)",
    "verify_code": "code carried with it (may be missing)",
    "media_id": "attached media (may be missing)",
}

CLAIMS = {
    "claim_id": "unique id",
    "text": "the claim in one sentence",
    "claim_type": "outage | restored | damage | hazard | etr | price | shutdown | other",
    "asset_id": "asset it concerns (may be missing)",
    "lat": "degrees (may be missing)",
    "lon": "degrees (may be missing)",
    "time": "when the claimed thing happened or was first reported",
    "life_safety": "true if someone could be hurt (any of LIFE_SAFETY_HAZARDS); false only when explicitly safe; empty = unknown, which is protected like true (core/safety.py)",
    "n_reports": "reports making this claim",
    "n_sources": "independent sources making it",
    "known_at": "when the claim was first known (earliest arrival of a member report); as_of replays against it",
    "anchor_id": "report id the claim id is derived from (the incident's earliest-arriving report; core/evidence.stable_claim_id)",
    "public_health": "true if the claim names a hazard to many people's health (contaminated water, sewage): held for review, but may be refuted and rebutted",
    "negated": "true if the claim denies something ('power is NOT out', 'the video is fake')",
    "n_denying": "independent sources denying it (not counted in n_sources)",
    "n_reports_denying": "reports denying it (not counted in n_reports)",
    "n_life_safety_reports": "member reports flagged life-safety",
}

EVIDENCE = {
    "claim_id": "claim the evidence bears on",
    "source": "who or what produced it (a layer name such as meters, or a source id)",
    "source_type": "meters | scada | crew | drone | weather | official | 911 | customer_call | social | media",
    "stance": "supports | refutes | neutral",
    "lr": "likelihood ratio for 'claim is true': >1 supports, <1 refutes, 1 says nothing. Set by tools that compare against physical reference data; leave empty for text evidence, whose weight comes from the source's reliability",
    "confidence": "0-1: how clearly the item takes that stance (text evidence); scales its weight",
    "time": "when the evidence was observed",
    "origin": "dependence group: items sharing an origin count once (a repost chain, one sensor path)",
    "note": "one line a person can read",
    "claim_fp": "fingerprint of the claim's type and text when the row was written (core/evidence.claim_fingerprint); a row whose claim has changed since is stale",
    "known_at": "when the evidence became available (arrival time); as_of replays against it",
    "valid_from": "when the official statement behind the row came into force (may be missing)",
    "valid_until": "when it stopped applying: superseded or expired (may be missing)",
    "gate": "why a row was held or set aside, e.g. held_life_safety, other_place (may be missing)",
    "model_stance": "the stance the model or reference data gave before any gate applied (may be missing)",
    "span": "the passage of the source text the stance was read from (may be missing)",
}

RELIABILITY = {
    "source": "source id, or a source_type when keyed by type",
    "source_type": "type",
    "reliability": "posterior probability the source is right",
    "lo": "5th percentile",
    "hi": "95th percentile",
    "n": "scored claims",
}

HISTORY = {
    "source": "source id",
    "source_type": "type",
    "correct": "true if the source's past claim proved right",
    "time": "when it was scored",
}

VERIFIED = {
    "claim_id": "the claim",
    "p": "evidence score 0-1 that the claim is true (fused log-odds; calibrate with evaluate_predictions before calling it a probability)",
    "verdict": "confirmed | probable | unverified | unlikely | refuted",
    "action": "auto_confirm | human_review | auto_dismiss (life-safety claims are never auto_dismiss)",
    "n_evidence": "evidence items used",
    "n_independent": "independent origins among them",
    "drivers": "up to 3 strings naming what moved the score most",
    "next_check": "the cheapest check that would most change the answer",
    "...": "plus the claim's own columns (text, claim_type, asset_id, lat, lon, time, life_safety, n_reports, n_sources)",
}

VERDICTS = ("confirmed", "probable", "unverified", "unlikely", "refuted")
ACTIONS = ("auto_confirm", "human_review", "auto_dismiss")

TASKS = {
    "task_id": "unique id",
    "lat": "degrees",
    "lon": "degrees",
    "tier": "0 life safety, 1 public-safety hazard, 2 critical facility, 3 customers",
    "score": "priority within tier, 0-1",
    "hazard": "what is wrong",
    "asset_id": "asset to work on",
    "customers": "customers restored by doing it",
    "skill": "line | tree | assessor | wire_guard",
    "work_min": "expected minutes on site",
}

CREWS = {
    "crew_id": "unique id",
    "skill": "line | tree | assessor | wire_guard",
    "lat": "degrees",
    "lon": "degrees",
    "available_at": "when the crew is free",
}

INCIDENTS = {
    "incident_id": "unique id",
    "time": "when it happened",
    "asset_id": "failed or affected asset",
    "lat": "degrees",
    "lon": "degrees",
    "hazard": "wire_down | pole_broken | transformer_failure | tree_on_line | flooding | fire | outage",
    "life_safety": "true if dangerous to people",
    "customers": "customers affected",
    "cleared_time": "when it was fixed (may be missing)",
}

TRUTH = {
    "id": "id of the labelled record (report_id, point_id, message_id, claim_id)",
    "table": "which table the id belongs to",
    "label": "true | false for reports and claims; spoofed | real for telemetry; authentic | altered | fabricated for messages",
    "is_true": "boolean form of label (true = real, authentic, correct)",
    "incident_id": "incident it refers to (may be missing)",
    "falsehood": "fabricated | stale | misattributed | exaggerated | coordinated | spoofed | replayed (may be missing)",
    "life_safety": "true if it concerns a danger to people",
}

TABLES = {
    "assets": ASSETS, "facilities": FACILITIES, "meters": METERS, "scada": SCADA, "weather": WEATHER,
    "track": TRACK, "reports": REPORTS, "media": MEDIA, "official": OFFICIAL, "messages": MESSAGES,
    "claims": CLAIMS, "evidence": EVIDENCE, "verified": VERIFIED, "reliability": RELIABILITY, "history": HISTORY,
    "tasks": TASKS, "crews": CREWS, "incidents": INCIDENTS, "truth": TRUTH,
}

STANCES = ("supports", "refutes", "neutral")
LIFE_SAFETY_HAZARDS = (
    "wire_down", "fire", "entrapment", "medical_device", "gas_leak", "flooding_energized",
    "explosion", "carbon_monoxide", "injury", "electrocution",
)

HAZARD_FAMILIES = {
    "wire_down": "line_down", "pole_broken": "line_down", "tree_on_line": "line_down",
    "transformer_failure": "equipment", "explosion": "equipment",
    "fire": "fire",
    "flooding": "flood", "flooding_energized": "flood",
}
