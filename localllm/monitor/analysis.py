"""Analysis layer — incident detectors that run against stored events."""

import json
import logging
from collections import Counter
from datetime import datetime, timedelta

from localllm.monitor.store import Incident, Store

logger = logging.getLogger(__name__)

DETECTOR_INTERVAL = 30  # seconds


def detect_token_explosion(store: Store, window: timedelta = timedelta(hours=1)) -> list[Incident]:
    """Flag prompts with token counts far above the rolling average."""
    now = datetime.now()
    start = (now - window).isoformat()
    end = now.isoformat()

    events = store.query_events(start=start, end=end, limit=5000)
    if len(events) < 10:
        return []

    tokens = [e["input_tokens"] for e in events if e["input_tokens"] > 0]
    if not tokens:
        return []

    avg = sum(tokens) / len(tokens)
    incidents = []

    for event in events:
        t = event["input_tokens"]
        if t <= 0 or avg <= 0:
            continue
        ratio = t / avg
        if ratio >= 5:
            incidents.append(Incident(
                timestamp=event["timestamp"],
                incident_type="token_explosion",
                severity="critical",
                description=f"Prompt used {t} tokens ({ratio:.1f}x the {len(tokens)}-event avg of {avg:.0f})",
                session_id=event["session_id"],
            ))
        elif ratio >= 3:
            incidents.append(Incident(
                timestamp=event["timestamp"],
                incident_type="token_explosion",
                severity="warn",
                description=f"Prompt used {t} tokens ({ratio:.1f}x the {len(tokens)}-event avg of {avg:.0f})",
                session_id=event["session_id"],
            ))

    return incidents


def detect_loop_suspect(store: Store, window: timedelta = timedelta(minutes=2)) -> list[Incident]:
    """Flag sessions with repeated identical tool call sequences."""
    now = datetime.now()
    start = (now - window).isoformat()
    end = now.isoformat()

    events = store.query_events(start=start, end=end, limit=5000)
    if len(events) < 3:
        return []

    # Group by session
    sessions: dict[str, list] = {}
    for e in events:
        sid = e["session_id"]
        if sid:
            sessions.setdefault(sid, []).append(e)

    incidents = []
    for sid, session_events in sessions.items():
        # Extract tool call signatures
        signatures = []
        for e in session_events:
            try:
                tools = json.loads(e["tool_calls"]) if e["tool_calls"] else []
            except (json.JSONDecodeError, TypeError):
                tools = []
            if tools:
                signatures.append(tuple(tools))

        if len(signatures) < 3:
            continue

        counts = Counter(signatures)
        for sig, count in counts.items():
            if count >= 3:
                incidents.append(Incident(
                    timestamp=now.isoformat(),
                    incident_type="loop_suspect",
                    severity="warn",
                    description=f"Tool sequence {list(sig)} repeated {count}x in session {sid[:12]}",
                    session_id=sid,
                ))

    return incidents


def detect_cascade_failure(store: Store, window: timedelta = timedelta(hours=1)) -> list[Incident]:
    """Flag high passthrough rates indicating local model problems."""
    now = datetime.now()
    start = (now - window).isoformat()
    end = now.isoformat()

    events = store.query_events(start=start, end=end, limit=5000)
    compression_events = [e for e in events if e["tier_used"] is not None]
    if len(compression_events) < 4:
        return []

    passthrough = sum(1 for e in compression_events if e["tier_used"] == "passthrough")
    ratio = passthrough / len(compression_events)

    if ratio > 0.5:
        return [Incident(
            timestamp=now.isoformat(),
            incident_type="cascade_failure",
            severity="warn",
            description=f"{passthrough}/{len(compression_events)} compressions fell through to passthrough ({ratio:.0%})",
        )]
    return []


def detect_cost_spike(store: Store, window: timedelta = timedelta(hours=1)) -> list[Incident]:
    """Flag when current hour's cost exceeds 3x the historical average."""
    now = datetime.now()
    current_start = now.replace(minute=0, second=0, microsecond=0).isoformat()
    current_end = now.isoformat()

    # Current hour cost
    current_events = store.query_events(start=current_start, end=current_end, limit=5000)
    current_cost = sum(e["cost_estimate"] for e in current_events)
    if current_cost == 0:
        return []

    # Historical same-hour average (last 7 days)
    historical_costs = []
    for days_back in range(1, 8):
        day = now - timedelta(days=days_back)
        h_start = day.replace(minute=0, second=0, microsecond=0).isoformat()
        h_end = day.replace(minute=59, second=59, microsecond=999999).isoformat()
        events = store.query_events(start=h_start, end=h_end, limit=5000)
        cost = sum(e["cost_estimate"] for e in events)
        if cost > 0:
            historical_costs.append(cost)

    if len(historical_costs) < 3:
        return []  # not enough baseline

    avg = sum(historical_costs) / len(historical_costs)
    if avg > 0 and current_cost / avg >= 3:
        return [Incident(
            timestamp=now.isoformat(),
            incident_type="cost_spike",
            severity="warn",
            description=f"Current hour cost ${current_cost:.2f} is {current_cost/avg:.1f}x the 7-day avg of ${avg:.2f}",
        )]
    return []


# Registry of all detectors
DETECTORS = [
    detect_token_explosion,
    detect_loop_suspect,
    detect_cascade_failure,
    detect_cost_spike,
]


def compute_offloading_stats(store: Store, window: timedelta = timedelta(days=1)) -> dict:
    """Compute usage breakdown by complexity bucket with actual costs."""
    now = datetime.now()
    start = (now - window).isoformat()
    end = now.isoformat()

    events = store.query_events(start=start, end=end, limit=10000)
    if not events:
        return {
            "total_events": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost": 0.0,
            "offloadable_cost": 0.0,
            "breakdown": {},
        }

    total_events = len(events)
    total_input = sum(e.get("actual_input_tokens", 0) or e.get("input_tokens", 0) for e in events)
    total_output = sum(e.get("actual_output_tokens", 0) or e.get("output_tokens", 0) for e in events)
    total_cost = sum(e.get("actual_cost", 0) or e.get("cost_estimate", 0) for e in events)

    # Breakdown by bucket
    breakdown = {}
    for e in events:
        bucket = e.get("bucket", "unknown")
        if bucket not in breakdown:
            breakdown[bucket] = {"count": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
        breakdown[bucket]["count"] += 1
        breakdown[bucket]["input_tokens"] += e.get("actual_input_tokens", 0) or e.get("input_tokens", 0)
        breakdown[bucket]["output_tokens"] += e.get("actual_output_tokens", 0) or e.get("output_tokens", 0)
        breakdown[bucket]["cost"] += e.get("actual_cost", 0) or e.get("cost_estimate", 0)

    # Offloadable = trivial + simple
    offloadable = sum(
        breakdown.get(b, {}).get("cost", 0)
        for b in ("trivial", "simple")
    )

    return {
        "total_events": total_events,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cost": round(total_cost, 2),
        "offloadable_cost": round(offloadable, 2),
        "offloadable_pct": round(offloadable / total_cost * 100, 1) if total_cost > 0 else 0.0,
        "breakdown": breakdown,
    }


def run_detectors(store: Store) -> list[Incident]:
    """Run all registered detectors and persist new incidents."""
    all_incidents = []
    for detector in DETECTORS:
        try:
            incidents = detector(store)
            for incident in incidents:
                incident.id = store.insert_incident(incident)
                all_incidents.append(incident)
        except Exception as e:
            logger.error("Detector %s failed: %s", detector.__name__, e)
    return all_incidents
