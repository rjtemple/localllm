"""API layer — FastAPI endpoints for the monitor dashboard."""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from localllm.monitor.store import MonitorEvent, Store
from localllm.monitor.analysis import run_detectors, compute_offloading_stats, DETECTOR_INTERVAL

logger = logging.getLogger(__name__)

DASHBOARD_PATH = Path(__file__).parent / "dashboard.html"


def create_app(store: Store) -> FastAPI:
    app = FastAPI(title="LocalLLM Monitor", version="0.1.0")

    # ── Dashboard ───────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    async def dashboard():
        return DASHBOARD_PATH.read_text()

    # ── Metrics ─────────────────────────────────────────────────

    @app.get("/api/v1/metrics/realtime")
    async def metrics_realtime(window: str = "1h"):
        hours = 1
        if window.endswith("h"):
            hours = int(window[:-1])
        elif window.endswith("d"):
            hours = int(window[:-1]) * 24
        now = datetime.now()
        start = (now - timedelta(hours=hours)).isoformat()
        return store.get_summary(start, now.isoformat())

    @app.get("/api/v1/metrics/buckets")
    async def metrics_buckets(
        start: str = Query(default=None),
        end: str = Query(default=None),
    ):
        now = datetime.now()
        if not start:
            start = now.replace(hour=0, minute=0, second=0).isoformat()
        if not end:
            end = now.isoformat()
        summary = store.get_summary(start, end)
        return summary.get("buckets", {})

    @app.get("/api/v1/metrics/timeseries")
    async def metrics_timeseries(
        start: str = Query(default=None),
        end: str = Query(default=None),
        interval: str = "hour",
    ):
        now = datetime.now()
        if not start:
            start = (now - timedelta(days=1)).isoformat()
        if not end:
            end = now.isoformat()
        return store.get_timeseries(start, end, interval)

    @app.get("/api/v1/metrics/offloading")
    async def metrics_offloading(window: str = "1d"):
        """Track what % of work was offloaded to local models vs Claude API."""
        hours = 24
        if window.endswith("h"):
            hours = int(window[:-1])
        elif window.endswith("d"):
            hours = int(window[:-1]) * 24
        elif window.endswith("w"):
            hours = int(window[:-1]) * 24 * 7
        return compute_offloading_stats(store, timedelta(hours=hours))

    # ── Cascade Health ──────────────────────────────────────────

    @app.get("/api/v1/cascade/health")
    async def cascade_health():
        from localllm.config import load_config
        from localllm.cascade import Cascade
        config = load_config()
        cascade = Cascade(config)
        result = {}
        for tier_name in config.cascade_order:
            tier = config.tiers.get(tier_name)
            if not tier:
                continue
            available = cascade._is_tier_available(tier_name)
            # Get last latency from recent events
            events = store.query_events(limit=10)
            last_latency = None
            for e in events:
                if e.get("tier_used") == tier_name and e.get("cascade_latency_ms"):
                    last_latency = e["cascade_latency_ms"]
                    break
            result[tier_name] = {
                "healthy": available,
                "model": tier.model,
                "endpoint": tier.endpoint,
                "last_latency_ms": last_latency,
            }
        return result

    # ── Incidents ───────────────────────────────────────────────

    @app.get("/api/v1/incidents")
    async def incidents_list(status: str = "open", limit: int = 50):
        return store.query_incidents(status=status, limit=limit)

    @app.post("/api/v1/incidents/{incident_id}/resolve")
    async def incidents_resolve(incident_id: int):
        ok = store.resolve_incident(incident_id)
        return {"resolved": ok}

    # ── Sessions ────────────────────────────────────────────────

    @app.get("/api/v1/sessions")
    async def sessions_list(
        start: str = Query(default=None),
        end: str = Query(default=None),
    ):
        now = datetime.now()
        if not start:
            start = (now - timedelta(days=7)).isoformat()
        if not end:
            end = now.isoformat()
        return store.get_sessions(start, end)

    @app.get("/api/v1/sessions/{session_id}")
    async def session_detail(session_id: str):
        events = store.query_events(session_id=session_id, limit=5000)
        buckets = {}
        total_cost = 0.0
        for e in events:
            b = e["bucket"]
            buckets.setdefault(b, {"count": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0})
            buckets[b]["count"] += 1
            buckets[b]["input_tokens"] += e.get("actual_input_tokens", 0) or e.get("input_tokens", 0)
            buckets[b]["output_tokens"] += e.get("actual_output_tokens", 0) or e.get("output_tokens", 0)
            cost = e.get("actual_cost", 0) or e.get("cost_estimate", 0)
            buckets[b]["cost"] += cost
            total_cost += cost
        offloadable = sum(
            buckets.get(b, {}).get("cost", 0)
            for b in ("trivial", "simple")
        )
        return {
            "events": events,
            "summary": {
                "buckets": buckets,
                "cost": round(total_cost, 2),
                "offloadable": round(offloadable, 2),
            },
        }

    # ── Top Expensive ──────────────────────────────────────────

    @app.get("/api/v1/metrics/top-expensive")
    async def top_expensive(
        start: str = Query(default=None),
        end: str = Query(default=None),
        limit: int = 10,
    ):
        now = datetime.now()
        if not start:
            start = now.replace(hour=0, minute=0, second=0).isoformat()
        if not end:
            end = now.isoformat()
        rows = store._conn.execute(
            """SELECT timestamp, session_id, bucket, user_text,
                      actual_input_tokens, actual_output_tokens,
                      cache_read_tokens, actual_cost
               FROM events
               WHERE timestamp >= ? AND timestamp <= ?
                 AND bucket != 'noise'
               ORDER BY actual_cost DESC
               LIMIT ?""",
            (start, end, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Ingest (hook sidecar) ───────────────────────────────────

    @app.post("/api/v1/ingest")
    async def ingest(request: Request):
        data = await request.json()
        bucket = data.get("bucket", "claude")
        # Auto-mark as offloaded if bucket is deterministic or local_llm
        offloaded = bucket in ("deterministic", "local_llm")
        event = MonitorEvent(
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            session_id=data.get("session_id", ""),
            event_type=data.get("event_type", "compression"),
            source="hook",
            bucket=bucket,
            tier_used=data.get("tier_used"),
            compression_ratio=data.get("compression_ratio"),
            cascade_latency_ms=data.get("cascade_latency_ms"),
            safety_bypassed=data.get("safety_bypassed", False),
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            cost_estimate=data.get("cost_estimate", 0.0),
            offloaded=offloaded,
            offload_reason=bucket if offloaded else "",
        )
        event_id = store.insert_event(event)
        return {"id": event_id}

    # ── Retrospective (JSON version) ──────────────────��─────────

    @app.get("/api/v1/retrospective")
    async def retrospective(days: int = 30):
        from localllm.retrospective import analyze, _estimate_cost
        report = analyze(days=days)
        return {
            "days_analyzed": report.days_analyzed,
            "sessions_analyzed": report.sessions_analyzed,
            "total_interactions": report.total_interactions,
            "trivial": len(report.trivial),
            "simple": len(report.simple),
            "moderate": len(report.moderate),
            "complex": len(report.complex),
            "cost_trivial": round(_estimate_cost(report.trivial), 2),
            "cost_simple": round(_estimate_cost(report.simple), 2),
            "cost_moderate": round(_estimate_cost(report.moderate), 2),
            "cost_complex": round(_estimate_cost(report.complex), 2),
        }

    # ── SSE Stream ──────────────────────────────────────────────

    @app.get("/api/v1/stream")
    async def stream():
        async def event_generator():
            last_event_id = 0
            while True:
                await asyncio.sleep(5)
                # Get new events since last check
                events = store.query_events(limit=20)
                new_events = [e for e in events if e["id"] > last_event_id]
                if new_events:
                    last_event_id = max(e["id"] for e in new_events)
                    yield f"event: events\ndata: {json.dumps(new_events)}\n\n"

                # Send a metrics snapshot
                now = datetime.now()
                start = (now - timedelta(hours=1)).isoformat()
                summary = store.get_summary(start, now.isoformat())
                yield f"event: metrics\ndata: {json.dumps(summary)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    # ── Background tasks ────────────────────────────────────────

    @app.on_event("startup")
    async def start_detectors():
        async def detector_loop():
            while True:
                await asyncio.sleep(DETECTOR_INTERVAL)
                try:
                    incidents = run_detectors(store)
                    if incidents:
                        logger.info("Detectors found %d new incidents", len(incidents))
                except Exception as e:
                    logger.error("Detector loop error: %s", e)

        asyncio.create_task(detector_loop())

    return app
