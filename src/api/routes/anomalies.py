"""
GET /anomalies/summary   — Aggregated anomaly stats
GET /anomalies/events    — Recent anomaly events
"""
from __future__ import annotations

from fastapi import APIRouter, Query

from src.api.schemas import AnomalyEventOut, AnomalySummaryResponse
from src.api.state import app_state

router = APIRouter(prefix="/anomalies", tags=["anomalies"])


@router.get("/summary", response_model=AnomalySummaryResponse)
async def get_summary() -> AnomalySummaryResponse:
    state = app_state()
    summary = state.anomaly_detector.get_summary()
    return AnomalySummaryResponse(**summary)


@router.get("/events", response_model=list[AnomalyEventOut])
async def get_events(
    limit: int = Query(default=20, ge=1, le=100),
    severity: str = Query(default="", description="Filter by severity: low|medium|high"),
    type: str = Query(default="", description="Filter by type"),
) -> list[AnomalyEventOut]:
    state = app_state()
    events = list(reversed(state.anomaly_detector.events))

    if severity:
        events = [e for e in events if e.severity == severity]
    if type:
        events = [e for e in events if e.type == type]

    return [
        AnomalyEventOut(
            type=e.type,
            severity=e.severity,
            message=e.message,
            details=e.details,
            detected_at=e.detected_at,
        )
        for e in events[:limit]
    ]
