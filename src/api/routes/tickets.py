"""
POST /tickets/process  — Full pipeline: classify + retrieve + generate + detect anomalies
POST /tickets/feedback — Capture agent/customer feedback
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.schemas import (
    AnomalyEventOut,
    ClassificationResult,
    FeedbackRequest,
    ResolutionSuggestion,
    RetrievedTicket,
    TicketProcessingResponse,
    TicketRequest,
)
from src.api.state import app_state

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.post("/process", response_model=TicketProcessingResponse)
async def process_ticket(req: TicketRequest) -> TicketProcessingResponse:
    """
    Full pipeline:
    1. Classify ticket (category + subcategory)
    2. Retrieve similar resolved tickets
    3. Generate resolution suggestion via LLM
    4. Run anomaly detection
    """
    state = app_state()

    ticket_id = req.ticket_id or f"TK-{uuid.uuid4().hex[:8].upper()}"
    ticket_dict = req.model_dump()
    ticket_dict["ticket_id"] = ticket_id

    # 1. Classify
    try:
        fs = state.feature_store
        combined_text = f"{req.subject} {req.description} {req.error_logs}".strip()
        ticket_dict["combined_text"] = combined_text
        features = fs.transform_single(ticket_dict)

        cat_proba = state.best_classifier.predict_proba(features["X"])[0]
        cat_idx = int(cat_proba.argmax())
        predicted_category = fs.label_enc_cat.inverse_transform([cat_idx])[0]
        cat_confidence = float(cat_proba[cat_idx])

        sub_proba = state.sub_classifier.predict_proba(features["X"])[0]
        sub_idx = int(sub_proba.argmax())
        predicted_subcategory = fs.label_enc_sub.inverse_transform([sub_idx])[0]
        sub_confidence = float(sub_proba[sub_idx])

    except Exception as e:
        logger.error(f"Classification failed: {e}")
        raise HTTPException(status_code=500, detail=f"Classification error: {e}")

    classification = ClassificationResult(
        category=predicted_category,
        subcategory=predicted_subcategory,
        category_confidence=round(cat_confidence, 4),
        subcategory_confidence=round(sub_confidence, 4),
        model_used=state.best_classifier.name,
    )

    # 2. Retrieve
    try:
        docs = state.retriever.retrieve(
            query=f"{req.subject} {req.description}",
            predicted_category=predicted_category,
            product=req.product,
            n_results=5,
        )
        retrieved = [
            RetrievedTicket(
                ticket_id=d.ticket_id,
                document=d.document[:300],
                category=d.metadata.get("category", ""),
                resolution_code=d.metadata.get("resolution_code", ""),
                satisfaction_score=float(d.metadata.get("satisfaction_score", 0)),
                final_score=round(d.final_score, 4),
            )
            for d in docs
        ]
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        docs, retrieved = [], []

    # 3. Graph context
    graph_codes, graph_kb = [], []
    try:
        graph_codes = state.graph.get_related_resolutions(predicted_category, req.product)
        graph_kb = state.graph.get_related_kb(predicted_category)
    except Exception:
        pass

    # 4. Generate resolution
    try:
        from src.rag.generator import generate_resolution
        suggestion_text = generate_resolution(ticket_dict, docs, predicted_category)
    except Exception as e:
        logger.warning(f"Generation failed: {e}")
        suggestion_text = "Resolution generation unavailable. Please review similar tickets above."

    resolution = ResolutionSuggestion(
        suggested_resolution=suggestion_text,
        retrieved_tickets=retrieved,
        graph_resolution_codes=graph_codes,
        graph_kb_articles=graph_kb,
    )

    # 5. Anomaly detection
    top_score = docs[0].final_score if docs else 0.0
    anomaly_events = state.anomaly_detector.observe_ticket(
        ticket=ticket_dict,
        predicted_category=predicted_category,
        classifier_confidence=cat_confidence,
        retrieval_top_score=top_score,
    )
    anomalies = [
        AnomalyEventOut(
            type=e.type,
            severity=e.severity,
            message=e.message,
            details=e.details,
            detected_at=e.detected_at,
        )
        for e in anomaly_events
    ]

    logger.info(
        f"Processed ticket {ticket_id}: "
        f"category={predicted_category} ({cat_confidence:.2f}), "
        f"anomalies={len(anomalies)}"
    )

    return TicketProcessingResponse(
        ticket_id=ticket_id,
        classification=classification,
        resolution=resolution,
        anomalies=anomalies,
    )


@router.post("/feedback")
async def submit_feedback(req: FeedbackRequest) -> dict:
    """Capture agent corrections and customer feedback for future retraining."""
    state = app_state()
    state.feedback_log.append(req.model_dump())
    logger.info(f"Feedback received for ticket {req.ticket_id}: helpful={req.resolution_helpful}")
    return {"status": "ok", "ticket_id": req.ticket_id}
