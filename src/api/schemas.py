from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class TicketRequest(BaseModel):
    ticket_id: str = Field(default="", description="Optional — generated if empty")
    subject: str
    description: str
    product: str = ""
    product_module: str = ""
    priority: str = "medium"
    severity: str = "P3"
    channel: str = "portal"
    customer_tier: str = "standard"
    error_logs: str = ""
    stack_trace: str = ""
    customer_sentiment: str = "neutral"
    environment: str = "production"
    region: str = "NA"
    language: str = "en"
    contains_error_code: bool = False
    contains_stack_trace: bool = False


class FeedbackRequest(BaseModel):
    ticket_id: str
    resolution_helpful: bool
    satisfaction_score: int = Field(ge=1, le=5)
    feedback_text: str = ""
    agent_correction: str | None = None  # Agent's corrected category if model was wrong


class ClassificationResult(BaseModel):
    category: str
    subcategory: str
    category_confidence: float
    subcategory_confidence: float
    model_used: str


class RetrievedTicket(BaseModel):
    ticket_id: str
    document: str
    category: str
    resolution_code: str
    satisfaction_score: float
    final_score: float


class ResolutionSuggestion(BaseModel):
    suggested_resolution: str
    retrieved_tickets: list[RetrievedTicket]
    graph_resolution_codes: list[str]
    graph_kb_articles: list[str]


class AnomalyEventOut(BaseModel):
    type: str
    severity: str
    message: str
    details: dict[str, Any]
    detected_at: str


class TicketProcessingResponse(BaseModel):
    ticket_id: str
    classification: ClassificationResult
    resolution: ResolutionSuggestion
    anomalies: list[AnomalyEventOut]


class AnomalySummaryResponse(BaseModel):
    total_events: int
    by_type: dict[str, int]
    by_severity: dict[str, int]
    latest_events: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    vector_store_docs: int
    graph_nodes: int
    ollama_available: bool
