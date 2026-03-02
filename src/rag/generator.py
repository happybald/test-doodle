"""
Response generator using Ollama (local LLM).

Takes a ticket + retrieved context and generates a suggested resolution.
"""
from __future__ import annotations

from loguru import logger
import ollama

from src.config import settings
from src.rag.retriever import RetrievedDoc

SYSTEM_PROMPT = """You are an expert technical support agent.
Given a support ticket and relevant historical resolutions, suggest a clear, actionable resolution.
Be concise. Focus on concrete steps. Do not hallucinate product names or commands not mentioned in context."""

RESOLUTION_TEMPLATE = """## Support Ticket
**Subject:** {subject}
**Product:** {product}
**Category:** {category}
**Priority:** {priority}
**Description:**
{description}

{error_section}

## Similar Resolved Tickets (for context)
{context}

## Task
Based on the ticket and similar resolutions above, provide:
1. **Root Cause** (1-2 sentences)
2. **Recommended Steps** (numbered list)
3. **Confidence** (High/Medium/Low) and why

Keep your response under 300 words."""


def build_context(docs: list[RetrievedDoc], max_docs: int = 3) -> str:
    if not docs:
        return "No similar tickets found."
    lines = []
    for i, doc in enumerate(docs[:max_docs], 1):
        meta = doc.metadata
        lines.append(
            f"[{i}] Category: {meta.get('category')} | "
            f"Resolution Code: {meta.get('resolution_code')} | "
            f"Score: {meta.get('satisfaction_score', 'N/A')}/5\n"
            f"    {doc.document[:400]}"
        )
    return "\n\n".join(lines)


def generate_resolution(
    ticket: dict,
    retrieved_docs: list[RetrievedDoc],
    predicted_category: str,
    stream: bool = False,
) -> str:
    """Call Ollama and return the generated resolution text."""
    error_section = ""
    if ticket.get("error_logs"):
        error_section = f"**Error Logs:**\n```\n{ticket['error_logs'][:500]}\n```"

    prompt = RESOLUTION_TEMPLATE.format(
        subject=ticket.get("subject", ""),
        product=ticket.get("product", ""),
        category=predicted_category,
        priority=ticket.get("priority", ""),
        description=ticket.get("description", "")[:800],
        error_section=error_section,
        context=build_context(retrieved_docs),
    )

    try:
        response = ollama.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.3, "num_predict": 512},
        )
        return response["message"]["content"]
    except Exception as e:
        logger.warning(f"Ollama generation failed: {e}")
        return _fallback_resolution(ticket, retrieved_docs, predicted_category)


def _fallback_resolution(
    ticket: dict,
    docs: list[RetrievedDoc],
    category: str,
) -> str:
    """Template-based fallback if Ollama is unavailable."""
    best = docs[0] if docs else None
    steps = best.document[:300] if best else "No similar resolution found."
    return (
        f"**Automated Suggestion (Ollama unavailable)**\n\n"
        f"Category: {category}\n\n"
        f"Best matching resolution:\n{steps}\n\n"
        f"Please review manually."
    )


def check_ollama_available() -> bool:
    try:
        ollama.list()
        return True
    except Exception:
        return False
