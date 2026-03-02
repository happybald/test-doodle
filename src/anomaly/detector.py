"""
Anomaly detection across 4 dimensions:
  1. Ticket volume spikes per category (Z-score on rolling window)
  2. Novel issue types (low classifier confidence)
  3. Sentiment shifts per product
  4. Retrieval failures (low similarity scores)
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial

import numpy as np
from loguru import logger

from src.config import settings


@dataclass
class AnomalyEvent:
    type: str       # volume_spike | novel_issue | sentiment_shift | retrieval_failure
    severity: str   # low | medium | high
    message: str
    details: dict = field(default_factory=dict)
    detected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AnomalyDetector:
    """Stateful detector — accumulates observations per request, emits anomaly events."""

    def __init__(
        self,
        window_hours: int = settings.anomaly_window_hours,
        z_threshold: float = settings.anomaly_z_score_threshold,
        sentiment_window: int = 100,
        novelty_confidence_threshold: float = 0.4,
        retrieval_score_threshold: float = 0.3,
    ):
        self.window_hours = window_hours
        self.z_threshold = z_threshold
        self.novelty_confidence_threshold = novelty_confidence_threshold
        self.retrieval_score_threshold = retrieval_score_threshold

        # partial instead of lambda — lambdas can't be pickled
        self._volume: dict[str, deque[datetime]] = defaultdict(partial(deque, maxlen=10_000))
        self._baseline_rate: dict[str, float] = {}
        self._baseline_std: dict[str, float] = {}

        self._sentiment_scores: dict[str, deque[float]] = defaultdict(
            partial(deque, maxlen=sentiment_window)
        )
        self._sentiment_map = {"positive": 1.0, "neutral": 0.0, "frustrated": -0.5, "angry": -1.0}

        self._retrieval_failures: deque[float] = deque(maxlen=1000)
        self.events: list[AnomalyEvent] = []

    def fit_baseline(self, tickets: list[dict]) -> None:
        """Compute expected volume rate per category from historical data."""
        logger.info("Fitting anomaly detector baseline …")
        category_times: dict[str, list[datetime]] = defaultdict(list)

        for t in tickets:
            cat = t.get("category", "unknown")
            ts_raw = t.get("created_at")
            if not ts_raw:
                continue
            try:
                # Polars to_dicts() returns datetime objects; JSON gives strings
                ts = ts_raw if isinstance(ts_raw, datetime) else datetime.fromisoformat(
                    str(ts_raw).replace("Z", "+00:00")
                )
                category_times[cat].append(ts)
            except Exception:
                pass

        for cat, times in category_times.items():
            times.sort()
            if len(times) < 2:
                continue
            total_hours = (times[-1] - times[0]).total_seconds() / 3600
            if total_hours > 0:
                hourly_counts = self._bin_by_hour(times, total_hours)
                self._baseline_rate[cat] = float(np.mean(hourly_counts))
                self._baseline_std[cat] = float(np.std(hourly_counts)) + 1e-9

        logger.info(f"Baseline fitted for {len(self._baseline_rate)} categories")

    def _bin_by_hour(self, times: list[datetime], total_hours: float) -> list[int]:
        if not times or total_hours <= 0:
            return [0]
        start = times[0]
        n_bins = max(1, int(total_hours))
        bins = [0] * n_bins
        for t in times:
            idx = min(int((t - start).total_seconds() / 3600), n_bins - 1)
            bins[idx] += 1
        return bins

    def observe_ticket(
        self,
        ticket: dict,
        predicted_category: str,
        classifier_confidence: float,
        retrieval_top_score: float,
    ) -> list[AnomalyEvent]:
        """Process one ticket and return any anomalies triggered."""
        new_events: list[AnomalyEvent] = []
        now = datetime.utcnow()

        self._volume[predicted_category].append(now)
        vol_event = self._check_volume(predicted_category, now)
        if vol_event:
            new_events.append(vol_event)

        if classifier_confidence < self.novelty_confidence_threshold:
            new_events.append(AnomalyEvent(
                type="novel_issue",
                severity="medium" if classifier_confidence < 0.2 else "low",
                message=f"Low classifier confidence ({classifier_confidence:.2f}) — possible new issue type",
                details={
                    "ticket_id": ticket.get("ticket_id"),
                    "predicted_category": predicted_category,
                    "confidence": classifier_confidence,
                    "subject": ticket.get("subject", "")[:100],
                },
            ))

        product = ticket.get("product", "unknown")
        score = self._sentiment_map.get(ticket.get("customer_sentiment", "neutral"), 0.0)
        self._sentiment_scores[product].append(score)
        sent_event = self._check_sentiment_shift(product)
        if sent_event:
            new_events.append(sent_event)

        self._retrieval_failures.append(retrieval_top_score)
        ret_event = self._check_retrieval_failures()
        if ret_event:
            new_events.append(ret_event)

        self.events.extend(new_events)
        return new_events

    def _check_volume(self, category: str, now: datetime) -> AnomalyEvent | None:
        cutoff = now - timedelta(hours=self.window_hours)
        recent = [t for t in self._volume[category] if t > cutoff]
        current_rate = len(recent) / self.window_hours

        baseline = self._baseline_rate.get(category, 0)
        std = self._baseline_std.get(category, 1)
        z = (current_rate - baseline) / std

        if z > self.z_threshold:
            return AnomalyEvent(
                type="volume_spike",
                severity="high" if z > self.z_threshold * 2 else "medium",
                message=f"Volume spike in '{category}': {current_rate:.1f}/hr vs baseline {baseline:.1f}/hr (z={z:.1f})",
                details={
                    "category": category,
                    "current_rate_per_hour": round(current_rate, 2),
                    "baseline_rate_per_hour": round(baseline, 2),
                    "z_score": round(z, 2),
                },
            )
        return None

    def _check_sentiment_shift(self, product: str) -> AnomalyEvent | None:
        scores = list(self._sentiment_scores[product])
        if len(scores) < 20:
            return None
        recent_mean = np.mean(scores[-10:])
        hist_mean = np.mean(scores[:-10])
        hist_std = np.std(scores[:-10]) + 1e-9
        z = (recent_mean - hist_mean) / hist_std
        if z < -self.z_threshold:
            return AnomalyEvent(
                type="sentiment_shift",
                severity="high" if z < -self.z_threshold * 1.5 else "medium",
                message=f"Negative sentiment shift for '{product}': recent {recent_mean:.2f} vs historical {hist_mean:.2f}",
                details={
                    "product": product,
                    "recent_sentiment_avg": round(recent_mean, 3),
                    "historical_sentiment_avg": round(hist_mean, 3),
                    "z_score": round(z, 2),
                },
            )
        return None

    def _check_retrieval_failures(self) -> AnomalyEvent | None:
        scores = list(self._retrieval_failures)
        if len(scores) < 50:
            return None
        recent_50 = scores[-50:]
        failure_rate = sum(1 for s in recent_50 if s < self.retrieval_score_threshold) / 50
        if failure_rate > 0.4:
            return AnomalyEvent(
                type="retrieval_failure",
                severity="high" if failure_rate > 0.6 else "medium",
                message=f"High retrieval failure rate: {failure_rate:.0%} of last 50 queries below threshold",
                details={
                    "failure_rate": round(failure_rate, 3),
                    "threshold": self.retrieval_score_threshold,
                    "sample_size": 50,
                },
            )
        return None

    def get_summary(self) -> dict:
        by_type: dict[str, int] = defaultdict(int)
        by_severity: dict[str, int] = defaultdict(int)
        for evt in self.events:
            by_type[evt.type] += 1
            by_severity[evt.severity] += 1
        return {
            "total_events": len(self.events),
            "by_type": dict(by_type),
            "by_severity": dict(by_severity),
            "latest_events": [
                {"type": e.type, "severity": e.severity, "message": e.message, "at": e.detected_at}
                for e in self.events[-10:]
            ],
        }
