"""Thread-safe metrics collection and Prometheus rendering."""

from __future__ import annotations

import collections
import threading
from typing import Any, Deque, Dict, List

from .rules import extract_categories_from_reasons

_LATENCY_WINDOW_SIZE = 2048


class MetricsCollector:
    """Aggregates counters/histograms exportable to Prometheus."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests_total = 0
        self._blocked_total = 0
        self._route_counts: collections.Counter = collections.Counter()
        self._category_block_counts: collections.Counter = collections.Counter()
        self._latency_total_ms: Dict[str, float] = collections.defaultdict(float)
        self._similarity_buckets: collections.Counter = collections.Counter()
        self._latency_window_ms: Deque[float] = collections.deque(maxlen=_LATENCY_WINDOW_SIZE)

    def record(
        self,
        route: str,
        detection_reasons: List[str],
        stage_latencies_ms: Dict[str, float],
        semantic_similarity: float,
    ) -> None:
        """Record counters/histograms for a single validation request."""
        with self._lock:
            self._requests_total += 1
            self._route_counts[route] += 1
            total_latency = float(stage_latencies_ms.get("total", 0.0))
            self._latency_total_ms[route] += total_latency
            self._latency_window_ms.append(total_latency)
            if detection_reasons:
                self._blocked_total += 1
                for category in extract_categories_from_reasons(detection_reasons):
                    self._category_block_counts[category] += 1
            self._similarity_buckets[self._bucketize_similarity(semantic_similarity)] += 1

    def snapshot(self) -> Dict[str, Any]:
        """Return metrics in dictionary form for custom exporters."""
        with self._lock:
            return {
                "requests_total": self._requests_total,
                "blocked_total": self._blocked_total,
                "route_counts": dict(self._route_counts),
                "category_block_counts": dict(self._category_block_counts),
                "latency_total_ms": dict(self._latency_total_ms),
                "latency_p99_ms": self._percentile(list(self._latency_window_ms), 99.0),
                "semantic_similarity_buckets": dict(self._similarity_buckets),
            }

    def render_prometheus(self) -> str:
        """Render current counters in Prometheus text exposition format."""
        snapshot = self.snapshot()
        lines: List[str] = [
            "# HELP rag_validator_requests_total Total validation requests.",
            "# TYPE rag_validator_requests_total counter",
            f"rag_validator_requests_total {snapshot['requests_total']}",
            "# HELP rag_validator_blocked_total Total blocked validations.",
            "# TYPE rag_validator_blocked_total counter",
            f"rag_validator_blocked_total {snapshot['blocked_total']}",
            "# HELP rag_validator_latency_p99_ms Sliding window p99 latency (ms).",
            "# TYPE rag_validator_latency_p99_ms gauge",
            f"rag_validator_latency_p99_ms {snapshot['latency_p99_ms']:.3f}",
        ]
        for route, value in sorted(snapshot["route_counts"].items()):
            label = self._escape_label(route)
            lines.append(f'rag_validator_route_requests_total{{route="{label}"}} {value}')
        for category, value in sorted(snapshot["category_block_counts"].items()):
            label = self._escape_label(category)
            lines.append(f'rag_validator_block_category_total{{category="{label}"}} {value}')
        for bucket, value in sorted(snapshot["semantic_similarity_buckets"].items()):
            label = self._escape_label(bucket)
            lines.append(f'rag_validator_semantic_similarity_bucket{{bucket="{label}"}} {value}')
        return "\n".join(lines) + "\n"

    @staticmethod
    def _escape_label(value: str) -> str:
        """Escape a Prometheus label value per the text exposition format.

        Prevents malformed output or metric injection when a label (e.g. a
        category name sourced from YAML) contains a backslash, double quote or
        newline.
        """
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    @staticmethod
    def _bucketize_similarity(score: float) -> str:
        """Map similarity score to a fixed-width 0.1-wide bucket label."""
        non_finite = score != score or score == float("inf") or score == float("-inf")
        if not isinstance(score, (int, float)) or non_finite:
            bounded = 0.0
        else:
            bounded = max(0.0, min(1.0, float(score)))
        lower = int(bounded * 10) / 10
        upper = min(1.0, lower + 0.1)
        return f"{lower:.1f}_{upper:.1f}"

    @staticmethod
    def _percentile(values: List[float], percentile: float) -> float:
        """Return nearest-rank percentile for a list of numeric values."""
        if not values:
            return 0.0
        ordered = sorted(values)
        index = int(round((percentile / 100.0) * (len(ordered) - 1)))
        return ordered[index]
