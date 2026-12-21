"""System health of one evaluation run: latency, failures, and degraded responses.

A quality score means little without these numbers next to it. A run whose
shards timed out returns worse pages, and the score drops, although the
ranking did not change.

health() reads these attributes of each response: status, took_ms,
shards_answered, and fallback.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

OK = "ok"

# A run passes the gate when at least this share of its requests is complete.
COMPLETE_GATE = 0.99


@dataclass(frozen=True)
class Latency:
    """Latency of the requests that succeeded, in milliseconds."""

    count: int
    avg: float
    p50: float
    p95: float
    p99: float
    p999: float
    max: float


@dataclass(frozen=True)
class Health:
    """What happened to the requests of one run.

    A request is complete when it succeeded, every shard answered, and the
    ranker scored it. partial counts the successes that lack a shard.
    fallbacks counts the successes that the default scores ranked. A request
    that timed out is in neither count. latency is None when no request
    succeeded.
    """

    requests: int
    warmup_skipped: int
    succeeded: int
    timed_out: int
    latency: Latency | None
    partial: int
    fallbacks: int
    complete: int
    shard_answers: tuple[int, ...]

    @property
    def complete_rate(self) -> float:
        return self.complete / self.requests

    @property
    def passes(self) -> bool:
        return self.complete_rate >= COMPLETE_GATE


def percentile(ordered: Sequence[float], percent: float) -> float:
    """Return the nearest-rank percentile of values that are in ascending order.

    The rank is the smallest whole number that is at least percent / 100
    times the count. The percent is read as the decimal number that it
    prints as, so that 99.9% of 1,000 values is rank 999 and not rank 1,000.
    """
    rank = math.ceil(Fraction(str(percent)) * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]


def latency(took_ms: Sequence[float]) -> Latency:
    """Summarize the latencies of at least one request."""
    ordered = sorted(took_ms)
    return Latency(
        count=len(ordered),
        avg=math.fsum(ordered) / len(ordered),
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
        p99=percentile(ordered, 99),
        p999=percentile(ordered, 99.9),
        max=ordered[-1],
    )


def is_complete(response: Any) -> bool:
    """Say whether a request succeeded with every shard and with the ranker."""
    return (
        response.status == OK
        and all(response.shards_answered)
        and not response.fallback
    )


def health(responses: Sequence[Any], warmup_skipped: int = 0) -> Health:
    """Summarize the responses of one run, without its warm-up responses."""
    succeeded = [response for response in responses if response.status == OK]
    shards = len(responses[0].shards_answered)
    return Health(
        requests=len(responses),
        warmup_skipped=warmup_skipped,
        succeeded=len(succeeded),
        timed_out=len(responses) - len(succeeded),
        latency=latency([response.took_ms for response in succeeded])
        if succeeded
        else None,
        partial=sum(not all(response.shards_answered) for response in succeeded),
        fallbacks=sum(response.fallback for response in succeeded),
        complete=sum(is_complete(response) for response in responses),
        shard_answers=tuple(
            sum(response.shards_answered[shard] for response in responses)
            for shard in range(shards)
        ),
    )
