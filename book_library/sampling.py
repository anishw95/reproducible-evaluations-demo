"""Build a regression query set from a request log.

sample_requests() reads the log in this order:

    1. Keep the requests of the last window_hours hours.
    2. Keep live traffic, and the use case, client, and latency band asked for.
    3. If fewer than size requests are left, start again with widen_to_hours.
    4. If none are left, raise EmptySampleError.
    5. Draw size requests at random from what is left.

Every request that a step leaves out is counted under the reason.

The function has no filter on what the system returned, such as "had
results" or "was clicked". Such a filter removes the searches that failed,
and those are the ones a regression set has to keep.
"""

from __future__ import annotations

import random
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

LIVE = "live"


class EmptySampleError(LookupError):
    """No request in the log matches the filters, even in the wide window."""


@dataclass(frozen=True)
class Sample:
    """A query set, and what was left out of it.

    matched is the number of requests that passed every filter. excluded
    maps each reason to the number of requests that it removed.
    """

    requests: tuple[Any, ...]
    window_hours: int
    matched: int
    narrow_matched: int | None
    excluded: dict[str, int]


def sample_requests(
    log: Sequence[Any],
    now_minute: int,
    *,
    size: int = 2000,
    window_hours: int = 2,
    widen_to_hours: int = 24,
    use_case: str = "search",
    client: str | None = None,
    took_ms: tuple[int, int] | None = None,
    seed: int = 0,
) -> Sample:
    """Sample up to size requests from the most recent part of a log.

    log is in time order. Each request has the attributes minute, traffic,
    use_case, client, and took_ms. took_ms keeps the requests whose logged
    latency is from the first value up to the second.
    """
    if widen_to_hours < window_hours:
        raise ValueError("widen_to_hours must be at least window_hours")
    narrow_matched = None
    for hours in (window_hours, widen_to_hours):
        start = bisect_left(
            log, now_minute - hours * 60, key=lambda request: request.minute
        )
        excluded = {"outside the window": start}
        pool = []
        for request in log[start:]:
            if request.minute >= now_minute:
                reason = "outside the window"
            elif request.traffic != LIVE:
                reason = f"{request.traffic} traffic"
            elif request.use_case != use_case:
                reason = f"use case {request.use_case}"
            elif client is not None and request.client != client:
                reason = "another client"
            elif took_ms is not None and not took_ms[0] <= request.took_ms < took_ms[1]:
                reason = "outside the latency band"
            else:
                pool.append(request)
                continue
            excluded[reason] = excluded.get(reason, 0) + 1
        if len(pool) >= size:
            break
        if hours == window_hours:
            narrow_matched = len(pool)
    if not pool:
        raise EmptySampleError(f"no request matches in the last {widen_to_hours} hours")
    chosen = draw_positions(len(pool), min(size, len(pool)), random.Random(seed))
    if len(pool) > size:
        excluded["matched, not drawn"] = len(pool) - size
    return Sample(
        requests=tuple(pool[index] for index in chosen),
        window_hours=hours,
        matched=len(pool),
        narrow_matched=narrow_matched,
        excluded=excluded,
    )


def draw_positions(count: int, size: int, rng: random.Random) -> list[int]:
    """Draw size different positions below count, and return them in order.

    The draw uses only rng.random(), whose sequence Python guarantees for a
    given seed.
    """
    moved: dict[int, int] = {}
    chosen = []
    for position in range(size):
        other = position + int(rng.random() * (count - position))
        chosen.append(moved.get(other, other))
        moved[other] = moved.get(position, position)
    return sorted(chosen)
