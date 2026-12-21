"""A stage trace: what a search pipeline kept and dropped at each stage boundary.

A pipeline takes one Snapshot at each boundary. A snapshot lists every
candidate that is alive at that boundary, and every candidate that the stage
dropped on the way there, with the reason. store() turns the snapshots into
the plain JSON form that a log line keeps. fate() and funnel() read that form.

The rules that this module encodes:

    Counts are always complete. store() writes the total, the count per
    source, and the count per drop reason in full, whatever the byte cap is.

    A value over the byte cap is replaced whole. Its place holds a marker
    that says "not captured". The list is never shortened and never emptied,
    because a reader cannot tell a shortened list from a complete one.

    "Not captured" is not "absent". fate() answers "unknown" when the list
    that would hold the answer was not captured. It says that a stage
    dropped a candidate only when the trace shows that no copy is alive.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

BOUNDARIES = (
    "shard collection",
    "fan-out",
    "first-phase merge",
    "first-phase reorder",
    "second-phase sort",
    "second-phase reorder",
    "final page",
)

EXAMPLE_IDS = 3


@dataclass(frozen=True)
class Kept:
    """One candidate that is alive at a boundary.

    source is the shard that returned the candidate. rank counts from 1.
    parts says what the ranking phase made the score from, such as
    {"words": 2.0, "popularity": 3.0}. boosts maps each business rule that
    fired for the candidate to what the rule added to the score.
    """

    id: str
    source: int
    rank: int
    score: float
    parts: dict[str, float] = field(default_factory=dict)
    boosts: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Dropped:
    """One candidate that a stage dropped, where it stood, and why."""

    id: str
    source: int
    rank: int
    score: float
    reason: str
    detail: str


@dataclass(frozen=True)
class Snapshot:
    """The candidates at one stage boundary.

    ranked_per_source is True when each rank counts within one source, as it
    does before the sources are merged. notes holds the facts about the stage
    itself: the cutoff, the model and whether it fell back to default scores,
    the shards that answered, and the business rules that fired.
    """

    boundary: str
    kept: tuple[Kept, ...]
    dropped: tuple[Dropped, ...] = ()
    notes: dict[str, Any] = field(default_factory=dict)
    ranked_per_source: bool = False


def store(trace: tuple[Snapshot, ...], max_bytes: int) -> list[dict[str, Any]]:
    """Return the form of a trace that a log line keeps.

    The counts are complete. The two lists of candidates are each kept whole
    or replaced by a "not captured" marker, see cap(). The stored form is a
    copy: a change to it does not change the trace.
    """
    return [
        {
            "boundary": snapshot.boundary,
            "total": len(snapshot.kept),
            "per_source": _count(row.source for row in snapshot.kept),
            "dropped_total": len(snapshot.dropped),
            "dropped_by_reason": _count(row.reason for row in snapshot.dropped),
            "example_ids": [row.id for row in snapshot.kept[:EXAMPLE_IDS]],
            "ranked_per_source": snapshot.ranked_per_source,
            "notes": copy.deepcopy(snapshot.notes),
            "kept": cap([_plain(row) for row in snapshot.kept], max_bytes),
            "dropped": cap([_plain(row) for row in snapshot.dropped], max_bytes),
        }
        for snapshot in trace
    ]


def cap(value: Any, max_bytes: int) -> Any:
    """Return the value, or a "not captured" marker if it is over the cap."""
    size = len(json.dumps(value, separators=(",", ":")).encode())
    if size <= max_bytes:
        return value
    return {"not_captured": True, "size_bytes": size, "max_bytes": max_bytes}


def not_captured(value: Any) -> bool:
    return type(value) is dict and value.get("not_captured") is True


def fate(stored: list[dict[str, Any]], candidate_id: str) -> list[tuple[str, str]]:
    """Say what happened to one candidate at each boundary, in order.

    fate() relies on two rules of a trace. A candidate that is alive at one
    boundary is, at the next boundary, in the list of kept candidates or in
    the list of dropped ones. A candidate can be in both lists when two
    sources hold it, because the stage drops one copy and keeps the other.

    The answer at a boundary is one of these:

        rank N            The candidate is alive. "of M on shard S" follows
                          while each shard ranks on its own. A business rule
                          that boosted the candidate follows in brackets. A
                          boosted candidate that moved above this one follows
                          after "behind".
        DROPPED: ...      The stage dropped the candidate, and no copy of it
                          is alive.
        unknown           The list of kept candidates was not captured, so
                          the candidate may be alive or not.
        gone: ...         The candidate is not alive, and the trace does not
                          show a drop at this boundary. The answer names
                          what can have dropped it.
        missing: ...      The candidate was alive, and no list of drops has
                          it. The trace is not complete.
        absent: ...       The candidate is not alive, and a list of drops
                          that was not captured may have held it.
        not collected     No shard returned the candidate, and a shard did
                          not answer.
        not matched       No shard returned the candidate.
        not reached       An earlier boundary has the last word.
    """
    story = []
    seen = False  # An earlier boundary showed the candidate alive.
    unsure = False  # Since then, or since the start, a kept list was not captured.
    blind = False  # Since then, or since the start, a dropped list was not captured.
    drop = ""  # The last drop of a copy at a boundary whose kept list was not captured.
    silent = done = False
    before: dict[str, int] = {}
    for snapshot in stored:
        kept, dropped, notes = snapshot["kept"], snapshot["dropped"], snapshot["notes"]
        silent |= notes.get("shards answered", 0) < notes.get("shards selected", 0)
        row = _find(dropped, candidate_id)
        dropped_here = f"{row['reason']} ({row['detail']})" if row else ""
        if done:
            answer = "not reached"
        elif alive := _find(kept, candidate_id):
            answer = _describe(snapshot, alive, before)
            seen, unsure, blind, drop = True, False, False, ""
        elif not_captured(kept):
            answer, unsure = "unknown (not captured)", True
            blind |= not_captured(dropped)
            if dropped_here:
                drop = f"{snapshot['boundary']} dropped it: {dropped_here}"
        else:
            done = True
            if dropped_here:
                answer = f"DROPPED: {dropped_here}"
            elif not_captured(dropped) and seen and not unsure:
                answer = "DROPPED: the reason was not captured"
            else:
                answer = _not_alive(seen, blind or not_captured(dropped), drop, silent)
        before = _ranks(snapshot)
        story.append((snapshot["boundary"], answer))
    return story


def _not_alive(seen: bool, blind: bool, drop: str, silent: bool) -> str:
    """Explain why a candidate is in neither list of a fully captured kept list.

    seen says that an earlier boundary showed the candidate alive. blind
    says that a list of drops since then, or since the start, was not
    captured. drop names an earlier drop of one copy. silent says that a
    shard did not answer.
    """
    if drop and blind:
        return f"gone: {drop}, or a boundary that was not captured dropped it"
    if drop:
        return f"gone: {drop}"
    if seen and blind:
        return "gone: a boundary that was not captured dropped it"
    if seen:
        return "missing: the trace does not say what dropped it"
    if blind and silent:
        return (
            "absent: it never matched, a shard that did not answer holds it,"
            " or a boundary that was not captured dropped it"
        )
    if blind:
        return (
            "absent: it never matched, or a boundary that was not captured dropped it"
        )
    if silent:
        return "not collected: a shard that did not answer may hold it"
    return "not matched"


def _ranks(snapshot: dict[str, Any]) -> dict[str, int]:
    """Return the rank of each candidate, when one list ranks every shard."""
    if snapshot["ranked_per_source"] or not_captured(snapshot["kept"]):
        return {}
    return {row["id"]: row["rank"] for row in snapshot["kept"]}


def funnel(
    stored: list[dict[str, Any]],
) -> list[tuple[str, int, dict[str, int], dict[str, int]]]:
    """Return (boundary, total, count per source, count per drop reason) rows."""
    return [
        (
            snapshot["boundary"],
            snapshot["total"],
            snapshot["per_source"],
            snapshot["dropped_by_reason"],
        )
        for snapshot in stored
    ]


def _describe(
    snapshot: dict[str, Any], row: dict[str, Any], before: dict[str, int]
) -> str:
    """Give the rank of a candidate, and each business rule that moved it.

    before holds the ranks at the boundary before this one. A candidate that
    was below this one there, is above it here, and has a boost was lifted
    past it by a business rule.
    """
    where = f"rank {row['rank']}"
    if snapshot["ranked_per_source"]:
        on_source = snapshot["per_source"][str(row["source"])]
        where += f" of {on_source} on shard {row['source']}"
    if row["boosts"]:
        where += f" ({_boosts(row)})"
    mine = before.get(row["id"])
    lifted = [
        f"{other['id']} ({_boosts(other)})"
        for other in snapshot["kept"]
        if mine is not None
        and other["boosts"]
        and other["rank"] < row["rank"]
        and before.get(other["id"], 0) > mine
    ]
    return where + (f", behind {', '.join(lifted)}" if lifted else "")


def _boosts(row: dict[str, Any]) -> str:
    return ", ".join(f"{name} {boost:+.2f}" for name, boost in row["boosts"].items())


def _find(rows: Any, candidate_id: str) -> dict[str, Any] | None:
    """Return the row of a candidate in a stored list, if the list was captured."""
    if not_captured(rows):
        return None
    return next((row for row in rows if row["id"] == candidate_id), None)


def _count(values: Any) -> dict[str, int]:
    return {str(value): count for value, count in sorted(Counter(values).items())}


def _plain(row: Kept | Dropped) -> dict[str, Any]:
    """Copy a row, so that a change to the stored form leaves the trace as it was."""
    return copy.deepcopy(vars(row))
