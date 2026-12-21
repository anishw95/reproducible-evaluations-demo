"""The search pipeline of the book library. Every stage records what it did.

    shard collection      each shard collects the records that match a query
                          word, and gives each one a first-phase score
    fan-out               each shard returns its best few to the coordinator
    first-phase merge     the coordinator merges the lists of the shards in
                          score order and drops duplicates
    first-phase reorder   it keeps the top of the merged list
    second-phase sort     the ranker scores the survivors and keeps the top
    second-phase reorder  the business rules add their boosts and sort again
    final page            the reader gets the top of the list

The first phase is cheap and scores every match. The second phase is a model
that costs more, so it scores only what the first phase kept. search()
returns the page and one Snapshot for each of the seven boundaries.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import cache

from catalog import (
    AUDIOBOOK,
    CATALOG,
    EBOOK,
    LARGE_PRINT,
    PRINT,
    SHARDS,
    STUDY_GUIDE,
    Book,
    copies_yesterday,
    shards_of,
)
from stage_trace import BOUNDARIES, Dropped, Kept, Snapshot

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "the",
        "to",
        "with",
    }
)
FORMAT_WORDS = frozenset({AUDIOBOOK, EBOOK})

RANKER = "ranker-v3"
KIND_APPEAL = {
    PRINT: 1.0,
    EBOOK: 0.9,
    AUDIOBOOK: 0.6,
    LARGE_PRINT: 0.5,
    STUDY_GUIDE: 0.2,
}
MAX_POPULARITY = 12.0

WORDS = "words"
WORDS_X_POPULARITY = "words x popularity"
WORDS_THEN_POPULARITY = "words, then popularity"
TODAY, YESTERDAY = "today", "yesterday"

# The first-phase score of a record, from its word score and its popularity.
# A word score is a multiple of 0.5 and popularity is at most MAX_POPULARITY,
# so "words, then popularity" orders by popularity only the records that have
# the same word score.
FIRST_PHASE = {
    WORDS: lambda words, popularity: words,
    WORDS_X_POPULARITY: lambda words, popularity: words * popularity,
    WORDS_THEN_POPULARITY: lambda words, popularity: words + 0.01 * popularity,
}


@dataclass(frozen=True)
class Config:
    """One version of the search system: its ranking and its index.

    first_phase names an entry of FIRST_PHASE. availability says how old the
    count of available copies in the index is.
    """

    name: str
    first_phase: str = WORDS
    availability: str = TODAY
    shard_keep: int = 8
    first_phase_keep: int = 12
    second_phase_keep: int = 10
    page_size: int = 10


def _available_copies(config: Config, book: Book) -> int:
    return book.copies if config.availability == TODAY else copies_yesterday(book)


# Business rules: the name of the rule, its test, and what it adds to the score.
RULES = (
    ("available_now", lambda config, book: _available_copies(config, book) > 0, 0.05),
    ("new_arrival", lambda config, book: book.is_new, 0.03),
)


@dataclass(frozen=True)
class Indexed:
    """A catalog record with the words of each field that a query can match."""

    book: Book
    title: frozenset[str]
    author: frozenset[str]
    topics: frozenset[str]
    format: frozenset[str]
    popularity: float


@dataclass(frozen=True)
class Found:
    """The page that a search returns, and the trace of how it got there."""

    page: tuple[str, ...]
    trace: tuple[Snapshot, ...]


def words_of(text: str) -> frozenset[str]:
    """Split a text into the words that search matches on."""
    words = re.sub(r"[^a-z0-9]+", " ", re.sub("['\u2019]", "", text.lower())).split()
    return frozenset(word for word in words if len(word) > 1 and word not in STOPWORDS)


def popularity(checkouts: int) -> float:
    """Return 1.0 for a record with no checkouts, and about 11 for 2,000 checkouts."""
    return math.log2(2 + checkouts)


def _index() -> tuple[dict[str, Indexed], tuple[dict[str, tuple[Indexed, ...]], ...]]:
    """Build, for each shard, the records that contain each word."""
    entries = {}
    shards: list[dict[str, list[Indexed]]] = [{} for _ in range(SHARDS)]
    for book in CATALOG:
        entry = entries[book.id] = Indexed(
            book=book,
            title=words_of(book.title),
            author=words_of(book.author),
            topics=words_of(" ".join(book.topics)),
            format=frozenset({book.kind}) & FORMAT_WORDS,
            popularity=popularity(book.checkouts),
        )
        for shard in shards_of(book):
            for word in entry.title | entry.author | entry.topics | entry.format:
                shards[shard].setdefault(word, []).append(entry)
    frozen = tuple(
        {word: tuple(found) for word, found in shard.items()} for shard in shards
    )
    return entries, frozen


ENTRIES, INDEX = _index()


def word_score(query: frozenset[str], entry: Indexed) -> float:
    """Score how well a record matches the words of a query.

    Each query word adds 1 if the title has it and 1 if the author has it. It
    adds 0.5 if the topics have it and 0.5 if the format has it. A word in
    the title and in the topics therefore adds 1.5.
    """
    whole = len(query & entry.title) + len(query & entry.author)
    return whole + 0.5 * (len(query & entry.topics) + len(query & entry.format))


def ranker_score(query: frozenset[str], entry: Indexed) -> float:
    """Score one record for one query. A fixed formula stands in for a trained model.

    The formula rewards a record that covers the query, a record whose whole
    title is in the query, an edition that readers prefer, and some
    popularity.
    """
    words = query - FORMAT_WORDS or query
    covered = len(words & entry.title) + len(words & entry.author)
    covered += 0.6 * len(words & entry.topics)
    match = min(1.0, covered / len(words))
    whole_title = float(entry.title <= words)
    if query & FORMAT_WORDS:
        appeal = 1.0 if entry.format & query else 0.3
    else:
        appeal = KIND_APPEAL[entry.book.kind]
    demand = entry.popularity / MAX_POPULARITY
    return round(0.6 * match + 0.2 * whole_title + 0.15 * appeal + 0.05 * demand, 4)


@cache
def search(
    config: Config,
    text: str,
    down: frozenset[int] = frozenset(),
    ranker_up: bool = True,
) -> Found:
    """Run one query through every stage and take a snapshot at each boundary.

    down names the shards that did not answer in time. ranker_up is False
    when the ranker did not answer in time. The second phase then falls back
    to its default score, which is the first-phase score.
    """
    query = words_of(text)
    answered = [shard for shard in range(SHARDS) if shard not in down]
    fan_out = {
        "shards selected": SHARDS,
        "shards answered": len(answered),
        "shards down": sorted(down),
    }

    collected, returned, cut = [], [], []
    for shard in answered:
        rows = _collect(config, query, shard)
        kept, dropped = _trim(
            rows, config.shard_keep, "shard cutoff", f" on shard {shard}"
        )
        collected += rows
        returned += kept
        cut += dropped

    merged, duplicates = _merge(returned)
    first, first_cut = _trim(merged, config.first_phase_keep, "first-phase cutoff")

    if ranker_up:
        model = {"model": RANKER, "fallback": False}
        scored = [
            (row, ranker_score(query, ENTRIES[row.id]), "ranker") for row in first
        ]
    else:
        model = {
            "model": RANKER,
            "fallback": True,
            "default score": "first-phase score",
        }
        scored = [(row, row.score, "default") for row in first]
    ranked = _ranked(
        [
            Kept(row.id, row.source, 0, score, {name: score})
            for row, score, name in scored
        ]
    )
    second, second_cut = _trim(ranked, config.second_phase_keep, "second-phase cutoff")

    reordered, fired = _apply_rules(config, second)
    page, page_cut = _trim(reordered, config.page_size, "page cutoff")

    stages = (
        (collected, [], fan_out),
        (returned, cut, {**fan_out, "cutoff": config.shard_keep}),
        (merged, duplicates, {}),
        (
            first,
            first_cut,
            {"cutoff": config.first_phase_keep, "score": config.first_phase},
        ),
        (second, second_cut, {"cutoff": config.second_phase_keep, **model}),
        (reordered, [], {"rules fired": fired}),
        (page, page_cut, {"cutoff": config.page_size}),
    )
    trace = tuple(
        Snapshot(
            boundary, tuple(kept), tuple(dropped), notes, boundary in BOUNDARIES[:2]
        )
        for boundary, (kept, dropped, notes) in zip(BOUNDARIES, stages)
    )
    return Found(tuple(row.id for row in page), trace)


def _collect(config: Config, query: frozenset[str], shard: int) -> list[Kept]:
    """Score every record of one shard that contains a query word."""
    matches = {
        entry.book.id: entry
        for word in sorted(query)
        for entry in INDEX[shard].get(word, ())
    }
    rows = []
    for entry in matches.values():
        words = word_score(query, entry)
        score = round(FIRST_PHASE[config.first_phase](words, entry.popularity), 4)
        parts = {"words": words, "popularity": round(entry.popularity, 2)}
        rows.append(Kept(entry.book.id, shard, 0, score, parts))
    return _ranked(rows)


def _merge(returned: list[Kept]) -> tuple[list[Kept], list[Dropped]]:
    """Merge what the shards returned. A record that two shards hold is kept once."""
    merged, first_copy, duplicates = [], {}, []
    for row in sorted(returned, key=lambda row: (-row.score, row.id, row.source)):
        if row.id in first_copy:
            detail = f"same record also came from shard {first_copy[row.id]}"
            duplicates.append(
                Dropped(row.id, row.source, row.rank, row.score, "duplicate", detail)
            )
        else:
            first_copy[row.id] = row.source
            merged.append(
                Kept(row.id, row.source, len(merged) + 1, row.score, row.parts)
            )
    return merged, duplicates


def _apply_rules(config: Config, rows: list[Kept]) -> tuple[list[Kept], dict[str, int]]:
    """Add the boost of each business rule that applies, then sort again."""
    fired: dict[str, int] = {}
    boosted = []
    for row in rows:
        boosts = {
            name: boost
            for name, applies, boost in RULES
            if applies(config, ENTRIES[row.id].book)
        }
        for name in boosts:
            fired[name] = fired.get(name, 0) + 1
        score = round(row.score + sum(boosts.values()), 4)
        boosted.append(Kept(row.id, row.source, 0, score, row.parts, boosts))
    return _ranked(boosted), fired


def _ranked(rows: list[Kept]) -> list[Kept]:
    """Sort rows by score, best first, and number them from 1."""
    ordered = sorted(rows, key=lambda row: (-row.score, row.id))
    return [
        Kept(row.id, row.source, rank, row.score, row.parts, row.boosts)
        for rank, row in enumerate(ordered, start=1)
    ]


def _trim(
    rows: list[Kept], keep: int, reason: str, where: str = ""
) -> tuple[list[Kept], list[Dropped]]:
    """Keep the first rows. Record each other row as dropped, with the reason."""
    dropped = [
        Dropped(
            row.id,
            row.source,
            row.rank,
            row.score,
            reason,
            f"rank {row.rank} > top {keep}{where}",
        )
        for row in rows[keep:]
    ]
    return rows[:keep], dropped
