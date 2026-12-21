"""The simulated world around the library: its readers, its raters, and its clusters.

Nothing in this file is a measurement of a real system. It stands in for the
three things that a real evaluation gets from outside:

    the request log     what readers searched for, and when
    the ratings         how three raters graded a record for a query
    the environment     how long each stage took, and which calls timed out

Every draw comes from a seed, so each function returns the same values on
every machine and on every Python version from 3.10.
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

from catalog import (
    AUDIOBOOK,
    BY_ID,
    CATALOG,
    EBOOK,
    NEW_COLLECTION,
    PRINT,
    SHARDS,
    STUDY_GUIDE,
    WORKS,
    Book,
)
from pipeline import Config, search

SEARCH, SUGGEST = "search", "suggest"
LIVE, SHADOW, REPLAY = "live", "shadow", "replay"
WEB, MOBILE, KIOSK = "web", "mobile", "kiosk"

# Requests in each hour of the day, before the random variation of +-10%.
HOURLY = (
    110, 70, 50, 40, 40, 70, 180, 420, 680, 880, 980, 1040,
    1080, 1040, 990, 1040, 1140, 1240, 1400, 1520, 1480, 1180, 680, 290,
)  # fmt: skip
KIOSK_HOURS = range(9, 19)

NOW_HOUR = 30 * 24 + 21  # Day 30, 21:00. Hours count from the start of day 0.
ANNOUNCED_HOUR = 23 * 24  # The newsletter announced the new collection on day 23.
LOG_DAYS = 14  # The log keeps 14 days.
STATIC_EXPORT_HOUR = 21  # Someone exported the static query set on day 0 at 21:00.

TITLE_SHARE, AUTHOR_SHARE, TOPIC_SHARE = 0.70, 0.16, 0.14
SURNAME_RATE, AUDIOBOOK_RATE, TYPO_RATE = 0.12, 0.08, 0.03

# How much readers search for each new title after the newsletter, on the
# scale of the print checkouts of an established work.
NEWSLETTER_DEMAND = {
    "The War of the Worlds": 2600,
    "The Time Machine": 2200,
    "The Invisible Man": 2000,
    "The Island of Doctor Moreau": 700,
    "The First Men in the Moon": 500,
    "When the Sleeper Wakes": 200,
}


class Request(NamedTuple):
    """One line of the request log."""

    minute: int  # minutes since the start of day 0
    client: str  # web, mobile, or kiosk
    use_case: str  # search, or suggest for the completions under the search box
    traffic: str  # live, shadow, or replay
    query: str
    took_ms: int  # the latency that production logged


@dataclass(frozen=True)
class Intent:
    """What the reader who typed a query wants. The raters grade against it."""

    kind: str  # title, author, or topic
    target: str  # the title, the words of the author's name, or the topic
    format: str | None = None  # the edition that the query names, if any


def _rng(*key: object) -> random.Random:
    """Return a generator for one purpose. Only its random() method is used,
    because Python guarantees the sequence of that method for a given seed."""
    return random.Random(zlib.crc32(repr(key).encode()))


def _normal(rng: random.Random) -> float:
    return math.sqrt(-2 * math.log(1 - rng.random())) * math.cos(
        2 * math.pi * rng.random()
    )


def _typo(text: str) -> str:
    """Drop the second letter of the longest word."""
    words = text.split()
    longest = max(range(len(words)), key=lambda i: len(words[i]))
    words[longest] = words[longest][0] + words[longest][2:]
    return " ".join(words)


def _query_forms() -> tuple[dict[str, Intent], dict[str, list[tuple[str, float]]]]:
    """Build every query that a reader can type, and the forms of each title."""
    intents: dict[str, Intent] = {}
    title_forms: dict[str, list[tuple[str, float]]] = {}
    for title, author, topics, _, _ in WORKS + NEW_COLLECTION:
        plain = title.lower()
        surname = author.lower().split()[-1]
        has_audiobook = any(b.title == title and b.kind == AUDIOBOOK for b in CATALOG)
        forms = [(f"{plain} {surname}", SURNAME_RATE), (_typo(plain), TYPO_RATE)]
        if has_audiobook:
            forms.append((f"{plain} audiobook", AUDIOBOOK_RATE))
        forms.insert(0, (plain, 1 - sum(rate for _, rate in forms)))
        title_forms[title] = forms
        for text, _ in forms:
            wants = AUDIOBOOK if text.endswith(" audiobook") else None
            intents[text] = Intent("title", title, wants)
        if author != "Anonymous":
            name = author.lower().replace(".", "")
            for text in (name, surname):
                intents.setdefault(text, Intent("author", text))
        for topic in topics.split("; "):
            intents.setdefault(topic, Intent("topic", topic))
    return intents, title_forms


INTENTS, _TITLE_FORMS = _query_forms()


@cache
def query_mix(announced: bool) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Return every query with its cumulative share of the search requests.

    Readers ask for a work in proportion to its demand. Before the
    newsletter, nobody asks for the new collection.
    """
    works = WORKS + (NEW_COLLECTION if announced else ())
    demand = {
        title: NEWSLETTER_DEMAND.get(title, checkouts)
        for title, _, _, checkouts, _ in works
    }
    by_author: dict[str, float] = {}
    by_topic: dict[str, float] = {}
    for title, author, topics, _, _ in works:
        if author != "Anonymous":
            by_author[author] = by_author.get(author, 0) + demand[title]
        for topic in topics.split("; "):
            by_topic[topic] = by_topic.get(topic, 0) + demand[title]

    shares: dict[str, float] = {}

    def add(text: str, share: float) -> None:
        shares[text] = shares.get(text, 0) + share

    for title, amount in demand.items():
        for text, rate in _TITLE_FORMS[title]:
            add(text, TITLE_SHARE * amount / sum(demand.values()) * rate)
    for author, amount in by_author.items():
        name = author.lower().replace(".", "")
        share = AUTHOR_SHARE * amount / sum(by_author.values())
        add(name, share * 0.6)
        add(name.split()[-1], share * 0.4)
    for topic, amount in by_topic.items():
        add(topic, TOPIC_SHARE * amount / sum(by_topic.values()))

    texts, cumulative, total = [], [], 0.0
    for text, share in shares.items():
        total += share
        texts.append(text)
        cumulative.append(total)
    return tuple(texts), tuple(cumulative)


def _pick(texts: tuple[str, ...], cumulative: tuple[float, ...], draw: float) -> str:
    low, high = 0, len(cumulative) - 1
    target = draw * cumulative[-1]
    while low < high:
        middle = (low + high) // 2
        if cumulative[middle] < target:
            low = middle + 1
        else:
            high = middle
    return texts[low]


@cache
def requests_between(first_hour: int, end_hour: int) -> tuple[Request, ...]:
    """Return the log lines of the hours from first_hour up to end_hour, in time order."""
    log = []
    for hour in range(first_hour, end_hour):
        rng = _rng("hour", hour)
        texts, cumulative = query_mix(hour >= ANNOUNCED_HOUR)
        kiosks_open = hour % 24 in KIOSK_HOURS
        lines = []
        for _ in range(round(HOURLY[hour % 24] * (0.9 + 0.2 * rng.random()))):
            minute = hour * 60 + int(rng.random() * 60)
            draw = rng.random()
            client = (
                KIOSK if draw < 0.06 and kiosks_open else MOBILE if draw < 0.42 else WEB
            )
            use_case = SEARCH if rng.random() < 0.85 else SUGGEST
            draw = rng.random()
            traffic = LIVE if draw < 0.90 else SHADOW if draw < 0.97 else REPLAY
            query = _pick(texts, cumulative, rng.random())
            if use_case == SUGGEST:
                query = query[: 3 + int(rng.random() * 4)]
            took_ms = round(60 * math.exp(0.35 * _normal(rng)))
            lines.append(Request(minute, client, use_case, traffic, query, took_ms))
        log.extend(sorted(lines, key=lambda line: line.minute))
    return tuple(log)


def request_log() -> tuple[Request, ...]:
    """Return the 14 days of the log that end now."""
    return requests_between(NOW_HOUR - LOG_DAYS * 24, NOW_HOUR)


RATERS = 3
RATER_SLIP = 0.10

_AUTHOR_OF = {title: author for title, author, _, _, _ in WORKS + NEW_COLLECTION}
_EDITION_PENALTY = {AUDIOBOOK: 1, STUDY_GUIDE: 2}


def rule_grade(intent: Intent, book: Book) -> int:
    """Grade a record for an intent, from 0 to 3, by the rule that the raters follow.

    3  the work, the author, or the format that the reader asked for
    2  a good substitute: another format of the work, or a book on the topic
    1  related: a study guide, or another book by the same author
    0  anything else
    """
    penalty = _EDITION_PENALTY.get(book.kind, 0)
    if intent.kind == "title":
        if book.title != intent.target:
            same_author = book.author == _AUTHOR_OF[intent.target]
            return int(same_author and book.kind in (PRINT, EBOOK))
        if intent.format is None:
            return 3 - penalty
        return 3 if book.kind == intent.format else 1 if book.kind == STUDY_GUIDE else 2
    if intent.kind == "author":
        name = set(book.author.lower().replace(".", "").split())
        return 3 - penalty if set(intent.target.split()) <= name else 0
    return max(0, 2 - penalty) if intent.target in book.topics else 0


@cache
def ratings(query: str) -> dict[str, tuple[int, ...]]:
    """Return the votes of the three raters on each record that the rule grades above 0.

    A rater reports the rule grade, and slips by one grade one time in ten.
    A record without an entry has the grade 0.
    """
    intent = INTENTS[query]
    rated = {}
    for book in CATALOG:
        grade = rule_grade(intent, book)
        if grade == 0:
            continue
        votes = []
        for rater in range(RATERS):
            slip = _rng("rater", query, book.id, rater).random()
            step = -1 if slip < RATER_SLIP / 2 else 1 if slip < RATER_SLIP else 0
            votes.append(min(3, max(0, grade + step)))
        rated[book.id] = tuple(votes)
    return rated


OK, TIMEOUT = "ok", "timeout"

WARMUP = 20  # The first responses of a run hit cold caches. No statistic counts them.
WARMUP_SLOWDOWN = 2.2
SHARD_MEDIAN_MS, SHARD_SIGMA, SHARD_MS_PER_MATCH = 18.0, 0.30, 0.2
RANKER_MEDIAN_MS, RANKER_SIGMA, RANKER_MS_FIXED = 32.0, 0.25, 10.0
SHARD_DEADLINE_MS = 60.0  # A shard that is slower is left out of the response.
RANKER_DEADLINE_MS = 90.0  # A ranker that is slower is replaced by default scores.
REQUEST_TIMEOUT_MS = 130.0  # A request that is slower fails.
RULES_MS = 0.4
PAUSE_RATE, PAUSE_MS = 0.0005, 120.0  # A rare pause makes one call miss its deadline.
BUSY_SLOWDOWN = 4.5  # Another team's job makes one shard this much slower.


@dataclass(frozen=True)
class Environment:
    """A cluster that runs the evaluation.

    busy_chance is the chance that a run shares the cluster with another
    team's job. That job slows one shard for a part of the run.
    """

    name: str
    busy_chance: float


QUIET = Environment("quiet cluster", 0.0)
SHARED = Environment("shared cluster", 0.3)


class Response(NamedTuple):
    """What one request returned, and how its time was spent."""

    query: str
    status: str  # OK, or TIMEOUT when the request ran out of time
    page: tuple[str, ...]  # the record ids, best first
    took_ms: float
    shard_ms: tuple[float, ...]
    shards_answered: tuple[bool, ...]
    merge_ms: float
    ranker_ms: float
    fallback: bool  # the ranker timed out and the default scores ranked the page
    rules_ms: float


@dataclass(frozen=True)
class Run:
    """One pass of a query set through one system on one cluster."""

    system: str
    run_id: str
    responses: tuple[Response, ...]  # one per request, without the warm-up
    warmup: tuple[Response, ...]


def execute(
    config: Config, queries: tuple[str, ...], environment: Environment, run_id: str
) -> Run:
    """Send every query through the system and record each response.

    The first WARMUP queries are sent once more before the run, against cold
    caches. Their responses are kept apart.
    """
    rng = _rng(environment.name, run_id)
    busy_shard, busy_from, busy_to = -1, 0, 0
    if rng.random() < environment.busy_chance:
        busy_shard = int(rng.random() * SHARDS)
        busy_from = int(rng.random() * 0.5 * len(queries))
        busy_to = busy_from + int((0.2 + 0.25 * rng.random()) * len(queries))

    def respond(position: int, query: str, cold: bool) -> Response:
        matched = matches_per_shard(config, query)
        shard_ms, answered = [], []
        for shard in range(SHARDS):
            took = SHARD_MEDIAN_MS * math.exp(SHARD_SIGMA * _normal(rng))
            took += SHARD_MS_PER_MATCH * matched[shard]
            if cold:
                took *= WARMUP_SLOWDOWN
            if shard == busy_shard and busy_from <= position < busy_to:
                took *= BUSY_SLOWDOWN
            if rng.random() < PAUSE_RATE:
                took += PAUSE_MS
            answered.append(took <= SHARD_DEADLINE_MS)
            shard_ms.append(round(min(took, SHARD_DEADLINE_MS), 1))
        ranker_ms = (
            RANKER_MEDIAN_MS * math.exp(RANKER_SIGMA * _normal(rng)) + RANKER_MS_FIXED
        )
        if rng.random() < PAUSE_RATE:
            ranker_ms += PAUSE_MS
        fallback = ranker_ms > RANKER_DEADLINE_MS
        ranker_ms = round(min(ranker_ms, RANKER_DEADLINE_MS), 1)
        down = frozenset(shard for shard in range(SHARDS) if not answered[shard])
        found = search(config, query, down, not fallback)
        merge_ms = round(0.8 + 0.03 * len(found.trace[2].kept), 1)
        took_ms = round(max(shard_ms) + merge_ms + ranker_ms + RULES_MS, 1)
        timed_out = took_ms > REQUEST_TIMEOUT_MS
        return Response(
            query=query,
            status=TIMEOUT if timed_out else OK,
            page=() if timed_out else found.page,
            took_ms=REQUEST_TIMEOUT_MS if timed_out else took_ms,
            shard_ms=tuple(shard_ms),
            shards_answered=tuple(answered),
            merge_ms=merge_ms,
            ranker_ms=ranker_ms,
            fallback=fallback,
            rules_ms=RULES_MS,
        )

    warmup = tuple(respond(-1, query, True) for query in queries[:WARMUP])
    responses = tuple(
        respond(position, query, False) for position, query in enumerate(queries)
    )
    return Run(config.name, run_id, responses, warmup)


def payloads(run: Run) -> list[dict[str, object]]:
    """Return the body of each response of a run, as a client receives it.

    copies_available comes from the circulation system when the response is
    built, and a copy can come back between two runs. In each run, about 1
    record in 20 shows one copy more than the catalog, so the field differs
    between two runs of one system for about 1 record in 10.
    """
    return [
        {
            "took_ms": response.took_ms,
            "results": [
                {
                    "id": book_id,
                    "copies_available": BY_ID[book_id].copies
                    + (zlib.crc32(f"{run.run_id} {book_id}".encode()) % 20 == 0),
                }
                for book_id in response.page
            ],
        }
        for response in run.responses
    ]


@cache
def matches_per_shard(config: Config, query: str) -> tuple[int, ...]:
    """Count the records that each shard collects for a query."""
    collected = search(config, query).trace[0]
    return tuple(
        sum(row.source == shard for row in collected.kept) for shard in range(SHARDS)
    )
