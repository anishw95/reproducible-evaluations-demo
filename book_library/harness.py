"""The evaluation harness: run a query set through a system, then score the run.

A run produces two kinds of numbers, and the harness keeps them together:

    quality   Hit@10, WRP@10, and NDCG@10, as the mean over every request
    health    latency, timeouts, partial responses, and ranker fallbacks

A request that timed out returned nothing, so it scores 0. It stays in the
mean. Dropping it would raise the score of a run for failing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import simulate
from health import Health, health
from metrics import hit_at_k, majority_vote, ndcg_at_k, wrp_at_k
from noise import Comparison, compare
from pipeline import Config
from simulate import Environment, Response

K = 10
NDCG, HIT, WRP, P95 = "NDCG@10", "Hit@10", "WRP@10", "p95 ms"


@dataclass(frozen=True)
class Measured:
    """The numbers of one run. values maps NDCG, HIT, WRP, and P95 to a number."""

    values: dict[str, float]
    health: Health

    @property
    def complaint(self) -> str:
        """Say why the run fails the health gate, or return an empty string.

        The share is cut off after two decimals, not rounded, so that a run
        just below the gate is never said to reach it. Whole-number division
        makes the cut exact.
        """
        if self.health.passes:
            return ""
        hundredths = self.health.complete * 10000 // self.health.requests
        return (
            f"{hundredths // 100}.{hundredths % 100:02d}% of its responses are complete"
        )


@cache
def labels(query: str) -> dict[str, int]:
    """Return the grade of each relevant record: the majority vote of its raters."""
    votes = simulate.ratings(query)
    graded = {book_id: majority_vote(grades) for book_id, grades in votes.items()}
    return {book_id: grade for book_id, grade in graded.items() if grade > 0}


def grades(query: str, page: Sequence[str]) -> list[int]:
    """Return the grade of each result on a page, in rank order."""
    graded = labels(query)
    return [graded.get(book_id, 0) for book_id in page]


@cache
def page_scores(query: str, page: tuple[str, ...]) -> dict[str, float]:
    """Score one page with each quality metric."""
    ranked = grades(query, page)
    return {
        NDCG: ndcg_at_k(ranked, labels(query).values(), K),
        HIT: hit_at_k(ranked, K),
        WRP: wrp_at_k(ranked, K),
    }


def quality(responses: Sequence[Response]) -> dict[str, float]:
    """Return the mean of each quality metric over every request of a run."""
    totals = {NDCG: 0.0, HIT: 0.0, WRP: 0.0}
    for response in responses:
        for metric, value in page_scores(response.query, response.page).items():
            totals[metric] += value
    return {metric: total / len(responses) for metric, total in totals.items()}


@cache
def measure(
    config: Config, queries: tuple[str, ...], environment: Environment, run_id: str
) -> Measured:
    """Run the queries once and return the quality and the health of the run."""
    run = simulate.execute(config, queries, environment, run_id)
    checked = health(run.responses, len(run.warmup))
    p95 = checked.latency.p95 if checked.latency else math.nan
    return Measured({**quality(run.responses), P95: p95}, checked)


def compare_systems(
    baseline: Config,
    candidate: Config,
    queries: tuple[str, ...],
    environment: Environment,
    experiment: str,
    value: str = NDCG,
    pairs: int = 8,
) -> Comparison:
    """Compare two systems with alternating runs: A, C, A, C, ..."""

    def runner(config: Config, side: str):
        def run(pair: int) -> tuple[float, str]:
            measured = pair_run(config, queries, environment, experiment, pair, side)
            return measured.values[value], measured.complaint

        return run

    return compare(runner(baseline, "A"), runner(candidate, "C"), pairs)


def pair_run(
    config: Config,
    queries: tuple[str, ...],
    environment: Environment,
    experiment: str,
    pair: int,
    side: str,
) -> Measured:
    """Measure one run of one pair of an experiment.

    side is "A" for the baseline and "C" for the candidate. compare_systems()
    reads the same runs, so a caller can show each pair of a comparison.
    """
    run_id = f"{experiment}, pair {pair}, run {side}"
    return measure(config, queries, environment, run_id)
