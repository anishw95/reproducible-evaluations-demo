"""Quality metrics for a ranked page, and two checks that need no labels.

Every metric takes the grades of the results in rank order. A grade runs
from 0 (not relevant) to 3 (exactly what the reader asked for).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any


def majority_vote(votes: Iterable[int]) -> int:
    """Return the grade that more than half of the raters gave.

    When no grade has more than half of the votes, return the middle grade of
    the votes in order. For an even number of votes, that is the upper of the
    two middle grades.
    """
    ordered = sorted(votes)
    grade, count = Counter(ordered).most_common(1)[0]
    return grade if count > len(ordered) / 2 else ordered[len(ordered) // 2]


def hit_at_k(grades: list[int], k: int) -> int:
    """1 if any of the first k results has a grade above 0, else 0."""
    return int(any(grade > 0 for grade in grades[:k]))


def wrp_at_k(grades: list[int], k: int) -> float:
    """Weighted reciprocal position: the result at rank i adds grade / i."""
    return sum(grade / rank for rank, grade in enumerate(grades[:k], start=1))


def dcg_at_k(grades: list[int], k: int) -> float:
    """The result at rank i adds (2^grade - 1) / log2(i + 1)."""
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades[:k], start=1)
    )


def ndcg_at_k(grades: list[int], all_grades: Iterable[int], k: int) -> float:
    """DCG of the page, divided by the DCG of the best page that the labels allow."""
    best = dcg_at_k(sorted(all_grades, reverse=True), k)
    return dcg_at_k(grades, k) / best if best else 0.0


def jaccard(first: Iterable[str], second: Iterable[str]) -> float:
    """Return the share of the ids on either page that are on both pages."""
    first, second = set(first), set(second)
    return len(first & second) / len(first | second) if first | second else 1.0


def differing(
    baseline: list[Any],
    candidate: list[Any],
    ignore: Iterable[str] = (),
    ignore_order: bool = False,
) -> list[int]:
    """Return the positions of the responses that are not equal, field by field.

    ignore names the fields to leave out, at any depth. ignore_order compares
    every list as if it had no order. A position that only one side has
    differs. Leave out only what differs between two runs of one system,
    such as a timing. Whatever a check leaves out, a regression can hide in.
    """
    ignored = frozenset(ignore)

    def strip(value: Any) -> Any:
        if type(value) is dict:
            return {
                key: strip(item) for key, item in value.items() if key not in ignored
            }
        if type(value) is list:
            items = [strip(item) for item in value]
            return sorted(items, key=_sorted_json) if ignore_order else items
        return value

    both = min(len(baseline), len(candidate))
    return [
        position
        for position in range(max(len(baseline), len(candidate)))
        if position >= both or strip(baseline[position]) != strip(candidate[position])
    ]


def _sorted_json(value: Any) -> str:
    """Give equal values one text, whatever the order of their keys."""
    return json.dumps(value, sort_keys=True)


class JudgeCache:
    """Keep every answer of an LLM judge, so that a rerun asks nothing twice.

    The key of an answer covers the model, the prompt, and the question. A
    new model or a new prompt therefore has no saved answers: it is a new
    evaluator, and its scores need their own baseline.
    """

    def __init__(self, model: str, prompt: str, ask: Callable[[str, str, str], Any]):
        self.model, self.prompt, self._ask = model, prompt, ask
        self.answers: dict[str, Any] = {}
        self.calls = 0

    def key(self, query: str, document: str) -> str:
        text = json.dumps([self.model, self.prompt, query, document])
        return hashlib.sha256(text.encode()).hexdigest()

    def judge(self, query: str, document: str) -> Any:
        key = self.key(query, document)
        if key not in self.answers:
            self.calls += 1
            self.answers[key] = self._ask(self.prompt, query, document)
        return self.answers[key]
