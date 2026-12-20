"""Run records for reproducible evaluation. Standard library only, Python 3.10+.

A run keeps three things: the artifacts that produced its outputs, the
artifacts that score them, and the outputs. From those it answers three
questions before anyone reads a score:

    Run.manifest    what exactly went into this run?
    compare()       did anything change besides what the experiment declared?
    summarize()     how many queries does the score cover?

Copy this file into your project. It scores Hit@k only. Another metric needs
changes in hit_at_k(), in summarize(), and in the evaluator check in Run.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

OK = "ok"
TIMEOUT = "timeout"
STATUSES = (OK, TIMEOUT)


class RecordError(ValueError):
    """A run is malformed, or a stored bundle no longer matches its manifest."""


def digest(value: Any) -> str:
    """Return the SHA-256 of a JSON-compatible value in a stable text form."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Output:
    """What the system returned for one attempted query.

    status is OK or TIMEOUT. results holds the ranked ids, best first, and
    is empty for a query that timed out.
    """

    query_id: str
    status: str
    results: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            type(self.query_id) is not str
            or self.status not in STATUSES
            or type(self.results) is not tuple
            or any(type(result) is not str for result in self.results)
            or (self.status == TIMEOUT and self.results)
        ):
            raise RecordError(f"malformed output: {self!r}")


@dataclass(frozen=True)
class Manifest:
    """The name of a run, one digest per artifact, grouped as the run groups
    them, and one digest for the outputs."""

    name: str
    system: dict[str, str]
    scoring: dict[str, str]
    outputs: str

    def changed(self, other: Manifest) -> set[str]:
        """Name every artifact that differs in digest or group, or that only
        one side has."""
        return {name for name, _, _ in self._entries() ^ other._entries()}

    def _entries(self) -> set[tuple[str, str, str]]:
        system = {(name, "system", value) for name, value in self.system.items()}
        scoring = {(name, "scoring", value) for name, value in self.scoring.items()}
        return system | scoring


@dataclass(frozen=True)
class Run:
    """One evaluation run. A Run that exists has passed every check below.
    Treat it as read-only.

    system   artifacts that produce the outputs: queries, corpus, ranking, ...
    scoring  artifacts that score the outputs: "labels" maps each query id to
             a list of relevant ids, and "evaluator" is {"metric": "hit", "k": 1}
    outputs  one Output per labeled query, so a failed query still has a row

    Every artifact is plain JSON data, so a run reads back equal to what was saved.
    """

    name: str
    system: dict[str, Any]
    scoring: dict[str, Any]
    outputs: tuple[Output, ...]

    def __post_init__(self) -> None:
        def fail(problem: str) -> RecordError:
            return RecordError(f"{self.name}: {problem}")

        if type(self.name) is not str:
            raise RecordError(f"the name of a run must be a string: {self.name!r}")
        if type(self.system) is not dict or type(self.scoring) is not dict:
            raise fail("system and scoring must each be a dict of artifacts")
        if type(self.outputs) is not tuple or any(
            type(output) is not Output for output in self.outputs
        ):
            raise fail("outputs must be a tuple of Output")
        if wrong := _not_json(self.system) | _not_json(self.scoring):
            raise fail(f"artifact is not plain JSON data: {_names(wrong)}")
        if both := self.system.keys() & self.scoring.keys():
            raise fail(f"artifact is both system and scoring: {_names(both)}")
        try:
            labels = self.scoring["labels"]
            evaluator = self.scoring["evaluator"]
            metric, cutoff = evaluator["metric"], evaluator["k"]
        except (KeyError, TypeError):
            raise fail('scoring needs "labels" and "evaluator"') from None
        if (
            evaluator.keys() != {"metric", "k"}
            or metric != "hit"
            or type(cutoff) is not int
            or cutoff < 1
        ):
            raise fail(f"unknown evaluator {evaluator!r}; expected hit with k >= 1")
        if not labels or type(labels) is not dict:
            raise fail("labels must map at least one query id to its relevant ids")
        if wrong := {q for q, ids in labels.items() if not _is_id_list(ids)}:
            raise fail(f"relevant ids must be a list of strings: {_names(wrong)}")
        rows = Counter(output.query_id for output in self.outputs)
        queries = rows.keys() | labels.keys()
        if wrong := {q for q in queries if rows[q] != 1 or q not in labels}:
            raise fail(f"need exactly one output per labeled query: {_names(wrong)}")

    @property
    def manifest(self) -> Manifest:
        """Hash the current content. The manifest is derived, never stored."""
        return Manifest(
            name=self.name,
            system={name: digest(self.system[name]) for name in sorted(self.system)},
            scoring={name: digest(self.scoring[name]) for name in sorted(self.scoring)},
            outputs=digest([asdict(output) for output in self.outputs]),
        )


@dataclass(frozen=True)
class Verdict:
    """The result of checking a candidate run against a declared change."""

    declared: tuple[str, ...]
    changed: tuple[str, ...]
    undeclared: tuple[str, ...]
    outputs_must_match: bool
    outputs_identical: bool
    comparable: bool


@dataclass(frozen=True)
class Summary:
    """Scores for one run, with both denominators kept apart."""

    metric: str
    cutoff: int
    attempted: int
    completed: int
    hits: int
    completed_mean: float | None
    attempted_hit_rate: float
    scores: dict[str, int | None]


def compare(baseline: Run, candidate: Run, declared: Iterable[str]) -> Verdict:
    """Check that only the declared artifacts changed between two runs.

    Outputs may differ only when a declared system artifact changed. A rescore
    changes only scoring artifacts and a rerun changes nothing, so both must
    keep the outputs identical.
    """
    if isinstance(declared, (str, bytes)):
        raise TypeError("declared must be a list of artifact names, not a string")
    declared = frozenset(declared)
    if not all(type(name) is str for name in declared):
        raise TypeError("declared must be a list of artifact names")
    before, after = baseline.manifest, candidate.manifest
    system = before.system.keys() | after.system.keys()
    scoring = before.scoring.keys() | after.scoring.keys()
    if unknown := declared - system - scoring:
        raise ValueError(f"declared change is not an artifact: {_names(unknown)}")
    changed = before.changed(after)
    undeclared = changed - declared
    outputs_must_match = (declared & changed).isdisjoint(system)
    outputs_identical = before.outputs == after.outputs
    return Verdict(
        declared=tuple(sorted(declared)),
        changed=tuple(sorted(changed)),
        undeclared=tuple(sorted(undeclared)),
        outputs_must_match=outputs_must_match,
        outputs_identical=outputs_identical,
        comparable=not undeclared and (outputs_identical or not outputs_must_match),
    )


def hit_at_k(results: tuple[str, ...], relevant: list[str], k: int) -> int:
    """Return 1 when a relevant id is in the first k results, else 0."""
    return int(any(result in relevant for result in results[:k]))


def summarize(run: Run) -> Summary:
    """Score a run with Hit@k. A query that timed out has no score. A query
    that completed with no results scores 0."""
    labels, cutoff = run.scoring["labels"], run.scoring["evaluator"]["k"]
    scores = {
        output.query_id: (
            hit_at_k(output.results, labels[output.query_id], cutoff)
            if output.status == OK
            else None
        )
        for output in run.outputs
    }
    completed = [score for score in scores.values() if score is not None]
    hits = sum(completed)
    return Summary(
        metric=f"Hit@{cutoff}",
        cutoff=cutoff,
        attempted=len(scores),
        completed=len(completed),
        hits=hits,
        completed_mean=hits / len(completed) if completed else None,
        attempted_hit_rate=hits / len(scores),
        scores=scores,
    )


def paired_deltas(baseline: Summary, candidate: Summary) -> dict[str, int]:
    """Return candidate minus baseline for each query that completed in both."""
    if baseline.metric != candidate.metric:
        raise ValueError(
            f"cannot pair {baseline.metric} scores with {candidate.metric} scores"
        )
    return {
        query_id: candidate.scores[query_id] - score
        for query_id, score in baseline.scores.items()
        if score is not None and candidate.scores.get(query_id) is not None
    }


def save(run: Run, path: str | Path) -> None:
    """Write a run and its manifest as one JSON bundle."""
    bundle = {**asdict(run), "manifest": asdict(run.manifest)}
    Path(path).write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")


def load(path: str | Path) -> Run:
    """Read a bundle. Refuse it if any content no longer matches its manifest."""
    try:
        bundle = json.loads(Path(path).read_text())
    except ValueError as error:
        raise RecordError(f"not a run bundle: {error!r}") from error
    return parse(bundle)


def parse(bundle: dict[str, Any]) -> Run:
    """Turn bundle JSON into a Run, and check its content against its manifest.

    parse() refuses a bundle with a field that this module does not write,
    and a bundle without a field that this module writes.
    """
    try:
        fields = dict(_expect(dict, bundle))
        stored = Manifest(**fields.pop("manifest"))
        rows = _expect(list, fields.pop("outputs"))
        run = Run(outputs=tuple(_parse_row(row) for row in rows), **fields)
        current = run.manifest
        stale = stored.changed(current)
    except (AttributeError, KeyError, TypeError) as error:
        raise RecordError(f"not a run bundle: {error!r}") from error
    if stored.name != current.name:
        stale.add("name")
    if stored.outputs != current.outputs:
        stale.add("outputs")
    if stale:
        raise RecordError(
            f"{run.name}: content does not match its manifest: {_names(stale)}"
        )
    return run


def _parse_row(row: Any) -> Output:
    fields = dict(_expect(dict, row))
    results = tuple(_expect(list, fields.pop("results")))
    return Output(results=results, **fields)


def _expect(kind: type, value: Any) -> Any:
    if type(value) is not kind:
        raise TypeError(f"expected a JSON {kind.__name__}, not {type(value).__name__}")
    return value


def _not_json(artifacts: dict[Any, Any]) -> set[str]:
    """Name each artifact that JSON would not write and read back unchanged."""

    def unchanged(name: Any, value: Any) -> bool:
        try:
            text = json.dumps({name: value}, allow_nan=False)
            return json.loads(text) == {name: value}
        except (TypeError, ValueError):
            return False

    return {
        str(name) for name, value in artifacts.items() if not unchanged(name, value)
    }


def _is_id_list(value: Any) -> bool:
    return type(value) is list and all(type(item) is str for item in value)


def _names(names: Iterable[str]) -> str:
    return ", ".join(sorted(names))
