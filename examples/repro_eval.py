"""Run records for reproducible evaluation. Standard library only, Python 3.10+.

A run keeps three things: the artifacts that produced its outputs, the
artifacts that score them, and the outputs. An output can carry a stage
trace, which records what each pipeline stage returned for that query.
From those the module answers four questions before anyone reads a score:

    Run.manifest    what exactly went into this run?
    compare()       did anything change besides what the experiment declared?
    stage_diff()    at which stage did each query first differ?
    summarize()     how many queries does the score cover?

Copy this file into your project. It scores Hit@k only. Another metric needs
changes in hit_at_k(), in summarize(), and in the evaluator check in Run.
The trace contract names the stages and attributes of the demo pipeline.
Edit STAGES and ATTRIBUTES to match your pipeline.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

OK = "ok"
TIMEOUT = "timeout"
STATUSES = (OK, TIMEOUT)

# Python limits how deep a call can recurse, and the limit that a nested value
# hits depends on the version and on the caller. This fixed depth is far below
# every such limit, so one rule holds for Run, save(), and load().
MAX_DEPTH = 64

RETRIEVE = "retrieve"
RANK = "rank"
CUT = "cut"

IDS = "ids"
SCORES = "scores"
ELAPSED_MS = "elapsed_ms"
REQUEST_ID = "request_id"


class RecordError(ValueError):
    """A run is malformed, or a stored bundle no longer matches its manifest."""


def digest(value: Any) -> str:
    """Return the SHA-256 of a JSON-compatible value in a stable text form."""
    return hashlib.sha256(_stable_json(value).encode()).hexdigest()


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _is_id_list(value: Any) -> bool:
    return type(value) is list and all(type(item) is str for item in value)


def _is_number(value: Any) -> bool:
    return type(value) in (int, float)


def _is_number_list(value: Any) -> bool:
    return type(value) is list and all(_is_number(item) for item in value)


def _is_text(value: Any) -> bool:
    return type(value) is str


@dataclass(frozen=True)
class Attribute:
    """One attribute that a stage may record.

    holds says what shape the value has and what it means. compared is False
    only for a value that you do not expect a rerun of the same system to
    repeat. In that case, holds says why. accepts checks the shape of a value.
    """

    holds: str
    compared: bool
    accepts: Callable[[Any], bool]


# The trace contract. A trace uses these stage names, in this order, and only
# these attribute names. If you rename a stage or an attribute, or change
# "compared", every later comparison has another meaning. Review such an edit
# like a schema change.
STAGES = (RETRIEVE, RANK, CUT)
ATTRIBUTES = {
    IDS: Attribute(
        "A list of strings. The ids that the stage returned, best first.",
        True,
        _is_id_list,
    ),
    SCORES: Attribute(
        "A list of numbers. The scores that the stage recorded.",
        True,
        _is_number_list,
    ),
    ELAPSED_MS: Attribute(
        "A number. The time that the stage took, in milliseconds."
        " A rerun measures it again.",
        False,
        _is_number,
    ),
    REQUEST_ID: Attribute(
        "A string. The id of the request. Every execution assigns a new one.",
        False,
        _is_text,
    ),
}


@dataclass(frozen=True)
class Stage:
    """What one pipeline stage recorded for one query.

    name is one of STAGES and status is OK or TIMEOUT. attributes maps names
    from ATTRIBUTES to values. A value is what its Attribute accepts, or the
    marker that cap() leaves in place of a value over the size limit.

    A Stage keeps the dict that you pass to it. Treat a Stage as read-only.
    """

    name: str
    status: str
    attributes: dict[str, Any]

    def __post_init__(self) -> None:
        if type(self.name) is not str:
            raise RecordError(f"the name of a stage {_not_plain_str(self.name)}")
        if self.name not in STAGES:
            raise RecordError(
                f"stage {self.name!r} is not in the trace contract."
                f" STAGES has: {', '.join(STAGES)}"
            )
        if type(self.status) is not str:
            raise RecordError(f"{self.name}: status {_not_plain_str(self.status)}")
        if self.status not in STATUSES:
            raise RecordError(
                f"{self.name}: status must be one of {', '.join(STATUSES)},"
                f" not {self.status!r}"
            )
        if type(self.attributes) is not dict:
            raise RecordError(
                f"{self.name}: attributes must be a dict, not {_show(self.attributes)}"
            )
        for name in self.attributes:
            if type(name) is not str:
                raise RecordError(
                    f"{self.name}: the name of an attribute {_not_plain_str(name)}"
                )
        if unknown := self.attributes.keys() - ATTRIBUTES.keys():
            raise RecordError(
                f"{self.name}: attribute is not in the trace contract: {_names(unknown)}."
                f" ATTRIBUTES has: {', '.join(ATTRIBUTES)}"
            )
        unwritable = _not_json(self.attributes)
        for name, value in self.attributes.items():
            entry = ATTRIBUTES[name]
            # A tuple of ids or a float of another library has the right
            # shape only after JSON has read it back.
            if name in unwritable and (
                entry.accepts(value) or entry.accepts(_read_back(value))
            ):
                raise RecordError(
                    f"{self.name}: the value of {name} is not plain JSON data"
                )
            if name in unwritable or not (_is_marker(value) or entry.accepts(value)):
                raise RecordError(
                    f"{self.name}: the value of {name} does not fit the trace"
                    f" contract. {name} holds: {entry.holds}"
                )


@dataclass(frozen=True)
class Output:
    """What the system returned for one attempted query.

    status is OK or TIMEOUT. results holds the ranked ids, best first, and
    is empty for a query that timed out. trace holds one Stage for each stage
    that ran, or is empty when the run recorded no trace.

    A recorded trace must agree with the rest of the output. Its stages
    follow STAGES from the first stage, and only the last stage may time out.
    A completed query has every stage, and the ids of its last stage are its
    results.
    """

    query_id: str
    status: str
    results: tuple[str, ...]
    trace: tuple[Stage, ...] = ()

    def __post_init__(self) -> None:
        if problem := self._shape_problem():
            raise RecordError(f"malformed output: {problem}: {_show(self)}")
        if self.trace and (problem := self._trace_problem()):
            raise RecordError(f"{self.query_id}: {problem}")

    def _shape_problem(self) -> str | None:
        if type(self.query_id) is not str:
            return "query_id must be a plain str"
        if type(self.status) is not str:
            return "status must be a plain str"
        if self.status not in STATUSES:
            return f"status must be one of {', '.join(STATUSES)}"
        if type(self.results) is not tuple or any(
            type(result) is not str for result in self.results
        ):
            return "results must be a tuple of plain str"
        if _not_json({"ids": [self.query_id, *self.results]}):
            return "JSON would not read back the query id and the results unchanged"
        if self.status == TIMEOUT and self.results:
            return "a query that timed out has no results"
        if type(self.trace) is not tuple or any(
            type(stage) is not Stage for stage in self.trace
        ):
            return "trace must be a tuple of Stage"
        return None

    def _trace_problem(self) -> str | None:
        names = tuple(stage.name for stage in self.trace)
        last = self.trace[-1]
        if names != STAGES[: len(names)]:
            return f"a trace must follow the stage order {', '.join(STAGES)}"
        if any(stage.status != OK for stage in self.trace[:-1]):
            return "only the last stage of a trace may fail"
        if last.status != self.status:
            return f"the trace ends with {last.status}, the output with {self.status}"
        if self.status == TIMEOUT:
            return None
        if names != STAGES:
            return "a completed query needs a trace with every stage"
        if _value_digest(last.attributes.get(IDS)) != digest(list(self.results)):
            return f"the ids of the {last.name} stage are not the results"
        return None


@dataclass(frozen=True)
class Manifest:
    """The digests of one run: one for its name, one per artifact, grouped as
    the run groups them, two for its output rows, and a seal.

    outputs covers the rows as compared, which is the normalized form that
    normalize() returns. A rerun must reproduce that form. rows covers the
    rows as stored, with every attribute, so load() notices an edit to any
    attribute.

    seal covers every other entry of the manifest. An edit that removes an
    artifact together with its entry, or moves both to the other group,
    leaves every other digest valid. The seal then no longer matches.
    """

    name: str
    system: dict[str, str]
    scoring: dict[str, str]
    outputs: str
    rows: str
    seal: str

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

    Every artifact is plain JSON data that nests lists and dicts at most
    MAX_DEPTH deep, so a run reads back equal to what was saved.
    """

    name: str
    system: dict[str, Any]
    scoring: dict[str, Any]
    outputs: tuple[Output, ...]

    def __post_init__(self) -> None:
        def fail(problem: str) -> RecordError:
            return RecordError(f"{self.name}: {problem}")

        if type(self.name) is not str or _not_json({"name": self.name}):
            raise RecordError(
                "the name of a run must be a plain str that JSON reads back"
                f" unchanged: {_show(self.name)}"
            )
        if type(self.system) is not dict or type(self.scoring) is not dict:
            raise fail("system and scoring must each be a dict of artifacts")
        if type(self.outputs) is not tuple or any(
            type(output) is not Output for output in self.outputs
        ):
            raise fail("outputs must be a tuple of Output")
        artifacts = {**self.system, **self.scoring}
        if deep := {name for name in artifacts if _too_deep(artifacts[name])}:
            raise fail(
                f"artifact nests lists or dicts more than {MAX_DEPTH} deep:"
                f" {_names(deep)}"
            )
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
        """Hash the current content. A Run does not store its manifest."""
        entries = {
            "name": digest(self.name),
            "system": {name: digest(self.system[name]) for name in sorted(self.system)},
            "scoring": {
                name: digest(self.scoring[name]) for name in sorted(self.scoring)
            },
            "outputs": digest({out.query_id: normalize(out) for out in self.outputs}),
            "rows": digest([asdict(output) for output in self.outputs]),
        }
        return Manifest(**entries, seal=digest(entries))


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
class Divergence:
    """The first stage where one query differs between two runs.

    id_overlap holds two counts of the ids at that stage. The first count is
    the ids that both runs have, and the second is the ids that either run
    has. The first divided by the second is the Jaccard overlap. Both counts
    are 0 when both stages completed and returned no ids.

    id_overlap is None when the ids of either run are not known at that
    stage. A stage that failed and a value that cap() replaced are unknown,
    not empty.
    """

    stage: str
    id_overlap: tuple[int, int] | None


@dataclass(frozen=True)
class StageDiff:
    """Where two runs differ, query by query.

    identical  queries with a trace in both runs and no difference
    diverged   the first stage that differs, for each query that has one
    untraced   queries without a trace in at least one run
    unpaired   queries that only one run has
    """

    identical: tuple[str, ...]
    diverged: dict[str, Divergence]
    untraced: tuple[str, ...]
    unpaired: tuple[str, ...]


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


def normalize(output: Output) -> dict[str, Any]:
    """Return the part of an output that a rerun must reproduce.

    The normalized form leaves out the attributes that the contract does not
    compare, and it gives each compared value as its digest. The marker that
    cap() leaves in place of a value therefore normalizes like that value.
    """
    return {
        "status": output.status,
        "results": list(output.results),
        "trace": [_normalize_stage(stage) for stage in output.trace],
    }


def _normalize_stage(stage: Stage) -> dict[str, Any]:
    return {
        "name": stage.name,
        "status": stage.status,
        "attributes": {
            name: _value_digest(value)
            for name, value in stage.attributes.items()
            if ATTRIBUTES[name].compared
        },
    }


def compare(baseline: Run, candidate: Run, declared: Iterable[str]) -> Verdict:
    """Check that only the declared artifacts changed between two runs.

    Outputs may differ only when a declared system artifact changed. A rescore
    changes only scoring artifacts and a rerun changes nothing, so both must
    keep the outputs identical. The function compares the outputs in their
    normalized form, which includes each stage of a recorded trace.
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


def stage_diff(baseline: Run, candidate: Run) -> StageDiff:
    """Find the first stage where each query differs between two runs.

    The function matches queries by id, not by position, and it compares
    stages in their normalized form. An attribute that the contract does not
    compare is therefore never a difference.
    """
    others = {output.query_id: output for output in candidate.outputs}
    identical, diverged, untraced, unpaired = [], {}, [], []
    for output in baseline.outputs:
        other = others.pop(output.query_id, None)
        if other is None:
            unpaired.append(output.query_id)
        elif not (output.trace and other.trace):
            untraced.append(output.query_id)
        elif pair := _first_difference(output.trace, other.trace):
            diverged[output.query_id] = Divergence(pair[0].name, _id_overlap(*pair))
        else:
            identical.append(output.query_id)
    return StageDiff(
        identical=tuple(identical),
        diverged=diverged,
        untraced=tuple(untraced),
        unpaired=(*unpaired, *others),
    )


def _first_difference(
    before: tuple[Stage, ...], after: tuple[Stage, ...]
) -> tuple[Stage, Stage] | None:
    # Two valid traces of different lengths differ at a stage that both have,
    # because the shorter trace ends with a stage that failed.
    for pair in zip(before, after):
        if _normalize_stage(pair[0]) != _normalize_stage(pair[1]):
            return pair
    return None


def _id_overlap(before: Stage, after: Stage) -> tuple[int, int] | None:
    ids = [stage.attributes.get(IDS) for stage in (before, after)]
    if before.status != OK or after.status != OK:
        return None
    if not all(_is_id_list(value) for value in ids):
        return None
    return len(set(ids[0]) & set(ids[1])), len(set(ids[0]) | set(ids[1]))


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


def cap(run: Run, max_bytes: int) -> Run:
    """Return a copy of a run with a marker in place of each large trace value.

    The size of a value is the length in bytes of the JSON text that digest()
    hashes. cap() replaces a value over max_bytes, under the same name, with
    a marker that keeps the size and the digest of the value. It replaces a
    whole value or no part of it, because nothing marks a shortened list as
    incomplete. Read a marker as "not kept", never as an empty value. The
    digest in the marker still shows whether two runs had the same value.

    A value that is no larger than its marker stays, so a cap never makes
    the JSON text of a value longer. cap() returns the run itself when it has
    nothing to replace. Cap the copy that you store or send, and keep the
    full trace where you can.
    """
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a whole number, 0 or more")

    def capped(value: Any) -> Any:
        size = len(_stable_json(value).encode())
        if _is_marker(value) or size <= max_bytes:
            return value
        marker = {
            "truncated": True,
            "size_bytes": size,
            "max_bytes": max_bytes,
            "sha256": digest(value),
        }
        return marker if len(_stable_json(marker).encode()) < size else value

    def capped_stage(stage: Stage) -> Stage:
        attributes = {name: capped(value) for name, value in stage.attributes.items()}
        return replace(stage, attributes=attributes)

    outputs = tuple(
        replace(output, trace=tuple(capped_stage(stage) for stage in output.trace))
        for output in run.outputs
    )
    return run if outputs == run.outputs else replace(run, outputs=outputs)


def save(run: Run, path: str | Path) -> None:
    """Write a run and its manifest as one JSON bundle."""
    bundle = {**asdict(run), "manifest": asdict(run.manifest)}
    Path(path).write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")


def load(path: str | Path) -> Run:
    """Read a bundle. Refuse it if any content no longer matches its manifest."""
    try:
        bundle = json.loads(Path(path).read_text(), object_pairs_hook=_no_repeats)
    except (ValueError, RecursionError) as error:
        raise RecordError(f"not a run bundle: {error!r}") from error
    return parse(bundle)


def parse(bundle: dict[str, Any]) -> Run:
    """Turn bundle JSON into a Run, and check its content against its manifest.

    parse() refuses a bundle with a field that this module does not write,
    and a bundle without a field that this module writes.
    """
    # An artifact sits two levels inside a bundle. No other part of a bundle
    # that save() writes nests deeper than an artifact can.
    if _too_deep(bundle, MAX_DEPTH + 2):
        raise RecordError(
            f"not a run bundle: it nests lists or objects more than"
            f" {MAX_DEPTH + 2} deep"
        )
    try:
        fields = dict(_expect(dict, bundle))
        stored = Manifest(**fields.pop("manifest"))
        rows = _expect(list, fields.pop("outputs"))
        run = Run(outputs=tuple(_parse_row(row) for row in rows), **fields)
        current = run.manifest
        stale = stored.changed(current)
    except (AttributeError, KeyError, TypeError) as error:
        raise RecordError(f"not a run bundle: {_show(error)}") from error
    if stored.name != current.name:
        stale.add("name")
    if (stored.outputs, stored.rows) != (current.outputs, current.rows):
        stale.add("outputs")
    if not stale and stored.seal != current.seal:
        stale.add("seal")
    if stale:
        raise RecordError(
            f"{run.name}: content does not match its manifest: {_names(stale)}"
        )
    return run


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object. json.loads() keeps the last of two equal names
    and raises no error, so a file can hold a value that no check reads."""
    names = Counter(name for name, _ in pairs)
    if repeated := {name for name, count in names.items() if count > 1}:
        raise ValueError(f"a name occurs twice in one object: {_names(repeated)}")
    return dict(pairs)


def _parse_row(row: Any) -> Output:
    fields = dict(_expect(dict, row))
    results = tuple(_expect(list, fields.pop("results")))
    stages = _expect(list, fields.pop("trace"))
    query = _label(fields.get("query_id"))
    try:
        trace = tuple(Stage(**_expect(dict, stage)) for stage in stages)
    except RecordError as error:
        raise RecordError(f"{query}: {error}") from error
    except TypeError as error:
        raise RecordError(f"{query}: not a stage: {error}") from error
    return Output(results=results, trace=trace, **fields)


def _expect(kind: type, value: Any) -> Any:
    if type(value) is not kind:
        raise TypeError(f"expected a JSON {kind.__name__}, not {type(value).__name__}")
    return value


def _is_marker(value: Any) -> bool:
    """Say whether a value is a marker that cap() wrote in place of a value."""
    return (
        type(value) is dict
        and value.keys() == {"truncated", "size_bytes", "max_bytes", "sha256"}
        and value["truncated"] is True
        and type(value["size_bytes"]) is int
        and type(value["max_bytes"]) is int
        and 0 <= value["max_bytes"] < value["size_bytes"]
        and type(value["sha256"]) is str
        and len(value["sha256"]) == 64
        and set(value["sha256"]) <= set("0123456789abcdef")
        and len(_stable_json(value).encode()) < value["size_bytes"]
    )


def _value_digest(value: Any) -> str:
    return value["sha256"] if _is_marker(value) else digest(value)


def _not_json(artifacts: dict[Any, Any]) -> set[str]:
    """Name each artifact that JSON would not write and read back unchanged."""

    def unchanged(name: Any, value: Any) -> bool:
        try:
            text = json.dumps({name: value}, allow_nan=False)
            return _same(json.loads(text), {name: value})
        except (TypeError, ValueError, RecursionError):
            return False

    return {
        _label(name) for name, value in artifacts.items() if not unchanged(name, value)
    }


def _too_deep(value: Any, limit: int = MAX_DEPTH) -> bool:
    """Say whether a value nests lists and dicts more than limit deep.

    The loop does not recurse, and it stops at the limit. Each level holds
    a list or a dict only once, even when the value has it in many places.
    A list that contains itself therefore ends the loop, and the work does
    not grow with each level.
    """
    level = [value]
    for _ in range(limit + 1):
        nested = {id(item): item for item in level if type(item) in (dict, list)}
        if not nested:
            return False
        level = [
            item
            for outer in nested.values()
            for item in (outer.values() if type(outer) is dict else outer)
        ]
    return True


def _same(read: Any, written: Any) -> bool:
    """Say whether JSON read a value back with the same type at every level.

    A defaultdict equals the dict that JSON reads back, and a subclass of str
    equals the plain string. JSON reads neither value back unchanged. JSON
    keeps the length of a list, so the function does not compare lengths.
    """
    if type(read) is not type(written):
        return False
    if type(read) is dict:
        return read.keys() == written.keys() and all(
            type(key) is str and _same(read[key], written[key]) for key in written
        )
    if type(read) is list:
        return all(map(_same, read, written))
    return read == written


def _names(names: Iterable[Any]) -> str:
    return ", ".join(sorted(_label(name) for name in names))


def _label(name: Any) -> str:
    """Give a name for an error message. A name that is not a plain str is
    shown with its quotes or its type, because it can print like a plain one."""
    return name if type(name) is str else _show(name)


def _show(value: Any) -> str:
    """Give the repr of a value for an error message.

    Python cannot write the repr of a number of more than 4,300 digits, and
    the repr of a value that nests very deep runs out of stack. Neither
    failure may replace the error that the message belongs to.
    """
    try:
        return repr(value)
    except (ValueError, RecursionError):
        return f"a value of type {type(value).__name__}"


def _not_plain_str(value: Any) -> str:
    return f"must be a plain str, not {type(value).__name__}: {_show(value)}"


def _read_back(value: Any) -> Any:
    """Return a value as JSON reads it back, or None if JSON cannot write it."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        return None
