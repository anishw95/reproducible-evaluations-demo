"""Five evaluation runs on a fictional fixture, each compared with a baseline.

    python3 examples/evaluation_runs.py

Writes five run bundles and report.json under results/evaluation/, then
prints the report. The fixture is authored to show the mechanics. Its
numbers are not evidence that any ranking technique works.
"""

import json
import platform
from dataclasses import asdict, replace
from pathlib import Path

from repro_eval import (
    ATTRIBUTES,
    CUT,
    ELAPSED_MS,
    IDS,
    OK,
    RANK,
    REQUEST_ID,
    RETRIEVE,
    SCORES,
    STAGES,
    TIMEOUT,
    Output,
    RecordError,
    Run,
    Stage,
    compare,
    digest,
    load,
    normalize,
    paired_deltas,
    parse,
    save,
    stage_diff,
    summarize,
)

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "evaluation"
QUERY_IDS = [f"q{i:02}" for i in range(20)]
CATALOG = [f"b{i:02}" for i in range(30)]

# The authored ranker puts the relevant entry first for the first
# "relevant_first" queries and second for the rest.
RANKING_V1 = {"version": "v1", "relevant_first": 10}
RANKING_V2 = {"version": "v2", "relevant_first": 15}
KEPT = 3
TIMEOUT_MS = 500

ROW = "{:<16}{:<13}{:<11}{:<22}{}"
LEGEND = "{:<25}= {}"


def retrieve(i, corpus_revision):
    """Return five candidates and their scores, with the relevant entry second.

    In corpus revision 2, the queries q02, q07, q12, and q17 get a different
    fifth candidate.
    """
    fifth = i + 5 if corpus_revision == 2 and i % 5 == 2 else i + 4
    entries = (i + 1, i, i + 2, i + 3, fifth)
    return [CATALOG[entry] for entry in entries], [0.9, 0.8, 0.7, 0.6, 0.5]


def rank(i, ids, scores, ranking):
    """Move the relevant entry to the top for the first "relevant_first" queries."""
    if i >= ranking["relevant_first"]:
        return list(ids), list(scores)
    return [ids[1], ids[0], *ids[2:]], [0.95, scores[0], *scores[2:]]


def fixture_output(name, i, ranking, corpus_revision, delay_ms, times_out):
    """Run one query through the authored stages and record each of them."""
    query_id = QUERY_IDS[i]

    def stage(stage_name, elapsed_ms, ids=None, scores=None):
        attributes = {REQUEST_ID: f"{name}-{query_id}", ELAPSED_MS: elapsed_ms}
        if ids is None:
            return Stage(stage_name, TIMEOUT, attributes)
        return Stage(stage_name, OK, {**attributes, IDS: ids, SCORES: scores})

    candidates = retrieve(i, corpus_revision)
    retrieved = stage(RETRIEVE, 12 + delay_ms, *candidates)
    if times_out:
        return Output(query_id, TIMEOUT, (), (retrieved, stage(RANK, TIMEOUT_MS)))
    ids, scores = rank(i, *candidates, ranking)
    ranked = stage(RANK, 30 + delay_ms, ids, scores)
    cut = stage(CUT, 1 + delay_ms, ids[:KEPT], scores[:KEPT])
    return Output(query_id, OK, tuple(ids[:KEPT]), (retrieved, ranked, cut))


def fixture_run(name, ranking=RANKING_V1, corpus_revision=1, timeouts=(), delay_ms=0):
    """Build one authored run.

    "timeouts" lists the queries whose rank stage times out. No clock runs.
    The fixture adds "delay_ms" to every authored timing, so that each
    execution records its own elapsed_ms.
    """
    corpus = [{"id": entry, "revision": corpus_revision} for entry in CATALOG]
    system = {
        "queries": {q: f"find catalog entry {i}" for i, q in enumerate(QUERY_IDS)},
        "corpus": corpus,
        "index": {"built_from": digest(corpus), "entries": len(corpus)},
        "ranking": ranking,
        "retrieval": {"candidates": 5, "kept": KEPT},
        "execution": {"timeout_ms": TIMEOUT_MS},
        "code": {
            path.name: digest(path.read_text())
            for path in (HERE / "repro_eval.py", HERE / "evaluation_runs.py")
        },
        "environment": {"python": platform.python_version()},
    }
    scoring = {
        "labels": {q: [CATALOG[i]] for i, q in enumerate(QUERY_IDS)},
        "evaluator": {"metric": "hit", "k": 1},
    }
    outputs = tuple(
        fixture_output(name, i, ranking, corpus_revision, delay_ms, q in timeouts)
        for i, q in enumerate(QUERY_IDS)
    )
    return Run(name, system, scoring, outputs)


def build_cases():
    """Return the baseline and (run, description, declared change) per candidate."""
    baseline = fixture_run("baseline")
    hit_at_3 = {**baseline.scoring, "evaluator": {"metric": "hit", "k": 3}}
    return baseline, [
        (
            fixture_run("ranking-change", ranking=RANKING_V2, delay_ms=1),
            "ranking v2",
            ["ranking"],
        ),
        (
            fixture_run(
                "confounded", ranking=RANKING_V2, corpus_revision=2, delay_ms=2
            ),
            "ranking v2 and corpus revision 2",
            ["ranking"],
        ),
        (
            replace(baseline, name="rescore", scoring=hit_at_3),
            "baseline outputs scored with Hit@3",
            ["evaluator"],
        ),
        (
            fixture_run("partial", timeouts=["q19"], delay_ms=3),
            "baseline rerun with a timeout on q19",
            [],
        ),
    ]


def describe_delta(verdict, baseline, candidate):
    """Report a per-query delta only when it measures a system change."""
    if not verdict.comparable:
        return {"withheld": "comparison rejected"}
    if verdict.outputs_must_match:
        return {"withheld": "outputs are identical, so the system did not change"}
    deltas = paired_deltas(baseline, candidate)
    return {
        "pairs": len(deltas),
        "mean": sum(deltas.values()) / len(deltas),
        "up": [q for q, delta in deltas.items() if delta > 0],
        "same": sum(delta == 0 for delta in deltas.values()),
        "down": [q for q, delta in deltas.items() if delta < 0],
    }


def describe_stages(baseline, candidate):
    """Report how many rows differ, and the first stage where each one does."""
    rows = {output.query_id: output for output in candidate.outputs}
    pairs = [(output, rows[output.query_id]) for output in baseline.outputs]
    return {
        "rows_that_differ": {
            "as_stored": sum(
                digest(asdict(before)) != digest(asdict(after))
                for before, after in pairs
            ),
            "as_compared": sum(
                normalize(before) != normalize(after) for before, after in pairs
            ),
        },
        **asdict(stage_diff(baseline, candidate)),
    }


def tamper_check(path):
    """Edit one label in a copy of a stored bundle, then try to load the copy."""
    bundle = json.loads(path.read_text())
    bundle["scoring"]["labels"]["q19"] = ["b00"]
    try:
        parse(bundle)
    except RecordError as error:
        return {"bundle": path.name, "edit": "one label", "refused": str(error)}
    raise RuntimeError("an edited bundle loaded without an error")


def store(run):
    """Save a run, then read it back so the report uses only what was stored."""
    path = OUT / f"{run.name}.json"
    save(run, path)
    return load(path)


def describe_run(run, description):
    timeouts = {
        output.query_id: output.trace[-1].name
        for output in run.outputs
        if output.status == TIMEOUT
    }
    return {"description": description, **asdict(summarize(run)), "timeouts": timeouts}


def build_report():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline, candidates = build_cases()
    baseline = store(baseline)
    baseline_summary = summarize(baseline)
    runs = {baseline.name: describe_run(baseline, "reference run")}
    comparisons = {}
    for candidate, description, declared in candidates:
        run = store(candidate)
        verdict = compare(baseline, run, declared)
        runs[run.name] = describe_run(run, description)
        comparisons[run.name] = {
            **asdict(verdict),
            "per_query_delta": describe_delta(
                verdict, baseline_summary, summarize(run)
            ),
            "stage_diff": describe_stages(baseline, run),
        }
    return {
        "fixture": {
            "description": "fictional fixture",
            "queries": len(QUERY_IDS),
            "catalog_entries": len(CATALOG),
        },
        "baseline": baseline.name,
        "runs": runs,
        "comparisons": comparisons,
        "tamper_check": tamper_check(OUT / f"{baseline.name}.json"),
    }


def render(report):
    fixture, runs = report["fixture"], report["runs"]
    not_compared = [name for name, entry in ATTRIBUTES.items() if not entry.compared]
    lines = [
        f"Evaluation report ({fixture['description']}: {fixture['queries']} queries,"
        f" {fixture['catalog_entries']} catalog entries)",
        "",
        ROW.format(
            "run",
            "metric",
            "completed",
            "completed-query mean",
            "attempted-query hit rate",
        ),
    ]
    for name, run in runs.items():
        lines.append(
            ROW.format(
                name,
                f"{run['metric']} (k={run['cutoff']})",
                f"{run['completed']} / {run['attempted']}",
                f"{run['completed_mean']:.6f} ({run['hits']}/{run['completed']})",
                f"{run['attempted_hit_rate']:.6f} ({run['hits']}/{run['attempted']})",
            )
        )
    lines += [
        "",
        LEGEND.format("completed-query mean", "hits / completed queries"),
        LEGEND.format(
            "attempted-query hit rate",
            "hits / attempted queries (success-and-hit)",
        ),
        LEGEND.format(
            "rows as compared",
            f"per-query output rows without {' and '.join(not_compared)}",
        ),
        LEGEND.format(
            "id overlap (n/m)",
            "n ids in both runs, of m ids in either run, at that stage",
        ),
    ]

    def field(label, value):
        lines.append(f"  {label + ':':<20}{value}")

    def listed(names):
        return ", ".join(names) or "none"

    def overlap(divergence):
        if divergence["id_overlap"] is None:
            return "unknown"
        return "{}/{}".format(*divergence["id_overlap"])

    for number, (name, run) in enumerate(runs.items(), 1):
        lines += ["", f"[{number}/{len(runs)}] {name}: {run['description']}"]
        if name == report["baseline"]:
            field("verdict", "reference; every other run is compared with it")
            continue
        comparison = report["comparisons"][name]
        field("verdict", "comparable" if comparison["comparable"] else "rejected")
        field("declared change", listed(comparison["declared"]))
        field("changed artifacts", listed(comparison["changed"]))
        field("undeclared changes", listed(comparison["undeclared"]))
        if comparison["outputs_identical"]:
            field("outputs", "identical to baseline")
        elif comparison["outputs_must_match"]:
            field(
                "outputs", "changed (not allowed: no declared system artifact changed)"
            )
        else:
            field("outputs", "changed (allowed: a declared system artifact changed)")
        timeouts = [f"{q} at {stage}" for q, stage in run["timeouts"].items()]
        field(
            "coverage",
            f"{run['completed']} / {run['attempted']} completed;"
            f" timeouts: {listed(timeouts)}",
        )
        delta = comparison["per_query_delta"]
        if "withheld" in delta:
            field("per-query delta", f"withheld ({delta['withheld']})")
        else:
            field(
                "per-query delta",
                f"mean {delta['mean']:+.6f} over {delta['pairs']} pairs;"
                f" up {len(delta['up'])}, same {delta['same']},"
                f" down {len(delta['down'])}",
            )
            field("moved up", listed(delta["up"]))
            field("moved down", listed(delta["down"]))
        stages = comparison["stage_diff"]
        differ, diverged = stages["rows_that_differ"], stages["diverged"]
        attempted = run["attempted"]
        field(
            "rows that differ",
            f"{differ['as_stored']} of {attempted} as stored,"
            f" {differ['as_compared']} of {attempted} as compared",
        )
        first = {
            stage: [q for q, found in diverged.items() if found["stage"] == stage]
            for stage in STAGES
        }
        traced = len(stages["identical"]) + len(diverged)
        field(
            "first divergence",
            ", ".join(f"{stage} {len(queries)}" for stage, queries in first.items())
            + f" ({traced} of {attempted} queries traced)",
        )
        for stage, queries in first.items():
            if queries:
                field(
                    f"first at {stage}",
                    ", ".join(f"{q} ({overlap(diverged[q])})" for q in queries),
                )
    check = report["tamper_check"]
    lines += [
        "",
        f"Tamper check: {check['edit']} edited in a copy of {check['bundle']}",
    ]
    field("refused on load", check["refused"])
    return "\n".join(lines)


def main():
    report = build_report()
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(render(report))
    print()
    print(
        f"Wrote {len(report['runs'])} run bundles and report.json"
        " to results/evaluation/"
    )


if __name__ == "__main__":
    main()
