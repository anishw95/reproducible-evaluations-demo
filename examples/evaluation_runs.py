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

from repro_eval import OK, TIMEOUT, Output, RecordError, Run
from repro_eval import compare, digest, load, paired_deltas, parse, save, summarize

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "evaluation"
QUERY_IDS = [f"q{i:02}" for i in range(20)]
CATALOG = [f"b{i:02}" for i in range(30)]

# The authored ranker puts the relevant entry first for the first
# "relevant_first" queries and second for the rest.
RANKING_V1 = {"version": "v1", "relevant_first": 10}
RANKING_V2 = {"version": "v2", "relevant_first": 15}

ROW = "{:<16}{:<13}{:<11}{:<22}{}"


def fixture_run(name, ranking=RANKING_V1, corpus_revision=1, timeouts=()):
    """Build one authored run. "timeouts" injects a failure for those queries."""
    corpus = [{"id": entry, "revision": corpus_revision} for entry in CATALOG]
    system = {
        "queries": {q: f"find catalog entry {i}" for i, q in enumerate(QUERY_IDS)},
        "corpus": corpus,
        "index": {"built_from": digest(corpus), "entries": len(corpus)},
        "ranking": ranking,
        "retrieval": {"depth": 3},
        "execution": {"timeout_ms": 500},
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
    outputs = []
    for i, query_id in enumerate(QUERY_IDS):
        relevant, other, another = CATALOG[i], CATALOG[i + 1], CATALOG[i + 2]
        if query_id in timeouts:
            outputs.append(Output(query_id, TIMEOUT, ()))
        elif i < ranking["relevant_first"]:
            outputs.append(Output(query_id, OK, (relevant, other, another)))
        else:
            outputs.append(Output(query_id, OK, (other, relevant, another)))
    return Run(name, system, scoring, tuple(outputs))


def build_cases():
    """Return the baseline and (run, description, declared change) per candidate."""
    baseline = fixture_run("baseline")
    hit_at_3 = {**baseline.scoring, "evaluator": {"metric": "hit", "k": 3}}
    return baseline, [
        (
            fixture_run("ranking-change", ranking=RANKING_V2),
            "ranking v2",
            ["ranking"],
        ),
        (
            fixture_run("confounded", ranking=RANKING_V2, corpus_revision=2),
            "ranking v2 and corpus revision 2",
            ["ranking"],
        ),
        (
            replace(baseline, name="rescore", scoring=hit_at_3),
            "baseline outputs scored with Hit@3",
            ["evaluator"],
        ),
        (
            fixture_run("partial", timeouts=["q19"]),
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


def build_report():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline, candidates = build_cases()
    baseline = store(baseline)
    baseline_summary = summarize(baseline)
    runs = {baseline.name: {"description": "reference run", **asdict(baseline_summary)}}
    comparisons = {}
    for candidate, description, declared in candidates:
        run = store(candidate)
        summary = summarize(run)
        verdict = compare(baseline, run, declared)
        runs[run.name] = {"description": description, **asdict(summary)}
        comparisons[run.name] = {
            **asdict(verdict),
            "per_query_delta": describe_delta(verdict, baseline_summary, summary),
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
        "completed-query mean     = hits / completed queries",
        "attempted-query hit rate = hits / attempted queries (success-and-hit)",
    ]

    def field(label, value):
        lines.append(f"  {label + ':':<20}{value}")

    def listed(names):
        return ", ".join(names) or "none"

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
        timeouts = [q for q, score in run["scores"].items() if score is None]
        field(
            "coverage",
            f"{run['completed']} / {run['attempted']} completed;"
            f" timeouts: {listed(timeouts)}",
        )
        delta = comparison["per_query_delta"]
        if "withheld" in delta:
            field("per-query delta", f"withheld ({delta['withheld']})")
            continue
        field(
            "per-query delta",
            f"mean {delta['mean']:+.6f} over {delta['pairs']} pairs;"
            f" up {len(delta['up'])}, same {delta['same']}, down {len(delta['down'])}",
        )
        field("moved up", listed(delta["up"]))
        field("moved down", listed(delta["down"]))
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
