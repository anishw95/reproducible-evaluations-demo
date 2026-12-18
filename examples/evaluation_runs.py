"""Content-verified evaluation comparison; fictional data; Python 3.10+.

Run without -O:

    python3 examples/evaluation_runs.py

Writes five run bundles and report.json under results/evaluation/ and
prints a summary of all five cases.
"""

import hashlib
import json
import platform
from pathlib import Path

HERE = Path(__file__).resolve()
OUT = HERE.parent.parent / "results" / "evaluation"

# (run name, comparison key in the report, description)
CASES = (
    ("baseline", None, "reference run"),
    ("ranking-change", "ranking", "ranking v2"),
    ("confounded", "confounded", "ranking v2 and corpus revision 2"),
    ("rescore", "evaluator", "baseline outputs scored with hit_at_3"),
    ("partial", "partial", "baseline with a timeout on q19"),
)
LEGEND = (
    "completed-query mean     = hits / completed queries (successful_only_mean)\n"
    "attempted-query hit rate = hits / attempted queries (success_and_hit_fraction)"
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def make_run(
    name, ranking="v1", corpus_revision=1, evaluator="hit_at_1", timeout=False
):
    if ranking not in ("v1", "v2"):
        raise ValueError("unknown ranking")
    if evaluator not in ("hit_at_1", "hit_at_3"):
        raise ValueError("unknown evaluator")
    artifacts = dict(
        queries=[
            dict(
                id=f"q{i:02}",
                text=f"Find catalog item {i}",
                slice="even" if i % 2 == 0 else "odd",
            )
            for i in range(20)
        ],
        labels={f"q{i:02}": [f"b{i:02}"] for i in range(20)},
        corpus=[dict(id=f"b{i:02}", revision=corpus_revision) for i in range(30)],
        ranking=ranking,
        evaluator=evaluator,
        rubric="binary-target-v1",
        preprocessing="identity-v1",
        retrieval=dict(k=3, algorithm="authored-fixture-v1"),
        code=HERE.read_text(),
        environment=dict(python=platform.python_version()),
        randomness="none; deterministic fixture",
        execution=dict(timeout_query="q19" if timeout else None),
    )
    # This teaching index is the retained corpus itself.
    artifacts["index"] = artifacts["corpus"]
    rows = []
    for i, q in enumerate(artifacts["queries"]):
        target = f"b{i:02}"
        other = f"b{(i+1)%20:02}"
        first = i < 10 if ranking == "v1" else i < 15
        ranked = [target, other] if first else [other, target]
        rows.append(
            dict(
                query_id=q["id"],
                status="timeout" if timeout and i == 19 else "ok",
                output=[] if timeout and i == 19 else ranked,
            )
        )
    return dict(
        name=name,
        artifacts=artifacts,
        manifest={k: digest(v) for k, v in artifacts.items()},
        rows=rows,
        output_hash=digest(rows),
    )


def verify(run):
    if run["output_hash"] != digest(run["rows"]):
        raise ValueError("output hash mismatch")
    if run["artifacts"]["ranking"] not in ("v1", "v2"):
        raise ValueError("unknown ranking")
    if run["artifacts"]["evaluator"] not in ("hit_at_1", "hit_at_3"):
        raise ValueError("unknown evaluator")
    if set(run["manifest"]) != set(run["artifacts"]):
        raise ValueError("manifest keys differ")
    for k, v in run["artifacts"].items():
        if run["manifest"][k] != digest(v):
            raise ValueError(f"artifact hash mismatch: {k}")
    ids = [q["id"] for q in run["artifacts"]["queries"]]
    if len(ids) != len(set(ids)) or sorted(ids) != sorted(
        r["query_id"] for r in run["rows"]
    ):
        raise ValueError("rows do not cover declared queries exactly once")
    if any(r["status"] not in ("ok", "timeout") for r in run["rows"]):
        raise ValueError("unknown status")


def compare(left, right, allowed):
    verify(left)
    verify(right)
    if set(left["manifest"]) != set(right["manifest"]):
        raise ValueError("incompatible manifest shape")
    changed = {
        k for k in left["manifest"] if left["manifest"][k] != right["manifest"][k]
    }
    unexpected = changed - set(allowed)
    outputs_identical = left["output_hash"] == right["output_hash"]
    if set(allowed) == {"evaluator"} and not outputs_identical:
        unexpected.add("outputs")
    return dict(
        comparable=not unexpected,
        allowed=sorted(allowed),
        changed=sorted(changed),
        unexpected=sorted(unexpected),
        outputs_identical=outputs_identical,
    )


def summarize(run):
    verify(run)
    a = run["artifacts"]
    k = 1 if a["evaluator"] == "hit_at_1" else 3
    rows = []
    for r in run["rows"]:
        score = (
            None
            if r["status"] != "ok"
            else int(bool(set(r["output"][:k]) & set(a["labels"][r["query_id"]])))
        )
        rows.append(dict(query_id=r["query_id"], status=r["status"], score=score))
    scored = [r["score"] for r in rows if r["score"] is not None]
    return dict(
        evaluator=a["evaluator"],
        cutoff=k,
        total=len(rows),
        successful=len(scored),
        timeouts=len(rows) - len(scored),
        successful_only_mean=sum(scored) / len(scored) if scored else None,
        success_and_hit_fraction=sum(scored) / len(rows) if rows else None,
        rows=rows,
    )


def render(report):
    fixture = report["fixture"]
    sizes = (
        f"{fixture['queries']} queries, {fixture['catalog_entries']} catalog entries"
    )
    lines = [f"Evaluation report ({fixture['description']}: {sizes})", LEGEND]

    def field(label, value):
        lines.append(f"  {label + ':':<26}{value}")

    for number, (name, check, description) in enumerate(CASES, 1):
        s = report["summaries"][name]
        hits = sum(r["score"] or 0 for r in s["rows"])
        timeouts = [r["query_id"] for r in s["rows"] if r["status"] == "timeout"]
        lines += ["", f"[{number}/{len(CASES)}] {name}: {description}"]
        field("metric and cutoff", f"Hit@{s['cutoff']} (k={s['cutoff']})")
        field(
            "completed / total",
            f"{s['successful']} / {s['total']};"
            f" timeouts: {', '.join(timeouts) or 'none'}",
        )
        field(
            "completed-query mean",
            f"{s['successful_only_mean']:.6f} ({hits}/{s['successful']})",
        )
        field(
            "attempted-query hit rate",
            f"{s['success_and_hit_fraction']:.6f} ({hits}/{s['total']})",
        )
        if check is None:
            field("comparison", "reference; later runs compare against it")
            field("paired ranking delta", "not applicable; reference run")
            continue
        c = report["comparisons"][check]
        verdict = "comparable" if c["comparable"] else "rejected"
        declared = ", ".join(c["allowed"])
        field("comparison vs baseline", f"{verdict}; declared change: {declared}")
        field("changed artifacts", ", ".join(c["changed"]) or "none")
        field("unexpected changes", ", ".join(c["unexpected"]) or "none")
        outputs = "identical" if c["outputs_identical"] else "changed"
        field("outputs vs baseline", outputs)
        if not c["comparable"]:
            field("paired ranking delta", "not reported; comparison rejected")
        elif check != "ranking":
            field("paired ranking delta", "not reported; not a ranking comparison")
        else:
            deltas = report["paired_ranking_deltas"]
            improved = [d["query_id"] for d in deltas if d["delta"] > 0]
            regressed = [d["query_id"] for d in deltas if d["delta"] < 0]
            unchanged = len(deltas) - len(improved) - len(regressed)
            mean = sum(d["delta"] for d in deltas) / len(deltas)
            field(
                "paired ranking delta",
                f"mean {mean:+.6f}; improved {len(improved)};"
                f" unchanged {unchanged}; regressed {len(regressed)}",
            )
            field("improved queries", ", ".join(improved) or "none")
    return "\n".join(lines)


def main():
    if not __debug__:
        raise SystemExit("Run without -O: the self-checks below use assert.")
    OUT.mkdir(parents=True, exist_ok=True)
    base = make_run("baseline")
    changed = make_run("ranking-change", ranking="v2")
    confounded = make_run("confounded", ranking="v2", corpus_revision=2)
    rescore = make_run("rescore", evaluator="hit_at_3")
    assert base["rows"] == rescore["rows"]  # Fixed outputs, different metric.
    partial = make_run("partial", timeout=True)
    runs = [base, changed, confounded, rescore, partial]
    assert [r["name"] for r in runs] == [case[0] for case in CASES]
    summaries = {r["name"]: summarize(r) for r in runs}
    checks = {
        "ranking": compare(base, changed, {"ranking"}),
        "confounded": compare(base, confounded, {"ranking"}),
        "evaluator": compare(base, rescore, {"evaluator"}),
        "partial": compare(base, partial, {"ranking"}),
    }
    assert checks["ranking"]["comparable"] and checks["evaluator"]["comparable"]
    assert checks["evaluator"]["outputs_identical"]
    assert (
        not checks["confounded"]["comparable"] and not checks["partial"]["comparable"]
    )
    assert summaries["baseline"]["successful_only_mean"] == 0.5
    assert summaries["ranking-change"]["successful_only_mean"] == 0.75
    assert summaries["rescore"]["successful_only_mean"] == 1
    assert summaries["partial"]["successful"] == 19
    assert summaries["partial"]["success_and_hit_fraction"] == 0.5
    corrupt = make_run("corrupt")
    corrupt["artifacts"]["labels"]["q00"] = ["b99"]
    try:
        verify(corrupt)
    except ValueError:
        pass
    else:
        raise AssertionError("corruption accepted")
    corrupt_output = make_run("corrupt-output")
    corrupt_output["rows"][0]["output"] = []
    try:
        verify(corrupt_output)
    except ValueError:
        pass
    else:
        raise AssertionError("altered outputs accepted")
    for kwargs in ({"ranking": "typo"}, {"evaluator": "typo"}):
        try:
            make_run("invalid", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("unknown configuration accepted")
    rescore_changed = make_run("rescore-changed", evaluator="hit_at_3")
    rescore_changed["rows"][0]["output"] = []
    rescore_changed["output_hash"] = digest(rescore_changed["rows"])
    assert not compare(base, rescore_changed, {"evaluator"})["comparable"]
    for r in runs:
        payload = {**r, "summary": summaries[r["name"]]}
        (OUT / f"{r['name']}.json").write_text(json.dumps(payload, indent=2) + "\n")
    baseline_by_id = {r["query_id"]: r for r in summaries["baseline"]["rows"]}
    paired = [
        dict(
            query_id=r["query_id"],
            delta=r["score"] - baseline_by_id[r["query_id"]]["score"],
        )
        for r in summaries["ranking-change"]["rows"]
    ]
    report = dict(
        fixture=dict(
            description="fictional fixture",
            queries=len(base["artifacts"]["queries"]),
            catalog_entries=len(base["artifacts"]["corpus"]),
        ),
        comparisons=checks,
        summaries=summaries,
        paired_ranking_deltas=paired,
    )
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(render(report))
    print()
    print(
        f"Self-checks passed. Wrote {len(runs)} run bundles and report.json"
        " under results/evaluation/"
    )


if __name__ == "__main__":
    main()
