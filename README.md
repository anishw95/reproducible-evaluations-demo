# Reproducible evaluation demo

Companion code for the DZone tutorial "Designing reproducible evaluations for search and AI systems" by Anish Walawalkar.

Four evaluation runs each report a higher mean than a baseline. Only one of them shows that search got better. This repository has the code that tells the four apart:

- `examples/repro_eval.py` is a module that you can copy into your own project. It records what went into a run, checks a comparison against the change that you declared, and reports two hit rates with different denominators.
- `examples/evaluation_runs.py` builds five runs from a fictional fixture of 20 queries and 30 catalog entries, then prints a report.

The fixture is authored to show the mechanics. Its numbers are not evidence that any ranking technique works.

The code needs Python 3.10 or newer. It uses only the standard library, so there is nothing to install.

## Run the demo

Run this command from the repository root:

```bash
python3 examples/evaluation_runs.py
```

## Expected output

The command prints this report. The block is copied from a real run, and `tests/test_evaluation_runs.py` fails if the block differs from what the script prints.

```text
Evaluation report (fictional fixture: 20 queries, 30 catalog entries)

run             metric       completed  completed-query mean  attempted-query hit rate
baseline        Hit@1 (k=1)  20 / 20    0.500000 (10/20)      0.500000 (10/20)
ranking-change  Hit@1 (k=1)  20 / 20    0.750000 (15/20)      0.750000 (15/20)
confounded      Hit@1 (k=1)  20 / 20    0.750000 (15/20)      0.750000 (15/20)
rescore         Hit@3 (k=3)  20 / 20    1.000000 (20/20)      1.000000 (20/20)
partial         Hit@1 (k=1)  19 / 20    0.526316 (10/19)      0.500000 (10/20)

completed-query mean     = hits / completed queries
attempted-query hit rate = hits / attempted queries (success-and-hit)
rows as compared         = per-query output rows without elapsed_ms and request_id
id overlap (n/m)         = n ids in both runs, of m ids in either run, at that stage

[1/5] baseline: reference run
  verdict:            reference; every other run is compared with it

[2/5] ranking-change: ranking v2
  verdict:            comparable
  declared change:    ranking
  changed artifacts:  ranking
  undeclared changes: none
  outputs:            changed (allowed: a declared system artifact changed)
  coverage:           20 / 20 completed; timeouts: none
  per-query delta:    mean +0.250000 over 20 pairs; up 5, same 15, down 0
  moved up:           q10, q11, q12, q13, q14
  moved down:         none
  rows that differ:   20 of 20 as stored, 5 of 20 as compared
  first divergence:   retrieve 0, rank 5, cut 0 (20 of 20 queries traced)
  first at rank:      q10 (5/5), q11 (5/5), q12 (5/5), q13 (5/5), q14 (5/5)

[3/5] confounded: ranking v2 and corpus revision 2
  verdict:            rejected
  declared change:    ranking
  changed artifacts:  corpus, index, ranking
  undeclared changes: corpus, index
  outputs:            changed (allowed: a declared system artifact changed)
  coverage:           20 / 20 completed; timeouts: none
  per-query delta:    withheld (comparison rejected)
  rows that differ:   20 of 20 as stored, 8 of 20 as compared
  first divergence:   retrieve 4, rank 4, cut 0 (20 of 20 queries traced)
  first at retrieve:  q02 (4/6), q07 (4/6), q12 (4/6), q17 (4/6)
  first at rank:      q10 (5/5), q11 (5/5), q13 (5/5), q14 (5/5)

[4/5] rescore: baseline outputs scored with Hit@3
  verdict:            comparable
  declared change:    evaluator
  changed artifacts:  evaluator
  undeclared changes: none
  outputs:            identical to baseline
  coverage:           20 / 20 completed; timeouts: none
  per-query delta:    withheld (outputs are identical, so the system did not change)
  rows that differ:   0 of 20 as stored, 0 of 20 as compared
  first divergence:   retrieve 0, rank 0, cut 0 (20 of 20 queries traced)

[5/5] partial: baseline rerun with a timeout on q19
  verdict:            rejected
  declared change:    none
  changed artifacts:  none
  undeclared changes: none
  outputs:            changed (not allowed: no declared system artifact changed)
  coverage:           19 / 20 completed; timeouts: q19 at rank
  per-query delta:    withheld (comparison rejected)
  rows that differ:   20 of 20 as stored, 1 of 20 as compared
  first divergence:   retrieve 0, rank 1, cut 0 (20 of 20 queries traced)
  first at rank:      q19 (unknown)

Tamper check: one label edited in a copy of baseline.json
  refused on load:    baseline: content does not match its manifest: labels

Wrote 5 run bundles and report.json to results/evaluation/
```

The report is the same on every run. It was checked on Python 3.10.22 and Python 3.12.3.

## How to read the report

The table has one row for each run. Each row labels the metric and the cutoff, and shows two rates side by side:

- **metric** is the evaluator. `Hit@1 (k=1)` counts a hit only when the relevant entry is the first result. `Hit@3 (k=3)` counts a hit when the relevant entry is anywhere in the first three results.
- **completed** is the number of queries that finished without a timeout, out of the queries attempted. A query that finished with no results counts as completed and scores 0.
- **completed-query mean** is hits divided by completed queries. In `report.json` the field is `completed_mean`.
- **attempted-query hit rate** is hits divided by attempted queries. A query counts only if it completed and hit, so the report also calls this rate success-and-hit. In `report.json` the field is `attempted_hit_rate`.

The two rates differ only in the `partial` row. A timeout removes `q19` from the first denominator and leaves it in the second.

The blocks below the table compare each run with the baseline:

| Run | What differs from the baseline | Declared change | Verdict |
| :---- | :---- | :---- | :---- |
| `baseline` | Nothing | None. It is the reference. | Reference |
| `ranking-change` | The ranking configuration | `ranking` | Comparable. The report shows a delta for each query. |
| `confounded` | The ranking configuration and the corpus revision | `ranking` | Rejected. The corpus and the index changed without being declared. |
| `rescore` | The evaluator. The outputs are the baseline outputs. | `evaluator` | Comparable. The outputs are identical, so the system did not change. |
| `partial` | No artifact. One query times out. | None. It is a rerun. | Rejected. No artifact changed, so the outputs had to match the baseline, and they did not. |

The last block edits one label in a copy of `baseline.json` and tries to load the copy. `load` refuses it and names the artifact that changed.

## What the module checks

`repro_eval.py` applies three rules:

1. **A run that exists is consistent.** `Run` and `Output` refuse unknown evaluators, unknown statuses, artifacts that are not plain JSON data, labels that are not lists of ids, and outputs that do not cover each labeled query exactly once. A failed query keeps its row, so it cannot leave the denominator unnoticed.
2. **Only declared artifacts can change.** `compare(baseline, candidate, declared)` compares the SHA-256 digest of every artifact. A change that you did not declare rejects the comparison, even when the score looks better.
3. **Outputs can change only when a declared system artifact changed.** Each artifact is either a system artifact, which produces outputs, or a scoring artifact, which scores them. A rescore changes only scoring artifacts and a rerun changes nothing, so both must keep the outputs identical.

`load` recomputes every digest and refuses a bundle whose content no longer matches its manifest. The manifest also records whether each artifact is a system artifact or a scoring artifact, so moving an artifact from one group to the other is refused too.

## Use the module on your own runs

Copy `examples/repro_eval.py` next to your code. This example compares two runs of two queries:

```python
from repro_eval import OK, Output, Run, compare, paired_deltas, summarize


def run(name, ranking, results):
    return Run(
        name=name,
        system={"corpus": ["doc-2", "doc-3", "doc-7", "doc-9"], "ranking": ranking},
        scoring={
            "labels": {"q1": ["doc-7"], "q2": ["doc-3"]},
            "evaluator": {"metric": "hit", "k": 1},
        },
        outputs=tuple(Output(q, OK, ranked) for q, ranked in results.items()),
    )


before = run(
    "before",
    {"model": "bm25"},
    {"q1": ("doc-7", "doc-2"), "q2": ("doc-9", "doc-3")},
)
after = run(
    "after",
    {"model": "bm25", "title_boost": 2},
    {"q1": ("doc-7", "doc-2"), "q2": ("doc-3", "doc-9")},
)

verdict = compare(before, after, declared=["ranking"])
print("comparable:", verdict.comparable)
print("undeclared:", verdict.undeclared)
print("attempted-query hit rate:", summarize(after).attempted_hit_rate)
print("per-query delta:", paired_deltas(summarize(before), summarize(after)))
```

The example prints these lines:

```text
comparable: True
undeclared: ()
attempted-query hit rate: 1.0
per-query delta: {'q1': 0, 'q2': 1}
```

To adapt the module:

- Put every input that can change the outputs in `system`: the query set, the corpus snapshot, the index, the ranking or model configuration, the prompt, the code revision, and the environment. For a large input, store its digest in place of the content.
- Put every input that scores the outputs in `scoring`. The module needs `labels` and `evaluator`. You can add more, such as a judge prompt.
- Write one `Output` for each labeled query, including each query that failed. Use `TIMEOUT` with empty results for a query that did not finish.
- Pass `compare` the list of artifact names that the experiment is allowed to change. Pass an empty list for a rerun.
- Use `save` and `load` to keep each run as a JSON bundle.
- The module scores Hit@k only. To score with another metric, change `hit_at_k`, `summarize`, and the evaluator check in `Run`.

## Output files

The demo writes six files under `results/evaluation/`:

- `baseline.json`, `ranking-change.json`, `confounded.json`, `rescore.json`, and `partial.json` are the run bundles. Each bundle holds the run name, the system artifacts, the scoring artifacts, the outputs, and a manifest of SHA-256 digests.
- `report.json` holds the fixture sizes, a summary and a score for each query of each run, the four comparisons, and the result of the tamper check.

The repository does not track `results/`. The demo writes these files when you run it, and a second run writes the same bytes. Each bundle records a digest of the two source files and your Python version, so the bundles differ between Python versions. `report.json` and the printed report do not.

## Run the tests

```bash
python3 -m unittest discover -s tests
```

`tests/test_repro_eval.py` tests the module on a three-query run that it builds itself. It covers the digest, the checks in `Run`, the manifest, the detection of edited bundles, the declared-change rules, the fixed-output rule, the two denominators, and the paired deltas.

`tests/test_evaluation_runs.py` tests the five cases with their exact numbers. It runs the real command twice and checks the printed report, `report.json`, the bundles, byte-identical regeneration, and the code blocks in this file.

## What the checks cannot prove

A passing comparison means that the recorded inputs match the declared change. It cannot detect a dependency that you did not record.

A comparable verdict does not mean that every query completed. When a declared system change lets the outputs differ, a timeout is one more difference. Read the coverage line and the attempted-query hit rate before you read the mean.

A digest shows that content matches its manifest. It does not show who wrote the content, so keep manifests where the people who change artifacts cannot rewrite them.

## Repository layout

```text
.gitignore
README.md
examples/repro_eval.py         The module. Copy this file.
examples/evaluation_runs.py    The demo. Five runs on a fictional fixture.
tests/test_repro_eval.py       Tests for the module.
tests/test_evaluation_runs.py  Tests for the demo and for this file.
results/evaluation/            Written by the demo when you run it. Not tracked.
```

The tag `v1.0.0` holds the earlier single-file version of this demo.
