# Reproducible evaluation demo

Companion code for the DZone tutorial "Designing reproducible evaluations for search and AI systems" by Anish Walawalkar.

One Python file builds five evaluation runs from a fictional fixture of 20 queries and 30 catalog entries. It records what went into each run, checks which runs can be compared, and prints a report. The numbers are authored to show the mechanics. They are not evidence that any ranking technique works.

The script needs Python 3.10 or newer. It uses only the standard library, so there is nothing to install.

## Run the demo

Run this command from the repository root:

```bash
python3 examples/evaluation_runs.py
```

Do not pass `-O`. The script checks its own results with `assert` statements, and it exits with an error if Python has disabled them.

## Expected output

The command prints this report. The block is copied from a real run, and `tests/test_evaluation_runs.py` fails if it differs from what the script prints.

```text
Evaluation report (fictional fixture: 20 queries, 30 catalog entries)
completed-query mean     = hits / completed queries (successful_only_mean)
attempted-query hit rate = hits / attempted queries (success_and_hit_fraction)

[1/5] baseline: reference run
  metric and cutoff:        Hit@1 (k=1)
  completed / total:        20 / 20; timeouts: none
  completed-query mean:     0.500000 (10/20)
  attempted-query hit rate: 0.500000 (10/20)
  comparison:               reference; later runs compare against it
  paired ranking delta:     not applicable; reference run

[2/5] ranking-change: ranking v2
  metric and cutoff:        Hit@1 (k=1)
  completed / total:        20 / 20; timeouts: none
  completed-query mean:     0.750000 (15/20)
  attempted-query hit rate: 0.750000 (15/20)
  comparison vs baseline:   comparable; declared change: ranking
  changed artifacts:        ranking
  unexpected changes:       none
  outputs vs baseline:      changed
  paired ranking delta:     mean +0.250000; improved 5; unchanged 15; regressed 0
  improved queries:         q10, q11, q12, q13, q14

[3/5] confounded: ranking v2 and corpus revision 2
  metric and cutoff:        Hit@1 (k=1)
  completed / total:        20 / 20; timeouts: none
  completed-query mean:     0.750000 (15/20)
  attempted-query hit rate: 0.750000 (15/20)
  comparison vs baseline:   rejected; declared change: ranking
  changed artifacts:        corpus, index, ranking
  unexpected changes:       corpus, index
  outputs vs baseline:      changed
  paired ranking delta:     not reported; comparison rejected

[4/5] rescore: baseline outputs scored with hit_at_3
  metric and cutoff:        Hit@3 (k=3)
  completed / total:        20 / 20; timeouts: none
  completed-query mean:     1.000000 (20/20)
  attempted-query hit rate: 1.000000 (20/20)
  comparison vs baseline:   comparable; declared change: evaluator
  changed artifacts:        evaluator
  unexpected changes:       none
  outputs vs baseline:      identical
  paired ranking delta:     not reported; not a ranking comparison

[5/5] partial: baseline with a timeout on q19
  metric and cutoff:        Hit@1 (k=1)
  completed / total:        19 / 20; timeouts: q19
  completed-query mean:     0.526316 (10/19)
  attempted-query hit rate: 0.500000 (10/20)
  comparison vs baseline:   rejected; declared change: ranking
  changed artifacts:        execution
  unexpected changes:       execution
  outputs vs baseline:      changed
  paired ranking delta:     not reported; comparison rejected

Self-checks passed. Wrote 5 run bundles and report.json under results/evaluation/
```

The report is the same on every run. It was checked on Python 3.10.22 and Python 3.12.3.

## How to read the report

Each block is one run. Every block labels four things, so a change in the denominator cannot be mistaken for a change in quality:

- **metric and cutoff** is the evaluator. `Hit@1 (k=1)` counts a hit only when the relevant item is the first result. `Hit@3 (k=3)` accepts the relevant item anywhere in the first three results.
- **completed / total** is the number of queries that returned a result, out of the queries attempted.
- **completed-query mean** is hits divided by completed queries. In `report.json` the field is `successful_only_mean`.
- **attempted-query hit rate** is hits divided by attempted queries. In `report.json` the field is `success_and_hit_fraction`.

The five runs are these:

| Run | What differs from the baseline | What the report shows |
| :---- | :---- | :---- |
| `baseline` | Nothing | The reference run |
| `ranking-change` | The ranking version | A comparable run, with a paired delta for each query |
| `confounded` | The ranking version and the corpus revision | A rejected comparison, because the corpus and index changed without being declared |
| `rescore` | The evaluator, which scores the same outputs with `hit_at_3` | A comparable evaluator-only run with identical outputs |
| `partial` | One query times out | Two different rates, because the timeout changes only one denominator |

## Output files

The script writes six files under `results/evaluation/`:

- `baseline.json`, `ranking-change.json`, `confounded.json`, `rescore.json`, and `partial.json` are the run bundles. Each bundle holds the run name, the artifacts, a manifest of SHA-256 digests, the output rows, an output hash, and a summary.
- `report.json` holds the fixture sizes, the comparison results, the five summaries, and the paired deltas for the ranking comparison.

The repository does not track `results/`. The demo writes these files when you run it, and running it again rewrites `report.json` byte for byte. Each bundle embeds the script source and your Python version, so the bundle digests differ between Python versions. The report does not.

## Run the tests

```bash
python3 -m unittest discover -s tests
```

The tests cover the five cases, detection of edited artifacts and outputs, rejection of unknown ranking and evaluator names, the fixed-output rule for evaluator-only comparisons, the two denominators in the timeout case, and byte-identical regeneration of every output file.

## Repository layout

```text
.gitignore
README.md
examples/evaluation_runs.py    The demo. One file, standard library only.
tests/test_evaluation_runs.py  Tests for the demo.
results/evaluation/            Written by the demo when you run it. Not tracked.
```
