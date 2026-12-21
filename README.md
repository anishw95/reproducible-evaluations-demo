# Reproducible evaluation demo

Companion code for the DZone tutorial "Designing reproducible evaluations for search and AI systems" by Anish Walawalkar.

The folder [`book_library/`](book_library/README.md) holds the demo for the current version of the article. It has a small search system for a book library, the evaluation of one ranking change, and a stage trace that finds where the change loses a result. The folder has its own README and its own tests. The rest of this file describes the earlier demo in `examples/`.

Four evaluation runs each report a higher completed-query mean than a baseline. Only one of them shows that search got better. This repository has the code that tells the four apart and that shows, stage by stage, where each run differs from the baseline:

- `examples/repro_eval.py` is a module that you can copy into your own project. The module records what went into a run, and it checks a comparison against the change that you declared. `summarize` reports two hit rates with different denominators, and `stage_diff` finds the first stage where each query differs between two runs.
- `examples/evaluation_runs.py` builds five runs from a fictional fixture of 20 queries and 30 catalog entries, then prints a report.

The fixture is authored to show the mechanics. No search engine runs and no clock runs. Its numbers are not evidence that any ranking technique works.

The code needs Python 3.10 or newer. It uses only the standard library, so there is nothing to install.

## Run the demo

Run this command from the repository root:

```bash
python3 examples/evaluation_runs.py
```

## Expected output

The command prints this report. The copy below comes from a real run, and `tests/test_evaluation_runs.py` fails if the copy differs from what the script prints.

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

The `outputs` line applies one rule on its own. Outputs may change only when a declared system artifact changed. In `confounded` the line reads `changed (allowed: ...)`, and the verdict is still rejected. Two more artifacts changed, and the comparison did not declare them.

Each output carries a stage trace, which records what the `retrieve`, `rank`, and `cut` stages returned for that query. The last lines of each block are the stage lines. They compare those traces with the baseline traces:

- **coverage** names the stage where a query timed out. In `partial`, `q19` timed out at `rank`, so its trace has no `cut` stage.
- **rows that differ** counts the output rows that differ from the baseline rows. A run stores one output row for each query. As stored, every row of a new execution differs, because each execution has a new `request_id`, and a rerun measures `elapsed_ms` again. As compared, the rows leave those two attributes out. The module calls that form normalized. The `rescore` run stores the baseline rows, so both counts are 0.
- **first divergence** counts, for each stage, the queries that first differ from the baseline at that stage. It also says how many queries have a trace in both runs.
- **first at** lists those queries. The fraction after each query is its id overlap. The first number counts the ids that both runs have at that stage, and the second number counts the ids that either run has. With `5/5`, both runs have the same five ids at that stage. The stage then differs in something else, such as the order of the ids or their scores. In this report, `4/6` means that each run has five ids, and one of them is not in the other run. The report prints `unknown` when the stage failed in one run. It also prints `unknown` when one run has no list of ids at that stage, for example after `cap` replaced the list. An unknown overlap is not an overlap of 0. A stage that completed with an empty list has a known overlap, such as `0/5`.

The stage lines add these facts to the verdicts:

| Run | First stage that differs | What the stage shows |
| :---- | :---- | :---- |
| `ranking-change` | `rank`, for `q10` to `q14` | The ranking change altered the `rank` stage and left `retrieve` unchanged. The five queries are the five whose score rose. |
| `confounded` | `retrieve` for four queries, `rank` for four more | In this pipeline, a ranking change cannot alter what `retrieve` returns. The four queries at `retrieve` got a different candidate from the new corpus. One of them is `q12`, whose score also rose. |
| `rescore` | None | Every stage of every query is identical. |
| `partial` | `rank`, for `q19` | The query failed at `rank`. The rerun reproduced every stage of the other 19 queries. |

The report prints the stage lines for a rejected comparison too. It withholds the per-query delta, because a delta credits a gain to the declared change. The stage lines report only where two runs differ.

In the last block, the demo edits one label in a copy of `baseline.json` and tries to load the copy. `load` refuses the copy and names the artifact that changed.

## What the module checks

`repro_eval.py` applies four rules:

1. **A run that exists is consistent.** `Run`, `Output`, and `Stage` refuse unknown evaluators, unknown statuses, and artifacts that are not plain JSON data. They also refuse labels that are not lists of ids, and outputs that do not cover each labeled query exactly once. An artifact can nest lists and dicts at most 64 deep, and this limit is the same on every Python version. A failed query keeps its row, so nobody can drop it from the denominator without notice.
2. **Only declared artifacts can change.** `compare(baseline, candidate, declared)` compares the SHA-256 digest of every artifact. `compare` rejects a comparison with a change that you did not declare, even when the score is higher.
3. **Outputs can change only when a declared system artifact changed.** Each artifact is either a system artifact, which produces outputs, or a scoring artifact, which scores them. A rescore changes only scoring artifacts and a rerun changes nothing, so both must keep the outputs identical. An output includes its trace, so a rerun must reproduce every stage as well as the final results.
4. **A trace agrees with its output.** The stages follow the order of the trace contract from the first stage. Only the last stage may fail, and it fails exactly when the output has the status `TIMEOUT`. A completed query has every stage, and the ids of its last stage are its results.

`load` recomputes every digest and refuses a bundle whose content no longer matches its manifest. The manifest has a digest of the name of the run, so `load` refuses a bundle whose run name was edited. The manifest also has a seal, which is a digest of all its other entries. Without the seal, an edit can remove an artifact together with its entry, or move both to the other group. Every remaining digest then still matches. With the seal, each of those edits needs a new SHA-256 digest. `load` also refuses a bundle with a field that the module does not write. It refuses a file in which one JSON object has the same name twice, because Python would keep the last value without a warning.

The manifest has two digests of the output rows:

- `outputs` covers the normalized rows, which are what a rerun must reproduce. A normalized row has the status, the results, and each stage with its compared attributes. `compare` uses this digest. The digest keys the rows by query id, so the order of the rows does not change it.
- `rows` covers the rows as stored, with every attribute. `load` checks both digests, so it refuses an edit to an `elapsed_ms` like an edit to a result.

`stage_diff(baseline, candidate)` does not change a verdict. It puts each query in one of four groups:

- `identical` has each query with a trace in both runs and no stage that differs.
- `diverged` has each query with a stage that differs, and names the first such stage.
- `untraced` has each query without a trace in at least one run.
- `unpaired` has each query that only one run has.

A trace is optional. A run with traces and a run without them never have identical outputs, so record a new baseline when you start to record traces.

## The trace contract

`STAGES` and `ATTRIBUTES`, at the top of `examples/repro_eval.py`, declare every name that a trace may use. `Stage` refuses any other name.

A trace has three stages, in this order: `retrieve`, `rank`, `cut`.

A stage can record these attributes:

| Attribute | Holds | Compared |
| :---- | :---- | :---- |
| `ids` | A list of strings. The ids that the stage returned, best first. | Yes |
| `scores` | A list of numbers. The scores that the stage recorded. | Yes |
| `elapsed_ms` | A number. The time that the stage took, in milliseconds. A rerun measures it again. | No |
| `request_id` | A string. The id of the request. Every execution assigns a new one. | No |

A rerun of the same system must repeat every compared attribute. Keep the set of attributes that are not compared small, because a comparison cannot detect a change in an attribute that it leaves out. `tests/test_repro_eval.py` fails if that set changes, and `tests/test_evaluation_runs.py` fails if this table differs from the code. The value of every attribute must be plain JSON data. JSON must write the value and read it back unchanged, with the same type. Otherwise, the error says that the value is not plain JSON data. Examples of such values are a score of NaN, a set, and a tuple of ids. When a value is plain JSON data and has the wrong shape, the error quotes the **Holds** text of its attribute.

## Use the module on your own runs

Copy `examples/repro_eval.py` next to your code. This example compares two runs of two queries, with the stages of the contract above:

```python
from repro_eval import CUT, IDS, OK, RANK, RETRIEVE
from repro_eval import Output, Run, Stage
from repro_eval import compare, paired_deltas, stage_diff, summarize


def output(query_id, retrieved, ranked):
    """Record one query: its candidates, their ranking, and the top two."""
    trace = (
        Stage(RETRIEVE, OK, {IDS: retrieved}),
        Stage(RANK, OK, {IDS: ranked}),
        Stage(CUT, OK, {IDS: ranked[:2]}),
    )
    return Output(query_id, OK, tuple(ranked[:2]), trace)


def run(name, ranking, outputs):
    return Run(
        name=name,
        system={"corpus": ["doc-2", "doc-3", "doc-7", "doc-9"], "ranking": ranking},
        scoring={
            "labels": {"q1": ["doc-7"], "q2": ["doc-3"]},
            "evaluator": {"metric": "hit", "k": 1},
        },
        outputs=outputs,
    )


q1 = ["doc-2", "doc-7", "doc-9"]
q2 = ["doc-3", "doc-9", "doc-2"]
before = run(
    "before",
    {"model": "bm25"},
    (
        output("q1", q1, ["doc-7", "doc-2", "doc-9"]),
        output("q2", q2, ["doc-9", "doc-3", "doc-2"]),
    ),
)
after = run(
    "after",
    {"model": "bm25", "title_boost": 2},
    (
        output("q1", q1, ["doc-7", "doc-2", "doc-9"]),
        output("q2", q2, ["doc-3", "doc-9", "doc-2"]),
    ),
)

verdict = compare(before, after, declared=["ranking"])
print("comparable:", verdict.comparable)
print("undeclared:", verdict.undeclared)
print("first stage that differs:", stage_diff(before, after).diverged)
print("attempted-query hit rate:", summarize(after).attempted_hit_rate)
print("per-query delta:", paired_deltas(summarize(before), summarize(after)))
```

The example prints these lines:

```text
comparable: True
undeclared: ()
first stage that differs: {'q2': Divergence(stage='rank', id_overlap=(3, 3))}
attempted-query hit rate: 1.0
per-query delta: {'q1': 0, 'q2': 1}
```

To adapt the module:

- Put every input that can change the outputs in `system`. Examples are the query set, the corpus snapshot, the index, the ranking or model configuration, the prompt, the code revision, and the environment. For a large input, store its digest in place of the content.
- Put every input that scores the outputs in `scoring`. The module needs `labels` and `evaluator`. You can add more, such as a judge prompt.
- Write one `Output` for each labeled query, including each query that failed. Use `TIMEOUT` with empty results for a query that did not finish.
- Record the trace while the query executes. Write one `Stage` for each stage that ran, and end the trace at the stage that failed. Give that stage the status `TIMEOUT`. Do not rebuild a trace afterward from the results.
- Pass `compare` the list of artifact names that the experiment is allowed to change. For a rerun, the list is empty.
- Use `save(run, path)` and `load(path)` to keep each run as a JSON bundle.
- Change `hit_at_k`, `summarize`, and the evaluator check in `Run` to score with a metric other than Hit@k.

### Adapt the contract to your pipeline

The example above uses the stages `retrieve`, `rank`, and `cut`, as the module ships them. For another pipeline, edit `STAGES` and `ATTRIBUTES` in your copy of `examples/repro_eval.py`. No function of the module names a stage. For a pipeline that parses a query, retrieves passages, and writes an answer, the contract can read:

```python
PARSE, RETRIEVE, ANSWER = "parse", "retrieve", "answer"
IDS, TEXT, ELAPSED_MS = "ids", "text", "elapsed_ms"

STAGES = (PARSE, RETRIEVE, ANSWER)
ATTRIBUTES = {
    IDS: Attribute("A list of strings. The ids of the stage.", True, _is_id_list),
    TEXT: Attribute("A string. The text that the stage wrote.", True, _is_text),
    ELAPSED_MS: Attribute(
        "A number. The time that the stage took. A rerun measures it again.",
        False,
        _is_number,
    ),
}
```

Keep `IDS` in the contract. The module reads it to check the results of a query and to count the id overlap. `tests/test_evaluation_runs.py` applies this edit to the module and compares two runs of the new stages.

`Stage` checks the names and the values of one stage, and its error names the stage. `Output` checks the rest, and its error names the query. When `load` reads a bundle, it puts the query id in front of an error from `Stage`. Record each trace by these rules:

1. Write one `Stage` for each stage that ran, in the order of `STAGES`, from the first stage on.
2. Give every stage the status `OK`, except a last stage that failed. The last stage has the status of the output.
3. For a completed query, write every stage, and record in the last stage the `ids` that the output returns. In the contract above, `answer` records the ids of the passages that the answer cites.
4. Use only the attributes of the contract, with values of the shape that each `Attribute` accepts.

## Cap large trace values

A stage that returns thousands of ids makes a large trace. `cap(run, max_bytes)` returns a copy of a run. In the copy, a marker replaces each trace value that is larger than `max_bytes` and larger than the marker. The marker keeps the size of the value and its SHA-256 digest. In this example, two stages return 40 ids. The example makes a copy of the run with a cap of 256 bytes. It compares the copy with a run that returns the same ids in the opposite order:

```python
from repro_eval import CUT, IDS, OK, RANK, RETRIEVE
from repro_eval import Output, Run, Stage, cap, stage_diff


def run(name, ids):
    """One query. Retrieve and rank return 40 ids, and cut keeps three."""
    trace = (
        Stage(RETRIEVE, OK, {IDS: ids}),
        Stage(RANK, OK, {IDS: ids}),
        Stage(CUT, OK, {IDS: ids[:3]}),
    )
    return Run(
        name=name,
        system={"ranking": name},
        scoring={"labels": {"q1": ["doc-000"]}, "evaluator": {"metric": "hit", "k": 1}},
        outputs=(Output("q1", OK, tuple(ids[:3]), trace),),
    )


wide = [f"doc-{n:03}" for n in range(40)]
full = run("full", wide)
capped = cap(full, max_bytes=256)
marker = capped.outputs[0].trace[0].attributes[IDS]
print("marker:", {name: marker[name] for name in ("truncated", "size_bytes", "max_bytes")})
print("same outputs digest:", capped.manifest.outputs == full.manifest.outputs)
reordered = run("reordered", wide[::-1])
print("full run:", stage_diff(full, reordered).diverged)
print("capped run:", stage_diff(capped, reordered).diverged)
shortened = run("shortened", wide[:20])
print("shortened run:", stage_diff(shortened, reordered).diverged)
```

The example prints these lines:

```text
marker: {'truncated': True, 'size_bytes': 401, 'max_bytes': 256}
same outputs digest: True
full run: {'q1': Divergence(stage='retrieve', id_overlap=(40, 40))}
capped run: {'q1': Divergence(stage='retrieve', id_overlap=None)}
shortened run: {'q1': Divergence(stage='retrieve', id_overlap=(20, 40))}
```

Read a marker as "not kept", never as an empty value:

- The digest in the marker still shows whether two runs had the same value. The capped run has the same `outputs` digest as the full run, and `stage_diff` still finds the stage that differs.
- The marker does not have the ids, so the id overlap is `None`. Code that reads the marker as an empty list reports an overlap of 0 of 40, for two runs that have the same 40 ids.

`cap` replaces a whole value or no part of it. The last line of the example shows why. The `shortened` run records only the first 20 of the 40 ids at `retrieve` and at `rank`. A cap that shortened a list to fit would produce a trace like this one. The overlap with the reordered run is 20 of 40, and nothing in the trace of the `shortened` run says that 20 ids are missing.

The size of a value is the length of its JSON text in bytes. A value that is no larger than its marker stays, so a cap never makes the JSON text of a value longer. A marker takes about 125 bytes.

`cap` does not change the run that you pass to it. It returns a copy, or the run itself when it has nothing to replace. Cap the copy that you store or send, and keep the full trace where you can.

## Output files

The demo writes six files under `results/evaluation/`:

- `baseline.json`, `ranking-change.json`, `confounded.json`, `rescore.json`, and `partial.json` are the run bundles. Each bundle holds the run name, the system artifacts, the scoring artifacts, the outputs with their traces, and a manifest of SHA-256 digests.
- `report.json` holds the fixture sizes and the summary of each run, with a score for each query. It also holds the four comparisons with their stage diffs, and the result of the tamper check.

The repository does not track `results/`. The demo writes these files when you run it, and a second run writes the same bytes. A bundle that an earlier version of the module wrote does not load, because its rows and its manifest have an earlier form. Run the demo again to write new bundles. Each bundle records a digest of the two source files and your Python version, so the bundles differ between Python versions. `report.json` and the printed report do not.

## Run the tests

```bash
python3 -m unittest discover -s tests
```

`tests/test_repro_eval.py` tests the module on runs that it builds itself. It covers the digest, the checks in `Run`, the manifest, the detection of edited bundles, the declared-change rules, and the fixed-output rule. It also covers the two denominators, `paired_deltas`, the trace contract, the attributes that a comparison leaves out, `stage_diff`, and `cap`.

`tests/test_evaluation_runs.py` tests the five cases with their exact numbers. It runs the real command twice and checks the printed report, `report.json`, the bundles, and byte-identical regeneration. It checks the examples and the contract table in this file, and it applies the contract edit that this file shows for another pipeline.

## What the checks cannot prove

A passing comparison means that the recorded artifacts match the declared change. It cannot detect a dependency that you did not record. A change that no digest records still shows in the stage diff when the change alters what a stage returns.

A comparable verdict does not mean that every query completed. When a declared system change lets the outputs differ, a timeout is one more difference. Read the coverage line and the attempted-query hit rate before you read the completed-query mean.

A digest shows that content matches its manifest. It does not show who wrote the content, so keep manifests where the people who change artifacts cannot rewrite them.

The stage diff compares what each stage recorded. It does not compare `elapsed_ms`, so it cannot show that a stage takes longer than before.

A trace is a list of stages in one fixed order. A pipeline that branches needs a tree of stages. A pipeline that skips a stage for some queries needs a status for a stage that did not apply.

The digest hashes the JSON text that Python writes. `1` and `1.0` have different digests, and another language can write the same number in another way.

## Repository layout

```text
.gitignore
LICENSE                        The MIT License.
README.md
examples/repro_eval.py         The module. Copy this file.
examples/evaluation_runs.py    The demo. Five runs on a fictional fixture.
tests/test_repro_eval.py       Tests for the module.
tests/test_evaluation_runs.py  Tests for the demo and for this file.
results/evaluation/            Written by the demo when you run it. Not tracked.
```

The tag `v1.0.0` holds the earlier single-file version of this demo. Commit `db52c2d` holds the version without stage traces.

The layout above lists the earlier demo. The folder `book_library/` has its own file list in `book_library/README.md`, and its tests run with `python3 -m unittest discover -s book_library/tests`.

## License

This repository is under the MIT License. The file `LICENSE` has the text. The license requires every copy to include the copyright notice and the permission notice. If you copy `examples/repro_eval.py` into your project, copy `LICENSE` too.
