# Book library: a search evaluation that you can run

Companion code for the DZone article "How to evaluate a search system and debug it when the numbers look wrong" by Anish Walawalkar.

The folder holds a small search system for a fictional online book library, and the code that evaluates it. A ranking change scores 1.24% higher than the baseline on an old query set and 1.54% lower on a sample of today's requests. The walkthrough shows which number is right, and which stage of the pipeline causes the loss.

The code needs Python 3.10 or newer. It uses only the standard library, so there is nothing to install.

## Run the walkthrough

Run this command from the repository root:

```bash
python3 book_library/walkthrough.py
```

To print only some sections, name them. The sections are `intro`, `dataset`, `metrics`, `intuition`, `health`, `noise`, `trace`, and `fix`:

```bash
python3 book_library/walkthrough.py trace fix
```

## What is real and what is simulated

The search pipeline, the sampling, the metrics, the statistics, and the stage trace are real code. The walkthrough runs them.

Three things come from outside a real evaluation, and `simulate.py` stands in for them with fixed seeds:

- **The request log.** 14 days of requests, with a newsletter on day 23 that makes readers search for a new collection.
- **The raters.** Three raters grade each record by one rule, and each slips by one grade one time in ten.
- **The clusters.** Each stage takes a simulated time. A shard or the ranker can miss its deadline. On the shared cluster, another team's job slows one shard during some runs.

Two fixed rules stand in for models. The second-phase ranker, `ranker-v3`, is a formula in `pipeline.py`. The LLM judge is a rule in `walkthrough.py`. No network request is made.

The numbers show how the checks work. They are not evidence that any ranking technique works, and the latencies say nothing about a real system.

## The pipeline and its trace

![The search pipeline as 7 stage boundaries in a column, from the 4 shards to the page of 10. Next to each boundary is what the trace records there.](pipeline.svg)

`pipeline.py` takes one snapshot at each of the seven boundaries. `pipeline_figure.py` draws the figure from the names and the cutoffs in the code.

## The six questions and where the code is

| Question | Section | Code |
| :---- | :---- | :---- |
| 1. Do the queries match today's traffic? | `dataset` | `sampling.py`: `sample_requests` |
| 2. What does the score count? | `metrics` | `metrics.py`: `hit_at_k`, `wrp_at_k`, `ndcg_at_k`, `majority_vote`, `JudgeCache`, `jaccard` |
| 3. What does the metric reward? | `intuition` | `metrics.py`, on one page and two fixes |
| 4. Was each run healthy? | `health` | `health.py`: `health`, `latency`, `is_complete` |
| 5. Is the difference larger than the noise? | `noise` | `noise.py`: `compare`, `interval`, `verdict`. `metrics.py`: `differing`, for the parity check |
| 6. Which stage lost the right result? | `trace` | `stage_trace.py`: `store`, `fate`, `funnel`. `pipeline.py`: `search` |

`harness.py` connects the parts. It runs a query set through a system on a cluster, scores every response, and compares two systems with alternating runs.

## Expected output

The command prints this text. The copy below comes from a real run, and `tests/test_walkthrough.py` fails if the copy differs from what the command prints.

```text
Book library search: an evaluation walkthrough
The readers, the raters, and the clusters are simulated with fixed seeds.
The second-phase ranker, ranker-v3, and the LLM judge are fixed rules that stand in for models.

Catalog: 450 records of 133 works on 4 shards.
New: 12 records of 6 works by H. G. Wells, added 7 days ago.
Pipeline: each shard returns its top 8, the first phase keeps 12, the second phase keeps 10, the page shows 10.
Systems:
  baseline       first-phase score: words                   in production
  candidate      first-phase score: words x popularity      the ranking change under test
  fix            first-phase score: words, then popularity  the repair of section 7
  rebuilt index  first-phase score: words                   an index change: yesterday's count of available copies

== 1. Dataset: do the queries match today's traffic? ==
Request log: 245,174 requests over 14 days (live 220,603, shadow 17,183, replay 7,388)

Wrong order: draw 2,000 requests from the whole log, then keep the last 2 hours
  28 of the 2,000 are from the last 2 hours
Right order: keep the live search requests of the last 2 hours, then draw 2,000.
A slice with fewer than 2,000 matches is widened to 24 hours.
  slice                 matched in 2h  window  matched  drawn
  all clients           2,426          2h      2,426    2,000
  mobile                991            24h     5,012    2,000
  slow, 120 ms or more  52             24h     365      365
  speaker               0              24h     0        EmptySampleError: no request matches in the last 24 hours
Left out of the "all clients" sample, by reason:
  outside the window  242,015
  matched, not drawn  426
  use case suggest    413
  shadow traffic      230
  replay traffic      90

Static set (exported 30 days ago) and fresh sample (today), 2,000 requests each:
  set     unique queries  for the new collection  with no results
  static  416             0                       12
  fresh   432             135                     5
Most frequent query of the fresh sample: "the war of the worlds" (27 requests)

== 2. Metrics: what does the score count? ==
Labels for "the war of the worlds": 3 raters grade each record from 0 to 3.
The label is the majority vote, or the middle grade when all 3 raters differ.
  b439 The War of the Worlds (ebook)      grade 3  votes 3, 3, 3
  b440 The War of the Worlds (audiobook)  grade 2  votes 2, 3, 2
  b441 The Time Machine (ebook)           grade 1  votes 1, 1, 1
  and 4 more records with grade 1. Every other record has grade 0.
Fresh sample: 3,414 rated pairs of a query and a record. The raters disagreed on 773 (22.6%).

The page of each system for "the war of the worlds", as grades in rank order:
  system     grades of ranks 1 to 10  Hit@10  WRP@10  NDCG@10
  baseline   3 2 0 0 0 0 0 0 0 0      1       4.0000  0.8159
  candidate  0 0 0 0 0 0 0 0 0 0      0       0.0000  0.0000

Mean over the 2,000 requests of each query set:
  query set  system     Hit@10  WRP@10  NDCG@10
  static     baseline   0.9940  5.8662  0.9163
  static     candidate  0.9940  5.9027  0.9276
  fresh      baseline   0.9965  5.7466  0.9140
  fresh      candidate  0.9690  5.6615  0.9000

LLM judge for "the war of the worlds". A rule stands in for the model call.
  12 pairs of the query and a record. first pass: 12 calls.
  second pass: 0 calls, 12 answers from the cache, same grades: yes.
  after an edit of the prompt: 12 calls, because the prompt is part of the cache key.
  The War of the Worlds (ebook): grade 3, the work that the query names
  War and Peace (print): grade 0, shares a word with the query and nothing else

Side by side without labels: baseline and candidate, fresh sample, quiet cluster
  success rate: baseline 100.00%, candidate 100.00%, gate 99.9%: pass
  mean Jaccard overlap of the two top 10 pages: 0.8483
  the 3 queries with the least overlap:
    query                                overlap  NDCG@10 baseline  NDCG@10 candidate
    american literature                  0.1111   0.6995            0.7731
    a midsummer night's dream audiobook  0.2500   0.8303            0.8303
    coming of age                        0.2500   0.6949            0.8866
  "the war of the worlds", the query that loses the most NDCG@10: overlap 0.6619, number 79 of 432 by least overlap

== 3. Metric intuition: what does the metric reward? ==
One bad page for "the war of the worlds", and two ways to improve it:
  bad page  rank 5 is The Time Machine (ebook), grade 1.
            rank 12 is The War of the Worlds (ebook), grade 3.
            Every other rank has grade 0.
  fix A     moves the grade 1 record from rank 5 to rank 1.
  fix B     moves the grade 3 record from rank 12 to rank 3. The grade 1 record moves down to rank 6.
  page      grades of ranks 1 to 10  Hit@10  WRP@10  NDCG@10
  bad page  0 0 0 0 1 0 0 0 0 0      1       0.2000  0.0355
  fix A     1 0 0 0 0 0 0 0 0 0      1       1.0000  0.0917
  fix B     0 0 3 0 0 1 0 0 0 0      1       1.1667  0.3538
What one record adds:
                      to WRP: grade / rank     to DCG: (2^grade - 1) / log2(rank + 1)
  grade 1 at rank 1   1 / 1 = 1.0000           1 / 1.0000 = 1.0000
  grade 3 at rank 3   3 / 3 = 1.0000           7 / 2.0000 = 3.5000
  grade 1 at rank 5   1 / 5 = 0.2000           1 / 2.5850 = 0.3869
  grade 1 at rank 6   1 / 6 = 0.1667           1 / 2.8074 = 0.3562
  grade 3 at rank 12  0, below the page of 10  0, below the page of 10

== 4. System health: was each run healthy? ==
The same baseline, the same 2,000 requests, 10 runs on the shared cluster. NDCG@10 of each run:
  0.9133  0.9135  0.9139  0.8870  0.8600  0.9140  0.9136  0.9139  0.9132  0.8545
  spread, (max - min) / mean: 6.61%

The health record of run 1 and of run 10. Each run has 2,000 requests after 20 warm-up responses.
A response is complete when the request succeeded, every shard answered, and the ranker met its deadline.
A ranker that misses its deadline falls back to default scores.
                                             run 1                    run 10
  requests                                   2,000                    2,000
  timed out                                  0                        6
  latency of the successes in ms: count      2,000                    1,994
    avg                                      70.4                     85.2
    p50                                      69.3                     82.6
    p95                                      89.2                     114.5
    p99                                      100.5                    122.3
    p99.9                                    116.3                    127.3
    max                                      124.6                    127.4
  partial responses: a shard did not answer  5                        790
  answers of shards 0 to 3                   2,000 1,999 1,999 1,997  1,205 2,000 1,999 2,000
  ranker fallbacks to default scores         1                        1
  complete responses                         99.70%                   60.15%
  health gate: 99% complete                  pass                     FAIL
  NDCG@10                                    0.9133                   0.8545
The first partial response of run 10, with the time of each stage in ms:
  request "beowulf"          101.9
    fan-out to the shards    60.0
      shard 0                60.0   deadline passed, its records are left out
      shard 1                12.7
      shard 2                21.2
      shard 3                15.6
    first-phase merge        0.9
    second phase, ranker-v3  40.6
    business rules           0.4
With its 20 warm-up responses counted, run 1 would report a p99 of 104.0 ms, not 100.5 ms.
Runs that fail the gate: 4, 5, 10. 7 of the 10 runs pass. The spread of their NDCG@10 is 0.09%.

== 5. Noise floor: is the difference larger than the noise? ==
The same 10 baseline runs on the quiet cluster, which runs no other job. NDCG@10 of each run:
  0.9136  0.9140  0.9135  0.9134  0.9136  0.9135  0.9140  0.9138  0.9136  0.9137
  spread, (max - min) / mean: 0.07%. 10 of the 10 runs pass the health gate.

The candidate against the baseline on the fresh sample, in 8 pairs of runs: A, C, A, C, ...
Change from run A to run C of each pair:
  NDCG@10, quiet cluster   -1.57%  -1.58%  -1.49%  -1.55%  -1.51%  -1.54%   -1.49%  -1.54%
  NDCG@10, shared cluster  -1.40%  -1.53%  -1.54%  -1.54%  -1.63%  -5.15%*  -1.56%  +2.66%*
  p95 ms, quiet cluster    +0.11%  +1.91%  -0.44%  +0.11%  +0.00%  -1.34%   +0.90%  +0.79%
  * a run of this pair failed the health gate

Delta is the mean change of the 8 pairs. The 95% CI is a Student's t interval over the 8 changes.
Minimum effect: 0.5%. Every comparison is against the baseline.
  change         query set  cluster  metric   delta   95% CI            verdict
  no change      fresh      quiet    NDCG@10  +0.00%  [-0.03%, +0.02%]  noise
  rebuilt index  fresh      quiet    NDCG@10  -0.01%  [-0.05%, +0.02%]  noise
  candidate      static     quiet    NDCG@10  +1.24%  [+1.20%, +1.27%]  signal
  candidate      fresh      quiet    NDCG@10  -1.54%  [-1.56%, -1.51%]  signal
  candidate      fresh      quiet    p95 ms   +0.26%  [-0.56%, +1.07%]  inconclusive
  candidate      fresh      shared   NDCG@10  -       -                 not trusted
  not trusted: pair 6, run C: 74.65% of its responses are complete

Exact parity: two runs of the baseline, and the rebuilt index that should change nothing
  1,986 responses are complete in all 3 runs. The other 14 are left out.
  responses that differ:
  ignored in the comparison                            baseline run 1 and run 2  baseline and rebuilt index
  nothing                                              1,984                     1,982
  took_ms                                              1,037                     1,123
  took_ms, copies_available                            0                         357
  took_ms, copies_available, the order of the results  0                         0
  mean NDCG@10: baseline 0.9140, rebuilt index 0.9137

== 6. Stage trace: which stage lost the right result? ==
The 3 queries that lose the most NDCG@10 from baseline to candidate, fresh sample:
  query                            requests  baseline  candidate
  the war of the worlds            27        0.8159    0.0000
  the invisible man                24        0.6804    0.0000
  the war of the worlds audiobook  3         0.8159    0.0000

The trace of the candidate for "the war of the worlds":
  shards answered: 4 of 4. second phase: ranker-v3, fallback to default scores: no.
  business rules fired: available_now on 7 records.
  boundary              alive  per shard  dropped on the way in
  shard collection      18     6+4+4+4
  fan-out               18     6+4+4+4
  first-phase merge     17     6+4+4+3    1 (duplicate)
  first-phase reorder   12     4+4+3+1    5 (first-phase cutoff)
  second-phase sort     10     4+3+2+1    2 (second-phase cutoff)
  second-phase reorder  10     4+3+2+1
  final page            10     4+3+2+1
  dropped at first-phase merge: b056 War and Peace (print) from shard 3, duplicate: same record also came from shard 0
Where is b439 The War of the Worlds (ebook), grade 3?
  boundary              baseline                                         candidate
  shard collection      rank 1 of 6 on shard 0                           rank 6 of 6 on shard 0
  fan-out               rank 1 of 6 on shard 0                           rank 6 of 6 on shard 0
  first-phase merge     rank 1                                           rank 16
  first-phase reorder   rank 1                                           DROPPED: first-phase cutoff (rank 16 > top 12)
  second-phase sort     rank 1                                           not reached
  second-phase reorder  rank 1 (available_now +0.05, new_arrival +0.03)  not reached
  final page            rank 1 (available_now +0.05, new_arrival +0.03)  not reached
First-phase scores of the candidate at that cutoff, words x popularity:
  rank 1   b056 War and Peace (print)                     1,800 checkouts  1.0 x 10.82 = 10.82  kept
  rank 12  b088 History of the Peloponnesian War (ebook)  208 checkouts    1.0 x 7.71 = 7.71    kept, the last one
  rank 16  b439 The War of the Worlds (ebook)             6 checkouts      2.0 x 3.00 = 6.00    dropped
The same question on the baseline, for other requests of the fresh sample.
The first boundary that loses a relevant record, or moves it down:
  "mcbeth", b385 Macbeth (print), grade 3
    shard collection: not matched
  "coming of age", b251 Adventures of Huckleberry Finn (print), grade 3
    fan-out: DROPPED: shard cutoff (rank 9 > top 8 on shard 2)
  "jane austen", b003 Pride and Prejudice (large print), grade 3
    second-phase sort: DROPPED: second-phase cutoff (rank 11 > top 10)
  "a christmas carol", b042 A Christmas Carol (ebook), grade 3
    second-phase reorder: rank 3, behind b044 (available_now +0.05)
    b044 is A Christmas Carol (audiobook), grade 2
  "beowulf" while shard 0 did not answer, in run 10 of section 4, b374 Beowulf (audiobook), grade 2
    shard collection: not collected: a shard that did not answer may hold it
A wider query. Each stored list is capped at 4,096 bytes:
  "the war of the worlds audiobook", shard collection: 118 alive, per shard 34+30+28+26.
  the list of those records: not captured (11,986 bytes).
  b439 The War of the Worlds (ebook) at that boundary: unknown (not captured).

== 7. Fix: does the repair hold? ==
The fix scores the first phase by words, then popularity. Popularity orders only the records that have the same word score.
  NDCG@10 of "the war of the worlds": 0.8159 with the baseline, 0.0000 with the candidate, 0.8159 with the fix
  change  query set  cluster  metric   delta   95% CI            verdict
  fix     fresh      quiet    NDCG@10  +1.01%  [+0.98%, +1.04%]  signal
  fix     fresh      quiet    p95 ms   +0.20%  [-1.21%, +1.61%]  inconclusive
```

The output is the same on every run. It was checked on Python 3.10.22, 3.11.18, 3.12.3, 3.13.18, and 3.14.11.

## Use the toolkit on your own system

`sampling.py`, `metrics.py`, `health.py`, `noise.py`, and `stage_trace.py` import only the standard library, and none of them imports another file of this folder. Copy the ones that you need.

This example scores one page and classifies the changes of eight pairs of runs:

```python
from metrics import hit_at_k, ndcg_at_k, wrp_at_k
from noise import interval, verdict

page = [0, 3, 0, 1]  # the grade of each result, from rank 1
labels = [3, 2, 1]  # the grade of every labeled record of the query
print("Hit@10:", hit_at_k(page, 10))
print("WRP@10:", round(wrp_at_k(page, 10), 4))
print("NDCG@10:", round(ndcg_at_k(page, labels, 10), 4))

changes = [-1.6, -1.4, -1.5, -1.7, -1.5, -1.6, -1.4, -1.5]  # percent, one per pair
mean, low, high = interval(changes)
print(f"{mean:+.2f}% [{low:+.2f}%, {high:+.2f}%] {verdict(changes)}")
print(verdict([0.1, -0.2, 0.0, 0.2, -0.1, 0.1, 0.0, -0.1]))
print(verdict([2.0, -1.0, 0.5, 1.5, -0.5, 1.0, 0.0, 2.5]))
```

The example prints these lines:

```text
Hit@10: 1
WRP@10: 1.75
NDCG@10: 0.5161
-1.52% [-1.61%, -1.44%] signal
noise
inconclusive
```

This example records a trace of three boundaries and asks what happened to one record. It stores the trace twice, with a large cap and with a small cap on the size of each list:

```python
from stage_trace import Dropped, Kept, Snapshot, fate, store

trace = (
    Snapshot("merge", kept=(Kept("a", 0, 1, 9.0), Kept("b", 1, 2, 6.0))),
    Snapshot(
        "cutoff",
        kept=(Kept("a", 0, 1, 9.0),),
        dropped=(Dropped("b", 1, 2, 6.0, "cutoff", "rank 2 > top 1"),),
    ),
    Snapshot("page", kept=(Kept("a", 0, 1, 9.0),)),
)
for max_bytes in (4096, 16):
    print(f"lists of at most {max_bytes} bytes:")
    for boundary, answer in fate(store(trace, max_bytes), "b"):
        print(f"  {boundary}: {answer}")
```

The example prints these lines:

```text
lists of at most 4096 bytes:
  merge: rank 2
  cutoff: DROPPED: cutoff (rank 2 > top 1)
  page: not reached
lists of at most 16 bytes:
  merge: unknown (not captured)
  cutoff: unknown (not captured)
  page: unknown (not captured)
```

With the small cap, `store` replaces each list by a marker. `fate` then answers "unknown". It does not answer "not matched", because a list that was not captured is not an empty list.

To adapt the rest:

- Give `sample_requests` your request log in time order. Each request needs the attributes `minute`, `traffic`, `use_case`, `client`, and `took_ms`.
- Give `health` the responses of one run. Each response needs the attributes `status`, `took_ms`, `shards_answered`, and `fallback`.
- Take one `Snapshot` at each boundary of your pipeline, with every `Dropped` record and its reason. Record the trace while the query runs. Do not rebuild it afterward from the results.
- Give `compare` two functions that each run one system once and return its value and a complaint. The complaint is an empty string for a healthy run.

## Check an article against the demo

`verify_article.py` checks a Markdown article that quotes this demo:

```bash
python3 book_library/verify_article.py path/to/article.md
```

The script runs the walkthrough and fails if a check does not hold:

- Each `text` block is a run of whole lines of the output, byte for byte.
- Each `python` block is a run of whole lines of one source file, byte for byte.
- Each `bash` block holds only commands of this folder that can run as written.
- The article has no other kind of code block. A fence is three backticks at the start of a line. The script rejects a fence inside a quote or a list item, a `~~~` fence, a line that Markdown renders as indented code, and an HTML tag.
- Each number in the prose is a number that the walkthrough printed. A number with a sign, such as `-1.54%`, was printed with that sign. A number in words, such as "twenty-nine" or "thirteenth", is checked too.
- Each other word with a digit, such as `NDCG@10`, and each code span is in the output or in a source file of the demo.
- The text is printable ASCII. It has no phrase from a list of filler phrases, no placeholder, no HTML, no hyphen that stands alone as a dash, no link to another site, and no link with a title.
- The prose has 2,200 to 2,800 words. The prose is the article without its blocks, and the script reports the words in the blocks apart. A word is a run of characters that has a letter or a digit.
- The article ends with the author's bio. Figure 1 has alt text, and its caption is right after the image.

The script proves that each number of the prose is in the output. It cannot prove that the sentence around the number is true. A sentence that gives the right number to the wrong comparison passes. To check the sentences, add `--claims`. The script then prints each sentence that has a number, next to the output lines that print those numbers.

The article is not a file of this repository. Pass the path of your copy.

## Run the tests

```bash
python3 -m unittest discover -s book_library/tests
```

Each module has a test file of its own. `tests/test_walkthrough.py` runs the real command and checks the statements of the article against the code. It also checks the output, the examples, and the file list of this README.

The tests of the earlier demo in `examples/` have their own command, which is in the README of the repository root.

## What the demo cannot show

- The intervals assume that the changes of the pairs are independent and roughly normal. With 8 pairs, one outlier moves the interval a lot.
- The runs alternate A, C, A, C. A steady drift then moves every C by one step against its A. The order A, C, C, A cancels a steady drift.
- The health gate makes a whole comparison "not trusted" after one unhealthy run. It does not drop that run and go on, because a candidate that causes the timeouts would then look healthy.
- The gate reads one number, the share of complete responses. A real gate also needs a limit on the latency and on the error rate of each run.
- The labels follow one rule, so the raters agree more than people do. Real labels also miss records. Here every relevant record has a label.
- WRP has more than one definition. This code adds `grade / rank` for each of the first k results, and it does not normalize the sum.
- A trace is a list of boundaries in one fixed order. A pipeline that branches needs a tree.
- `fate` assumes that the trace is complete: a record that is alive at one boundary is kept or dropped at the next. It answers "missing" when it can see that this rule is broken.
- When a shard did not answer, the trace cannot say which records that shard holds. `fate` then answers "not collected" for every record that no other shard returned, also for a record that matches no query word.

## Files

```text
README.md
catalog.py              The 450 catalog records and the shard of each.
pipeline.py             The search pipeline. It takes a snapshot at each boundary.
stage_trace.py          The trace: snapshots, the stored form, fate(), and funnel().
sampling.py             A query set from a request log.
metrics.py              Hit@k, WRP@k, NDCG@k, overlap, parity, and the judge cache.
health.py               Latency, failures, and degraded responses of a run.
noise.py                Alternating runs, the interval, and the four verdicts.
simulate.py             The simulated request log, raters, and clusters.
harness.py              Runs a query set through a system and scores the run.
walkthrough.py          Prints every number of the article.
verify_article.py       Checks an article against the walkthrough.
pipeline_figure.py      Draws pipeline.svg from the code.
pipeline.svg            Figure 1 of the article.
tests/test_catalog.py
tests/test_pipeline.py
tests/test_stage_trace.py
tests/test_sampling.py
tests/test_metrics.py
tests/test_health.py
tests/test_noise.py
tests/test_simulate.py
tests/test_harness.py
tests/test_walkthrough.py
tests/test_verify_article.py
```
