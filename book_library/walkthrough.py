"""Evaluate the search of a book library, find a regression, and trace it to a stage.

    python3 book_library/walkthrough.py              every section
    python3 book_library/walkthrough.py trace fix    only the sections named

The readers, the raters, and the clusters are simulated with fixed seeds, so
the output is the same on every run. The second-phase ranker and the LLM
judge are fixed rules that stand in for models. The search pipeline, the
sampling, the metrics, the statistics, and the stage trace are real code
that runs.
"""

from __future__ import annotations

import math
import random
import re
import sys
from collections import Counter
from functools import cache

import harness
import noise
import simulate
from catalog import BY_ID, CATALOG, NEW_COLLECTION, SHARDS, WORKS
from harness import HIT, NDCG, P95, WRP, K, Measured, compare_systems, grades, labels
from health import COMPLETE_GATE, is_complete, latency
from metrics import JudgeCache, differing, jaccard
from noise import MIN_EFFECT, NOT_TRUSTED, Comparison, spread
from pipeline import (
    RANKER,
    WORDS_THEN_POPULARITY,
    WORDS_X_POPULARITY,
    YESTERDAY,
    Config,
    search,
)
from sampling import EmptySampleError, Sample, draw_positions, sample_requests
from simulate import NOW_HOUR, QUIET, SHARED, STATIC_EXPORT_HOUR, Environment
from stage_trace import fate, funnel, not_captured, store

BASELINE = Config("baseline")
CANDIDATE = Config("candidate", first_phase=WORDS_X_POPULARITY)
FIX = Config("fix", first_phase=WORDS_THEN_POPULARITY)
REBUILT = Config("rebuilt index", availability=YESTERDAY)
UNCHANGED = Config("baseline again")

EXAMPLE = "the war of the worlds"
SAMPLE_SIZE = 2000
NOISE_RUNS = 10
PAIRS = 8
SUCCESS_GATE = 0.999
TRACE_VALUE_CAP = 4096
NOW = NOW_HOUR * 60
UNRELIABLE_FIELDS = ("took_ms", "copies_available")

# Requests of the fresh sample where the baseline loses a record of grade 3,
# or moves it down, each at another stage: the query and the record.
OTHER_STAGES = (
    ("mcbeth", "b385"),
    ("coming of age", "b251"),
    ("jane austen", "b003"),
    ("a christmas carol", "b042"),
)


def table(rows: list[tuple], indent: str = "  ") -> list[str]:
    """Format rows as left-aligned columns, two spaces apart."""
    cells = [[str(cell) for cell in row] for row in rows]
    widths = [max(len(row[column]) for row in cells) for column in range(len(cells[0]))]
    return [
        indent
        + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in cells
    ]


def percent(value: float) -> str:
    """Format a change in percent with its sign. Zero has the sign +."""
    return f"{round(value, 2) + 0.0:+.2f}%"


@cache
def fresh() -> Sample:
    """The query set that is drawn from the last 2 hours of the log."""
    return sample_requests(simulate.request_log(), NOW, size=SAMPLE_SIZE)


@cache
def static() -> Sample:
    """The query set that someone exported 30 days ago and never refreshed."""
    log = simulate.requests_between(STATIC_EXPORT_HOUR - 2, STATIC_EXPORT_HOUR)
    return sample_requests(log, STATIC_EXPORT_HOUR * 60, size=SAMPLE_SIZE)


def queries(sample: Sample) -> tuple[str, ...]:
    return tuple(request.query for request in sample.requests)


def about_new_collection(query: str) -> bool:
    target = simulate.INTENTS[query].target
    return target in {title for title, *_ in NEW_COLLECTION} or target.endswith("wells")


def name_of(book_id: str) -> str:
    return f"{book_id} {BY_ID[book_id].label}"


def page_ndcg(config: Config, text: str) -> float:
    """Return NDCG@10 of the page that a system returns when nothing times out."""
    return harness.page_scores(text, search(config, text).page)[NDCG]


def clean_scores(config: Config, texts: tuple[str, ...]) -> dict[str, float]:
    """Score a system on a query set when nothing times out."""
    pages = [harness.page_scores(text, search(config, text).page) for text in texts]
    return {
        metric: sum(page[metric] for page in pages) / len(pages) for metric in pages[0]
    }


@cache
def biggest_losses() -> tuple[tuple[str, int], ...]:
    """Return each query of the fresh sample with its count of requests.

    The query whose requests lose the most NDCG@10 from baseline to candidate
    comes first.
    """
    counts = Counter(queries(fresh()))

    def loss(text: str) -> float:
        return counts[text] * (page_ndcg(CANDIDATE, text) - page_ndcg(BASELINE, text))

    ordered = sorted(counts, key=lambda text: (loss(text), text))
    return tuple((text, counts[text]) for text in ordered)


def intro() -> list[str]:
    new = [book for book in CATALOG if book.is_new]
    systems = (
        (BASELINE, "in production"),
        (CANDIDATE, "the ranking change under test"),
        (FIX, "the repair of section 7"),
        (REBUILT, "an index change: yesterday's count of available copies"),
    )
    pipeline = (
        f"Pipeline: each shard returns its top {BASELINE.shard_keep},"
        f" the first phase keeps {BASELINE.first_phase_keep},"
        f" the second phase keeps {BASELINE.second_phase_keep},"
        f" the page shows {BASELINE.page_size}."
    )
    return [
        "Book library search: an evaluation walkthrough",
        "The readers, the raters, and the clusters are simulated with fixed seeds.",
        f"The second-phase ranker, {RANKER}, and the LLM judge are fixed rules"
        + " that stand in for models.",
        "",
        f"Catalog: {len(CATALOG)} records of {len(WORKS + NEW_COLLECTION)} works"
        + f" on {SHARDS} shards.",
        f"New: {len(new)} records of {len(NEW_COLLECTION)} works by {new[0].author},"
        + f" added {new[0].added_days_ago} days ago.",
        pipeline,
        "Systems:",
        *table(
            [
                (config.name, f"first-phase score: {config.first_phase}", note)
                for config, note in systems
            ]
        ),
    ]


def dataset() -> list[str]:
    log = simulate.request_log()
    traffic = Counter(request.traffic for request in log)
    drawn = draw_positions(len(log), SAMPLE_SIZE, random.Random(0))
    recent = sum(log[position].minute >= NOW - 120 for position in drawn)
    size = f"{SAMPLE_SIZE:,}"
    lines = [
        "== 1. Dataset: do the queries match today's traffic? ==",
        f"Request log: {len(log):,} requests over {simulate.LOG_DAYS} days"
        + f" (live {traffic['live']:,}, shadow {traffic['shadow']:,},"
        + f" replay {traffic['replay']:,})",
        "",
        f"Wrong order: draw {size} requests from the whole log, then keep the last 2 hours",
        f"  {recent} of the {size} are from the last 2 hours",
        f"Right order: keep the live search requests of the last 2 hours, then draw {size}.",
        f"A slice with fewer than {size} matches is widened to 24 hours.",
    ]
    slices = (
        ("all clients", {}),
        ("mobile", {"client": "mobile"}),
        ("slow, 120 ms or more", {"took_ms": (120, 10**9)}),
        ("speaker", {"client": "speaker"}),
    )
    rows = [("slice", "matched in 2h", "window", "matched", "drawn")]
    for name, filters in slices:
        try:
            sample = sample_requests(log, NOW, size=SAMPLE_SIZE, **filters)
        except EmptySampleError as error:
            rows.append((name, "0", "24h", "0", f"EmptySampleError: {error}"))
            continue
        narrow = sample.narrow_matched
        rows.append(
            (
                name,
                f"{sample.matched if narrow is None else narrow:,}",
                f"{sample.window_hours}h",
                f"{sample.matched:,}",
                f"{len(sample.requests):,}",
            )
        )
    lines += table(rows)

    excluded = sorted(fresh().excluded.items(), key=lambda item: -item[1])
    lines.append('Left out of the "all clients" sample, by reason:')
    lines += table([(reason, f"{count:,}") for reason, count in excluded])

    rows = [("set", "unique queries", "for the new collection", "with no results")]
    for name, sample in (("static", static()), ("fresh", fresh())):
        texts = queries(sample)
        rows.append(
            (
                name,
                len(set(texts)),
                sum(about_new_collection(text) for text in texts),
                sum(not search(BASELINE, text).page for text in texts),
            )
        )
    top, count = Counter(queries(fresh())).most_common(1)[0]
    lines += [
        "",
        "Static set (exported 30 days ago) and fresh sample (today),"
        + f" {size} requests each:",
        *table(rows),
        f'Most frequent query of the fresh sample: "{top}" ({count} requests)',
    ]
    return lines


def metrics() -> list[str]:
    votes = simulate.ratings(EXAMPLE)
    graded = labels(EXAMPLE)
    by_grade = sorted(graded, key=lambda book_id: (-graded[book_id], book_id))
    rated = [
        vote
        for text in sorted(set(queries(fresh())))
        for vote in simulate.ratings(text).values()
    ]
    split = sum(len(set(vote)) > 1 for vote in rated)
    lines = [
        "== 2. Metrics: what does the score count? ==",
        f'Labels for "{EXAMPLE}": {simulate.RATERS} raters grade each record'
        + " from 0 to 3.",
        "The label is the majority vote, or the middle grade when all"
        + f" {simulate.RATERS} raters differ.",
        *table(
            [
                (
                    name_of(book_id),
                    f"grade {graded[book_id]}",
                    f"votes {', '.join(map(str, votes[book_id]))}",
                )
                for book_id in by_grade[:3]
            ]
        ),
        f"  and {len(by_grade) - 3} more records with grade 1."
        + " Every other record has grade 0.",
        f"Fresh sample: {len(rated):,} rated pairs of a query and a record."
        + f" The raters disagreed on {split:,} ({split / len(rated):.1%}).",
        "",
        f'The page of each system for "{EXAMPLE}", as grades in rank order:',
    ]
    rows = [("system", f"grades of ranks 1 to {K}", HIT, WRP, NDCG)]
    for config in (BASELINE, CANDIDATE):
        rows.append((config.name, *scored_page(search(config, EXAMPLE).page)))
    lines += table(rows)

    rows = [("query set", "system", HIT, WRP, NDCG)]
    for name, sample in (("static", static()), ("fresh", fresh())):
        for config in (BASELINE, CANDIDATE):
            scores = clean_scores(config, queries(sample))
            rows.append(
                (
                    name,
                    config.name,
                    *(f"{scores[metric]:.4f}" for metric in (HIT, WRP, NDCG)),
                )
            )
    lines += [
        "",
        f"Mean over the {SAMPLE_SIZE:,} requests of each query set:",
        *table(rows),
    ]
    return lines + [""] + judge() + [""] + side_by_side()


def scored_page(page: tuple[str, ...]) -> tuple[str, int, str, str]:
    """Return the grades of a page for the example query, and its three scores."""
    scores = harness.page_scores(EXAMPLE, page)
    ranked = " ".join(map(str, grades(EXAMPLE, page[:K])))
    return ranked, scores[HIT], f"{scores[WRP]:.4f}", f"{scores[NDCG]:.4f}"


def stand_in_judge(prompt: str, query: str, document: str) -> dict[str, object]:
    """Grade by the rule of the raters. A real judge sends the prompt to a model here."""
    book = next(book for book in CATALOG if book.label == document)
    grade = simulate.rule_grade(simulate.INTENTS[query], book)
    reasons = (
        "shares a word with the query and nothing else",
        "related to the query, but not the work that it names",
        "the work that the query names, in another format",
        "the work that the query names",
    )
    return {"grade": grade, "why": reasons[grade]}


def judge() -> list[str]:
    pages = [search(config, EXAMPLE).page for config in (BASELINE, CANDIDATE)]
    pairs = list(
        dict.fromkeys(
            (EXAMPLE, BY_ID[book_id].label) for page in pages for book_id in page
        )
    )
    answers = JudgeCache(
        "judge-model-2026-01", "Grade 0 to 3 and say why. (v2)", stand_in_judge
    )
    first = [answers.judge(*pair) for pair in pairs]
    first_calls = answers.calls
    second = [answers.judge(*pair) for pair in pairs]
    second_calls = answers.calls - first_calls
    saved = len(answers.answers)
    answers.prompt = "Grade 0 to 3 and say why. (v3)"
    for pair in pairs:
        answers.judge(*pair)
    third_calls = answers.calls - first_calls - second_calls
    same = "yes" if first == second else "no"
    lines = [
        f'LLM judge for "{EXAMPLE}". A rule stands in for the model call.',
        f"  {len(pairs)} pairs of the query and a record. first pass: {first_calls} calls.",
        f"  second pass: {second_calls} calls, {saved} answers from the cache,"
        + f" same grades: {same}.",
        f"  after an edit of the prompt: {third_calls} calls,"
        + " because the prompt is part of the cache key.",
    ]
    for position in (0, 2):
        answer = first[position]
        lines.append(
            f"  {pairs[position][1]}: grade {answer['grade']}, {answer['why']}"
        )
    return lines


def side_by_side() -> list[str]:
    """Compare the pages of two systems for the same requests, without labels."""
    texts = queries(fresh())
    runs = [
        simulate.execute(config, texts, QUIET, "side by side")
        for config in (BASELINE, CANDIDATE)
    ]
    rates = [
        sum(response.status == simulate.OK for response in run.responses) / len(texts)
        for run in runs
    ]
    overlaps: dict[str, list[float]] = {}
    for before, after in zip(runs[0].responses, runs[1].responses):
        overlaps.setdefault(before.query, []).append(jaccard(before.page, after.page))
    means = {text: sum(values) / len(values) for text, values in overlaps.items()}
    mean = sum(sum(values) for values in overlaps.values()) / len(texts)
    gate = "pass" if min(rates) >= SUCCESS_GATE else "FAIL"
    least = sorted(means, key=lambda text: (means[text], text))
    rows = [("", "query", "overlap", f"{NDCG} baseline", f"{NDCG} candidate")]
    for text in least[:3]:
        before, after = page_ndcg(BASELINE, text), page_ndcg(CANDIDATE, text)
        rows.append(("", text, f"{means[text]:.4f}", f"{before:.4f}", f"{after:.4f}"))
    worst = biggest_losses()[0][0]
    return [
        "Side by side without labels: baseline and candidate, fresh sample, quiet cluster",
        f"  success rate: baseline {rates[0]:.2%}, candidate {rates[1]:.2%},"
        + f" gate {SUCCESS_GATE:.1%}: {gate}",
        f"  mean Jaccard overlap of the two top {K} pages: {mean:.4f}",
        "  the 3 queries with the least overlap:",
        *table(rows),
        f'  "{worst}", the query that loses the most {NDCG}: overlap'
        + f" {means[worst]:.4f}, number {least.index(worst) + 1} of {len(least)}"
        + " by least overlap",
    ]


def parity() -> list[str]:
    """Compare the responses of systems that should return the same pages."""
    texts = queries(fresh())
    runs = [
        simulate.execute(config, texts, QUIET, f"parity, {name}")
        for name, config in (
            ("baseline, run 1", BASELINE),
            ("baseline, run 2", BASELINE),
            ("rebuilt index", REBUILT),
        )
    ]
    complete = [
        position
        for position, responses in enumerate(zip(*(run.responses for run in runs)))
        if all(map(is_complete, responses))
    ]
    first, second, rebuilt = (
        [body[position] for position in complete]
        for body in map(simulate.payloads, runs)
    )
    fields = ", ".join(UNRELIABLE_FIELDS)
    rows = [
        (
            "ignored in the comparison",
            "baseline run 1 and run 2",
            "baseline and rebuilt index",
        )
    ]
    for name, ignore, ignore_order in (
        ("nothing", (), False),
        (UNRELIABLE_FIELDS[0], UNRELIABLE_FIELDS[:1], False),
        (fields, UNRELIABLE_FIELDS, False),
        (f"{fields}, the order of the results", UNRELIABLE_FIELDS, True),
    ):
        rows.append(
            (
                name,
                f"{len(differing(first, second, ignore, ignore_order)):,}",
                f"{len(differing(first, rebuilt, ignore, ignore_order)):,}",
            )
        )
    means = [clean_scores(config, texts)[NDCG] for config in (BASELINE, REBUILT)]
    return [
        "Exact parity: two runs of the baseline, and the rebuilt index"
        + " that should change nothing",
        f"  {len(complete):,} responses are complete in all 3 runs."
        + f" The other {len(texts) - len(complete)} are left out.",
        "  responses that differ:",
        *table(rows),
        f"  mean {NDCG}: baseline {means[0]:.4f}, rebuilt index {means[1]:.4f}",
    ]


def intuition() -> list[str]:
    graded = labels(EXAMPLE)
    novel = min(book_id for book_id, grade in graded.items() if grade == 3)
    related = min(book_id for book_id, grade in graded.items() if grade == 1)
    filler = [
        book_id for book_id in search(CANDIDATE, EXAMPLE).page if book_id not in graded
    ]
    bad = filler[:4] + [related] + filler[4:] + [novel]
    fix_a = [related] + filler + [novel]
    fix_b = filler[:2] + [novel] + filler[2:4] + [related] + filler[4:]

    def rank(page: list[str], book_id: str) -> int:
        return page.index(book_id) + 1

    pages = (("bad page", bad), ("fix A", fix_a), ("fix B", fix_b))
    rows = [("", "to WRP: grade / rank", "to DCG: (2^grade - 1) / log2(rank + 1)")]
    for grade, position in ((1, 1), (3, 3), (1, 5), (1, 6)):
        gain, discount = 2**grade - 1, math.log2(position + 1)
        rows.append(
            (
                f"grade {grade} at rank {position}",
                f"{grade} / {position} = {grade / position:.4f}",
                f"{gain} / {discount:.4f} = {gain / discount:.4f}",
            )
        )
    below = f"0, below the page of {K}"
    rows.append((f"grade 3 at rank {rank(bad, novel)}", below, below))
    return [
        "== 3. Metric intuition: what does the metric reward? ==",
        f'One bad page for "{EXAMPLE}", and two ways to improve it:',
        *table(
            [
                (
                    "bad page",
                    f"rank {rank(bad, related)} is {BY_ID[related].label}, grade 1.",
                ),
                ("", f"rank {rank(bad, novel)} is {BY_ID[novel].label}, grade 3."),
                ("", "Every other rank has grade 0."),
                (
                    "fix A",
                    f"moves the grade 1 record from rank {rank(bad, related)}"
                    + f" to rank {rank(fix_a, related)}.",
                ),
                (
                    "fix B",
                    f"moves the grade 3 record from rank {rank(bad, novel)}"
                    + f" to rank {rank(fix_b, novel)}."
                    + f" The grade 1 record moves down to rank {rank(fix_b, related)}.",
                ),
            ]
        ),
        *table(
            [
                ("page", f"grades of ranks 1 to {K}", HIT, WRP, NDCG),
                *((name, *scored_page(tuple(page))) for name, page in pages),
            ]
        ),
        "What one record adds:",
        *table(rows),
    ]


def noise_runs(environment: Environment) -> list[Measured]:
    """Run the baseline on the fresh sample several times on one cluster."""
    texts = queries(fresh())
    return [
        harness.measure(BASELINE, texts, environment, f"noise floor, run {number}")
        for number in range(1, NOISE_RUNS + 1)
    ]


def experiment(name: str, set_name: str, environment: Environment) -> str:
    """Name the runs of one comparison, so that each comparison has its own runs."""
    return f"{name}, {set_name} set, {environment.name}"


def comparison(
    name: str,
    candidate: Config,
    set_name: str,
    environment: Environment,
    metric: str = NDCG,
) -> Comparison:
    """Compare a system with the baseline on the static set or the fresh sample."""
    sample = {"static": static, "fresh": fresh}[set_name]()
    return compare_systems(
        BASELINE,
        candidate,
        queries(sample),
        environment,
        experiment(name, set_name, environment),
        metric,
        PAIRS,
    )


def pair_changes(environment: Environment, metric: str = NDCG) -> list[str]:
    """Return the change in a metric of each pair of the candidate comparison.

    The pairs are the ones that comparison() reads for the candidate on the
    fresh sample. A pair with a run that failed the health gate has a *
    after its change.
    """
    texts = queries(fresh())
    name = experiment("candidate", "fresh", environment)
    cells = []
    for pair in range(1, PAIRS + 1):
        a, c = (
            harness.pair_run(config, texts, environment, name, pair, side)
            for config, side in ((BASELINE, "A"), (CANDIDATE, "C"))
        )
        healthy = a.health.passes and c.health.passes
        change = noise.change(a.values[metric], c.values[metric])
        cells.append(percent(change) + ("" if healthy else "*"))
    return cells


def verdict_table(cases: list[tuple]) -> list[str]:
    """Compare each case with the baseline and give one row per verdict."""
    rows = [("change", "query set", "cluster", "metric", "delta", "95% CI", "verdict")]
    reasons = []
    for name, candidate, set_name, environment, metric in cases:
        result = comparison(name, candidate, set_name, environment, metric)
        delta, interval = "-", "-"
        if result.verdict == NOT_TRUSTED:
            reasons.append(f"  {NOT_TRUSTED}: {result.reason}")
        else:
            delta = percent(result.mean)
            interval = f"[{percent(result.low)}, {percent(result.high)}]"
        cluster = environment.name.split()[0]
        rows.append((name, set_name, cluster, metric, delta, interval, result.verdict))
    return table(rows) + reasons


def system_health() -> list[str]:
    runs = noise_runs(SHARED)
    scores = [run.values[NDCG] for run in runs]
    shown = (0, scores.index(min(scores)))
    worst = shown[1] + 1
    rows = [("", *(f"run {index + 1}" for index in shown))]

    def row(name: str, value) -> None:
        rows.append((name, *(value(runs[index]) for index in shown)))

    row("requests", lambda run: f"{run.health.requests:,}")
    row("timed out", lambda run: run.health.timed_out)
    row(
        "latency of the successes in ms: count",
        lambda run: f"{run.health.latency.count:,}",
    )
    for name, field in (
        ("avg", "avg"),
        ("p50", "p50"),
        ("p95", "p95"),
        ("p99", "p99"),
        ("p99.9", "p999"),
        ("max", "max"),
    ):
        row(
            f"  {name}",
            lambda run, field=field: f"{getattr(run.health.latency, field):.1f}",
        )
    row("partial responses: a shard did not answer", lambda run: run.health.partial)
    row(
        f"answers of shards 0 to {SHARDS - 1}",
        lambda run: " ".join(f"{count:,}" for count in run.health.shard_answers),
    )
    row("ranker fallbacks to default scores", lambda run: run.health.fallbacks)
    row("complete responses", lambda run: f"{run.health.complete_rate:.2%}")
    row(
        f"health gate: {COMPLETE_GATE:.0%} complete",
        lambda run: "pass" if run.health.passes else "FAIL",
    )
    row(NDCG, lambda run: f"{run.values[NDCG]:.4f}")

    texts = queries(fresh())
    run = simulate.execute(BASELINE, texts, SHARED, f"noise floor, run {worst}")
    partial = next(
        response for response in run.responses if not all(response.shards_answered)
    )
    tree = [
        (f'request "{partial.query}"', f"{partial.took_ms:.1f}", ""),
        ("  fan-out to the shards", f"{max(partial.shard_ms):.1f}", ""),
    ]
    for shard, (took, answered) in enumerate(
        zip(partial.shard_ms, partial.shards_answered)
    ):
        note = "" if answered else "deadline passed, its records are left out"
        tree.append((f"    shard {shard}", f"{took:.1f}", note))
    note = "deadline passed, default scores used" if partial.fallback else ""
    tree += [
        ("  first-phase merge", f"{partial.merge_ms:.1f}", ""),
        (f"  second phase, {RANKER}", f"{partial.ranker_ms:.1f}", note),
        ("  business rules", f"{partial.rules_ms:.1f}", ""),
    ]

    first = simulate.execute(BASELINE, texts, SHARED, "noise floor, run 1")
    counted = latency(
        [
            response.took_ms
            for response in first.warmup + first.responses
            if response.status == simulate.OK
        ]
    )
    failed = [str(index + 1) for index, run in enumerate(runs) if not run.health.passes]
    healthy = [run.values[NDCG] for run in runs if run.health.passes]
    return [
        "== 4. System health: was each run healthy? ==",
        f"The same baseline, the same {SAMPLE_SIZE:,} requests, {NOISE_RUNS} runs"
        + f" on the {SHARED.name}. {NDCG} of each run:",
        "  " + "  ".join(f"{score:.4f}" for score in scores),
        f"  spread, (max - min) / mean: {spread(scores):.2f}%",
        "",
        f"The health record of run 1 and of run {worst}."
        + f" Each run has {runs[0].health.requests:,} requests"
        + f" after {runs[0].health.warmup_skipped} warm-up responses.",
        "A response is complete when the request succeeded, every shard answered,"
        + " and the ranker met its deadline.",
        "A ranker that misses its deadline falls back to default scores.",
        *table(rows),
        f"The first partial response of run {worst}, with the time of each stage in ms:",
        *table(tree),
        f"With its {len(first.warmup)} warm-up responses counted, run 1 would report"
        + f" a p99 of {counted.p99:.1f} ms, not {runs[0].health.latency.p99:.1f} ms.",
        f"Runs that fail the gate: {', '.join(failed)}."
        + f" {len(healthy)} of the {NOISE_RUNS} runs pass."
        + f" The spread of their {NDCG} is {spread(healthy):.2f}%.",
    ]


def noise_floor() -> list[str]:
    runs = noise_runs(QUIET)
    scores = [run.values[NDCG] for run in runs]
    passed = sum(run.health.passes for run in runs)
    cases = [
        ("no change", UNCHANGED, "fresh", QUIET, NDCG),
        ("rebuilt index", REBUILT, "fresh", QUIET, NDCG),
        ("candidate", CANDIDATE, "static", QUIET, NDCG),
        ("candidate", CANDIDATE, "fresh", QUIET, NDCG),
        ("candidate", CANDIDATE, "fresh", QUIET, P95),
        ("candidate", CANDIDATE, "fresh", SHARED, NDCG),
    ]
    pairs = (
        (NDCG, QUIET),
        (NDCG, SHARED),
        (P95, QUIET),
    )
    return [
        "== 5. Noise floor: is the difference larger than the noise? ==",
        f"The same {NOISE_RUNS} baseline runs on the {QUIET.name},"
        + f" which runs no other job. {NDCG} of each run:",
        "  " + "  ".join(f"{score:.4f}" for score in scores),
        f"  spread, (max - min) / mean: {spread(scores):.2f}%."
        + f" {passed} of the {NOISE_RUNS} runs pass the health gate.",
        "",
        f"The candidate against the baseline on the fresh sample, in {PAIRS} pairs"
        + " of runs: A, C, A, C, ...",
        "Change from run A to run C of each pair:",
        *table(
            [
                (f"{metric}, {environment.name}", *pair_changes(environment, metric))
                for metric, environment in pairs
            ]
        ),
        "  * a run of this pair failed the health gate",
        "",
        f"Delta is the mean change of the {PAIRS} pairs."
        + f" The 95% CI is a Student's t interval over the {PAIRS} changes.",
        f"Minimum effect: {MIN_EFFECT}%. Every comparison is against the baseline.",
        *verdict_table(cases),
        "",
        *parity(),
    ]


def stage_trace() -> list[str]:
    rows = [("query", "requests", "baseline", "candidate")]
    for text, count in biggest_losses()[:3]:
        before, after = page_ndcg(BASELINE, text), page_ndcg(CANDIDATE, text)
        rows.append((text, count, f"{before:.4f}", f"{after:.4f}"))
    lines = [
        "== 6. Stage trace: which stage lost the right result? ==",
        f"The 3 queries that lose the most {NDCG} from baseline to candidate,"
        + " fresh sample:",
        *table(rows),
    ]

    target = min(book_id for book_id, grade in labels(EXAMPLE).items() if grade == 3)
    traces = {
        config.name: store(search(config, EXAMPLE).trace, TRACE_VALUE_CAP)
        for config in (BASELINE, CANDIDATE)
    }
    candidate = traces[CANDIDATE.name]
    fan_out, merge, reorder, second, rules = candidate[1:6]
    fallback = "yes" if second["notes"]["fallback"] else "no"
    fired = ", ".join(
        f"{name} on {count} records"
        for name, count in rules["notes"]["rules fired"].items()
    )
    lines += [
        "",
        f'The trace of the candidate for "{EXAMPLE}":',
        f"  shards answered: {fan_out['notes']['shards answered']}"
        + f" of {fan_out['notes']['shards selected']}."
        + f" second phase: {second['notes']['model']},"
        + f" fallback to default scores: {fallback}.",
        f"  business rules fired: {fired}.",
    ]
    rows = [("boundary", "alive", "per shard", "dropped on the way in")]
    for boundary, total, per_source, reasons in funnel(candidate):
        per_shard = "+".join(
            str(per_source.get(str(shard), 0)) for shard in range(SHARDS)
        )
        dropped = ", ".join(f"{count} ({reason})" for reason, count in reasons.items())
        rows.append((boundary, total, per_shard, dropped))
    lines += table(rows)
    for row in merge["dropped"]:
        lines.append(
            f"  dropped at {merge['boundary']}: {name_of(row['id'])}"
            + f" from shard {row['source']}, {row['reason']}: {row['detail']}"
        )

    stories = [fate(traces[config.name], target) for config in (BASELINE, CANDIDATE)]
    rows = [("boundary", "baseline", "candidate")]
    rows += [
        (boundary, before, after) for (boundary, before), (_, after) in zip(*stories)
    ]
    lines += [
        f"Where is {name_of(target)}, grade {labels(EXAMPLE)[target]}?",
        *table(rows),
    ]

    merged = {row["id"]: row for row in merge["kept"]}
    cutoff = reorder["notes"]["cutoff"]
    rows = []
    for row, note in (
        (reorder["kept"][0], "kept"),
        (reorder["kept"][cutoff - 1], "kept, the last one"),
        (next(row for row in reorder["dropped"] if row["id"] == target), "dropped"),
    ):
        parts = merged[row["id"]]["parts"]
        score = f"{parts['words']:.1f} x {parts['popularity']:.2f} = {row['score']:.2f}"
        checkouts = f"{BY_ID[row['id']].checkouts:,} checkouts"
        rows.append((f"rank {row['rank']}", name_of(row["id"]), checkouts, score, note))
    lines += [
        "First-phase scores of the candidate at that cutoff,"
        + f" {reorder['notes']['score']}:",
        *table(rows),
    ]

    lines += other_stages()

    wide = f"{EXAMPLE} audiobook"
    stored = store(search(CANDIDATE, wide).trace, TRACE_VALUE_CAP)
    collection = stored[0]
    kept = collection["kept"]
    captured = "captured"
    if not_captured(kept):
        captured = f"not captured ({kept['size_bytes']:,} bytes)"
    per_shard = "+".join(map(str, collection["per_source"].values()))
    lines += [
        f"A wider query. Each stored list is capped at {TRACE_VALUE_CAP:,} bytes:",
        f'  "{wide}", {collection["boundary"]}: {collection["total"]} alive,'
        + f" per shard {per_shard}.",
        f"  the list of those records: {captured}.",
        f"  {name_of(target)} at that boundary: {fate(stored, target)[0][1]}.",
    ]
    return lines


def first_change(story: list[tuple[str, str]]) -> str:
    """Return the first boundary of a story that loses the record or moves it down.

    A boundary whose answer is "unknown" decides nothing, so the search goes on.
    """
    for boundary, answer in story:
        lost = not answer.startswith(("rank ", "unknown"))
        if lost or ", behind " in answer:
            return f"{boundary}: {answer}"
    return "on the page, and no rule moved it down"


def other_stages() -> list[str]:
    """Ask the trace of the baseline about records that other stages lose."""
    lines = [
        "The same question on the baseline, for other requests of the fresh sample.",
        "The first boundary that loses a relevant record, or moves it down:",
    ]
    for text, target in OTHER_STAGES:
        story = fate(store(search(BASELINE, text).trace, TRACE_VALUE_CAP), target)
        change = first_change(story)
        grade = labels(text)[target]
        lines += [f'  "{text}", {name_of(target)}, grade {grade}', f"    {change}"]
        for above in re.findall(r"b\d+", change.partition(", behind ")[2]):
            lines.append(
                f"    {above} is {BY_ID[above].label}, grade {labels(text).get(above, 0)}"
            )

    run = simulate.execute(
        BASELINE, queries(fresh()), SHARED, f"noise floor, run {NOISE_RUNS}"
    )
    partial = next(
        response for response in run.responses if not all(response.shards_answered)
    )
    silent = frozenset(
        shard for shard, answered in enumerate(partial.shards_answered) if not answered
    )
    found = search(BASELINE, partial.query, silent)
    target = min(set(labels(partial.query)) - {row.id for row in found.trace[0].kept})
    story = fate(store(found.trace, TRACE_VALUE_CAP), target)
    shards = ", ".join(map(str, sorted(silent)))
    return lines + [
        f'  "{partial.query}" while shard {shards} did not answer, in run {NOISE_RUNS}'
        + f" of section 4, {name_of(target)}, grade {labels(partial.query)[target]}",
        f"    {first_change(story)}",
    ]


def fix() -> list[str]:
    scores = ", ".join(
        f"{page_ndcg(config, EXAMPLE):.4f} with the {config.name}"
        for config in (BASELINE, CANDIDATE, FIX)
    )
    cases = [
        ("fix", FIX, "fresh", QUIET, NDCG),
        ("fix", FIX, "fresh", QUIET, P95),
    ]
    return [
        "== 7. Fix: does the repair hold? ==",
        f"The fix scores the first phase by {FIX.first_phase}."
        + " Popularity orders only the records that have the same word score.",
        f'  {NDCG} of "{EXAMPLE}": {scores}',
        *verdict_table(cases),
    ]


SECTIONS = {
    "intro": intro,
    "dataset": dataset,
    "metrics": metrics,
    "intuition": intuition,
    "health": system_health,
    "noise": noise_floor,
    "trace": stage_trace,
    "fix": fix,
}


def render(names: list[str]) -> str:
    return "\n\n".join("\n".join(SECTIONS[name]()) for name in names)


def main(arguments: list[str]) -> int:
    unknown = [name for name in arguments if name not in SECTIONS]
    if unknown:
        print(f"unknown section: {', '.join(unknown)}. Sections: {', '.join(SECTIONS)}")
        return 2
    print(render(arguments or list(SECTIONS)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
