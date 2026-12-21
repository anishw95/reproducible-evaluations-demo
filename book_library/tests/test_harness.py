"""Tests for book_library/harness.py: labels, page scores, run quality, and comparisons.

python3 -m unittest discover -s book_library/tests
"""

import hashlib
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

import harness
import health
import noise
import pipeline
import simulate
from catalog import AUDIOBOOK, CATALOG, EBOOK, NEW_COLLECTION, PRINT
from harness import HIT, NDCG, P95, WRP, Measured
from health import COMPLETE_GATE, Health, Latency
from noise import NOISE, NOT_TRUSTED
from simulate import OK, REQUEST_TIMEOUT_MS, TIMEOUT, WARMUP, Response

EXAMPLE = "the war of the worlds"
TITLE = "The War of the Worlds"
BASELINE = pipeline.Config("baseline")
COPY = pipeline.Config("baseline copy")
QUERIES = tuple(sorted(simulate.INTENTS))
ALWAYS_BUSY = simulate.Environment("always busy", 1.0)

# The labels of the example: its ebook 3, its audiobook 2, and the ebooks of
# the five other Wells works 1.
IDEAL_DCG = (
    7 / math.log2(2)
    + 3 / math.log2(3)
    + sum(1 / math.log2(rank + 1) for rank in range(3, 8))
)


def book_id(title, kind):
    return next(b.id for b in CATALOG if b.title == title and b.kind == kind)


def response(query, page, status=OK):
    return Response(
        query=query,
        status=status,
        page=tuple(page),
        took_ms=REQUEST_TIMEOUT_MS if status == TIMEOUT else 70.0,
        shard_ms=(20.0, 20.0, 20.0, 20.0),
        shards_answered=(True, True, True, True),
        merge_ms=1.0,
        ranker_ms=40.0,
        fallback=False,
        rules_ms=0.4,
    )


def dcg(grades):
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def made_health(requests, complete):
    return Health(
        requests=requests,
        warmup_skipped=WARMUP,
        succeeded=requests,
        timed_out=0,
        latency=Latency(requests, 70.0, 70.0, 90.0, 100.0, 110.0, 120.0),
        partial=requests - complete,
        fallbacks=0,
        complete=complete,
        shard_answers=(requests, requests, requests, requests),
    )


def complaint(requests, complete):
    return Measured({}, made_health(requests, complete)).complaint


def digest_in_a_fresh_interpreter(expression):
    """Return the digest of an expression that a new Python process evaluates."""
    code = (
        "import hashlib, harness, pipeline, simulate\n"
        f"print(hashlib.sha256(repr({expression}).encode()).hexdigest())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT / "book_library",
        check=False,
        timeout=120,
    )
    return result.stdout, result.stderr


class LabelsTest(unittest.TestCase):
    def test_the_label_of_a_record_is_the_majority_vote_of_its_raters(self):
        self.assertEqual(simulate.RATERS, 3)
        wrong = []
        for query in QUERIES:
            # With three raters, the majority vote is the middle vote.
            middle = {
                record: sorted(votes)[1]
                for record, votes in simulate.ratings(query).items()
            }
            expected = {record: grade for record, grade in middle.items() if grade > 0}
            if harness.labels(query) != expected:
                wrong.append(query)
        self.assertEqual(wrong, [])

    def test_a_record_that_most_raters_grade_0_has_no_label(self):
        dropped = [
            (query, record)
            for query in QUERIES
            for record, votes in simulate.ratings(query).items()
            if sorted(votes)[1] == 0
        ]
        self.assertTrue(dropped, "no record of any query has a majority vote of 0")
        for query, record in dropped:
            with self.subTest(query=query, record=record):
                self.assertNotIn(record, harness.labels(query))

    def test_the_war_of_the_worlds_has_one_3_one_2_and_five_1s(self):
        others = [title for title, *_ in NEW_COLLECTION if title != TITLE]
        expected = {book_id(TITLE, EBOOK): 3, book_id(TITLE, AUDIOBOOK): 2}
        expected.update({book_id(title, EBOOK): 1 for title in others})
        self.assertEqual(harness.labels(EXAMPLE), expected)


class GradesTest(unittest.TestCase):
    def test_grades_gives_the_label_of_each_result_in_rank_order(self):
        page = [
            book_id(TITLE, AUDIOBOOK),
            book_id("The Time Machine", EBOOK),
            book_id(TITLE, EBOOK),
        ]
        self.assertEqual(harness.grades(EXAMPLE, page), [2, 1, 3])
        self.assertEqual(harness.grades(EXAMPLE, page[::-1]), [3, 1, 2])

    def test_a_result_without_a_label_has_the_grade_0(self):
        page = [
            book_id("War and Peace", PRINT),
            book_id(TITLE, EBOOK),
            book_id("The Time Machine", AUDIOBOOK),
        ]
        self.assertEqual(harness.grades(EXAMPLE, page), [0, 3, 0])
        self.assertEqual(harness.grades(EXAMPLE, []), [])


class PageScoresTest(unittest.TestCase):
    def test_the_baseline_page_for_the_war_of_the_worlds_scores_as_by_hand(self):
        page = pipeline.search(BASELINE, EXAMPLE).page
        scores = harness.page_scores(EXAMPLE, page)
        self.assertEqual(set(scores), {NDCG, HIT, WRP})
        self.assertEqual(scores[HIT], 1)
        self.assertAlmostEqual(scores[WRP], 3 / 1 + 2 / 2, places=12)
        self.assertAlmostEqual(
            scores[NDCG], (7 / 1 + 3 / math.log2(3)) / IDEAL_DCG, places=12
        )

    def test_only_the_first_10_results_count(self):
        unlabeled = [b.id for b in CATALOG if b.title == "War and Peace"]
        unlabeled += [b.id for b in CATALOG if b.title == "The Art of War"]
        page = (*unlabeled[:10], book_id(TITLE, EBOOK))
        self.assertEqual(len(page), 11)
        self.assertEqual(
            harness.page_scores(EXAMPLE, page), {NDCG: 0.0, HIT: 0, WRP: 0.0}
        )

    def test_an_empty_page_scores_0(self):
        self.assertEqual(
            harness.page_scores(EXAMPLE, ()), {NDCG: 0.0, HIT: 0, WRP: 0.0}
        )


class QualityTest(unittest.TestCase):
    EBOOK_FIRST = (book_id(TITLE, EBOOK), book_id(TITLE, AUDIOBOOK))

    def test_quality_is_the_mean_of_each_metric_over_the_responses(self):
        responses = [
            response(EXAMPLE, self.EBOOK_FIRST),
            response(EXAMPLE, self.EBOOK_FIRST[::-1]),
            response(EXAMPLE, (book_id("War and Peace", PRINT),)),
        ]
        ebook_first = (7 / 1 + 3 / math.log2(3)) / IDEAL_DCG
        audiobook_first = (3 / 1 + 7 / math.log2(3)) / IDEAL_DCG
        scores = harness.quality(responses)
        self.assertEqual(set(scores), {NDCG, HIT, WRP})
        self.assertAlmostEqual(scores[NDCG], (ebook_first + audiobook_first) / 3)
        self.assertAlmostEqual(scores[HIT], 2 / 3)
        self.assertAlmostEqual(scores[WRP], (3 / 1 + 2 / 2 + 2 / 1 + 3 / 2) / 3)

    def test_a_request_that_timed_out_scores_0_and_stays_in_the_mean(self):
        responses = [
            response(EXAMPLE, self.EBOOK_FIRST),
            response(EXAMPLE, (), TIMEOUT),
        ]
        scores = harness.quality(responses)
        self.assertAlmostEqual(scores[NDCG], (7 / 1 + 3 / math.log2(3)) / IDEAL_DCG / 2)
        self.assertAlmostEqual(scores[HIT], 1 / 2)
        self.assertAlmostEqual(scores[WRP], (3 / 1 + 2 / 2) / 2)


class MeasureTest(unittest.TestCase):
    RUN_ID = "measure"

    @classmethod
    def setUpClass(cls):
        cls.measured = harness.measure(BASELINE, QUERIES, ALWAYS_BUSY, cls.RUN_ID)
        cls.executed = simulate.execute(BASELINE, QUERIES, ALWAYS_BUSY, cls.RUN_ID)

    def test_measure_gives_the_four_values_of_the_run(self):
        hit = wrp = ndcg = 0.0
        for answer in self.executed.responses:
            graded = harness.labels(answer.query)
            ranked = [graded.get(record, 0) for record in answer.page[:10]]
            hit += any(ranked)
            wrp += sum(grade / rank for rank, grade in enumerate(ranked, start=1))
            ideal = dcg(sorted(graded.values(), reverse=True)[:10])
            ndcg += dcg(ranked) / ideal if ideal else 0.0
        succeeded = sorted(r.took_ms for r in self.executed.responses if r.status == OK)
        count = len(self.executed.responses)
        values = self.measured.values
        self.assertEqual(set(values), {NDCG, HIT, WRP, P95})
        self.assertAlmostEqual(values[NDCG], ndcg / count, places=12)
        self.assertAlmostEqual(values[HIT], hit / count, places=12)
        self.assertAlmostEqual(values[WRP], wrp / count, places=12)
        self.assertEqual(values[P95], succeeded[math.ceil(0.95 * len(succeeded)) - 1])

    def test_measure_gives_the_health_of_the_run_without_its_warm_up(self):
        checked = self.measured.health
        self.assertEqual(checked, health.health(self.executed.responses, WARMUP))
        self.assertEqual(
            (checked.requests, checked.warmup_skipped), (len(QUERIES), WARMUP)
        )

    def test_measure_gives_the_same_numbers_for_the_same_arguments(self):
        again = harness.measure(BASELINE, QUERIES, ALWAYS_BUSY, self.RUN_ID)
        self.assertEqual(again, self.measured)
        expression = (
            "harness.measure(pipeline.Config('baseline'),"
            " tuple(sorted(simulate.INTENTS)),"
            f" simulate.Environment('always busy', 1.0), {self.RUN_ID!r})"
        )
        expected = hashlib.sha256(repr(self.measured).encode()).hexdigest()
        self.assertEqual(
            digest_in_a_fresh_interpreter(expression), (expected + "\n", "")
        )

    def test_another_run_id_gives_another_measurement(self):
        other = harness.measure(BASELINE, QUERIES, ALWAYS_BUSY, "another measure")
        self.assertNotEqual(other, self.measured)

    def test_a_run_without_a_success_scores_0_and_has_no_p95(self):
        timeouts = tuple(response(EXAMPLE, (), TIMEOUT) for _ in range(4))
        run = simulate.Run("baseline", "all timed out", timeouts, ())
        with mock.patch.object(simulate, "execute", return_value=run):
            measured = harness.measure(
                BASELINE, (EXAMPLE,) * 4, simulate.QUIET, "all timed out"
            )
        self.assertTrue(math.isnan(measured.values[P95]))
        self.assertEqual(measured.values[NDCG], 0.0)
        self.assertIsNone(measured.health.latency)
        self.assertEqual(measured.complaint, "0.00% of its responses are complete")


class ComplaintTest(unittest.TestCase):
    def test_a_run_that_passes_the_health_gate_has_no_complaint(self):
        self.assertEqual(complaint(1000, 1000), "")
        self.assertEqual(complaint(1000, math.ceil(COMPLETE_GATE * 1000)), "")

    def test_a_run_that_fails_the_health_gate_names_the_share_of_complete_responses(
        self,
    ):
        for complete, share in ((743, "74.30%"), (500, "50.00%"), (989, "98.90%")):
            with self.subTest(complete=complete):
                said = complaint(1000, complete)
                self.assertIn(share, said)
                self.assertIn("complete", said)

    def test_the_share_is_exact_to_two_decimals_for_every_count_of_a_run(self):
        for requests in (100, 2000):
            for complete in range(math.ceil(COMPLETE_GATE * requests)):
                whole, rest = divmod(complete * 10000 // requests, 100)
                self.assertEqual(
                    complaint(requests, complete),
                    f"{whole}.{rest:02d}% of its responses are complete",
                )
        self.assertIn("57.00%", complaint(2000, 1140))
        self.assertIn("69.00%", complaint(100, 69))
        self.assertIn("81.80%", complaint(2000, 1636))

    def test_a_run_just_below_the_gate_is_not_said_to_reach_it(self):
        for requests, complete in ((2000, 1979), (100000, 98999)):
            with self.subTest(requests=requests):
                said = complaint(requests, complete)
                self.assertLess(complete / requests, COMPLETE_GATE)
                share = float(re.search(r"([\d.]+)%", said).group(1))
                self.assertLess(share, COMPLETE_GATE * 100, said)


class CompareSystemsTest(unittest.TestCase):
    def test_a_system_compared_with_a_copy_of_itself_is_noise(self):
        result = harness.compare_systems(
            BASELINE, COPY, QUERIES, simulate.QUIET, "copy"
        )
        self.assertEqual((result.pairs, result.verdict, result.reason), (8, NOISE, ""))

    def test_the_two_sides_of_a_comparison_do_not_get_the_same_draws(self):
        result = harness.compare_systems(
            BASELINE, COPY, QUERIES, simulate.QUIET, "copy", P95
        )
        self.assertLess(result.low, result.high)

    def test_a_comparison_runs_the_number_of_pairs_that_it_is_given(self):
        result = harness.compare_systems(
            BASELINE, COPY, QUERIES, simulate.QUIET, "three pairs", pairs=3
        )
        self.assertEqual(result.pairs, 3)
        changes = [
            noise.change(
                *(
                    harness.pair_run(
                        config, QUERIES, simulate.QUIET, "three pairs", pair, side
                    ).values[NDCG]
                    for config, side in ((BASELINE, "A"), (COPY, "C"))
                )
            )
            for pair in (1, 2, 3)
        ]
        self.assertAlmostEqual(result.mean, noise.interval(changes)[0], places=12)
        self.assertAlmostEqual(result.high, noise.interval(changes)[2], places=12)

    def test_a_comparison_reads_the_runs_that_pair_run_returns(self):
        result = harness.compare_systems(
            BASELINE, COPY, QUERIES, simulate.QUIET, "copy", P95
        )
        changes = [
            noise.change(
                *(
                    harness.pair_run(
                        config, QUERIES, simulate.QUIET, "copy", pair, side
                    ).values[P95]
                    for config, side in ((BASELINE, "A"), (COPY, "C"))
                )
            )
            for pair in range(1, 9)
        ]
        self.assertGreater(len(set(changes)), 1)
        self.assertAlmostEqual(result.mean, sum(changes) / 8, places=12)

    def test_a_comparison_on_a_cluster_that_is_always_busy_is_not_trusted_at_pair_1(
        self,
    ):
        result = harness.compare_systems(BASELINE, COPY, QUERIES, ALWAYS_BUSY, "busy")
        self.assertEqual(result.verdict, NOT_TRUSTED)
        self.assertEqual((result.mean, result.low, result.high), (None, None, None))
        self.assertRegex(result.reason, r"\bpair 1\b")
        self.assertIn("complete", result.reason)


if __name__ == "__main__":
    unittest.main()
