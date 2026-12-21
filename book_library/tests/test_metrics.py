"""Tests for book_library/metrics.py, on pages and labels written out here.

Nothing in this file imports the rest of the demo, so these tests show that
the module works on its own.

    python3 -m unittest discover -s book_library/tests
"""

import hashlib
import json
import math
import sys
import unittest
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from metrics import (
    JudgeCache,
    dcg_at_k,
    differing,
    hit_at_k,
    jaccard,
    majority_vote,
    ndcg_at_k,
    wrp_at_k,
)

# The labels of the worked example: one record of grade 3, one of grade 2,
# and five of grade 1.
LABELS = [3, 2, 1, 1, 1, 1, 1]
BAD = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 3]
FIX_A = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3]
FIX_B = [0, 0, 3, 0, 0, 1, 0, 0, 0, 0, 0, 0]
IDEAL_DCG = (
    7 / math.log2(2)
    + 3 / math.log2(3)
    + 1 / math.log2(4)
    + 1 / math.log2(5)
    + 1 / math.log2(6)
    + 1 / math.log2(7)
    + 1 / math.log2(8)
)


class MajorityVoteTest(unittest.TestCase):
    def test_equal_votes_give_their_grade(self):
        for grade in range(4):
            with self.subTest(grade=grade):
                self.assertEqual(majority_vote([grade] * 3), grade)

    def test_two_votes_against_one_give_the_grade_of_the_two(self):
        for votes, grade in (
            ([1, 3, 3], 3),
            ([3, 1, 3], 3),
            ([3, 1, 1], 1),
            ([0, 2, 0], 0),
        ):
            with self.subTest(votes=votes):
                self.assertEqual(majority_vote(votes), grade)

    def test_three_different_grades_give_the_middle_one(self):
        for votes in ([0, 2, 3], [3, 0, 2], [2, 3, 0]):
            with self.subTest(votes=votes):
                self.assertEqual(majority_vote(votes), 2)
        self.assertEqual(majority_vote([3, 1, 0]), 1)

    def test_an_even_number_of_votes_with_no_majority_gives_the_upper_middle_grade(
        self,
    ):
        for votes, grade in (([1, 1, 3, 3], 3), ([3, 0, 0, 3], 3), ([0, 1, 2, 3], 2)):
            with self.subTest(votes=votes):
                self.assertEqual(majority_vote(votes), grade)

    def test_the_most_frequent_grade_does_not_win_without_more_than_half_the_votes(
        self,
    ):
        for votes, grade in (
            ([0, 0, 1, 2, 3], 1),
            ([0, 0, 1, 2], 1),
            ([3, 3, 0, 1, 2, 2, 1], 2),
            ([0, 0, 0, 1, 2], 0),
        ):
            with self.subTest(votes=votes):
                self.assertEqual(majority_vote(votes), grade)

    def test_votes_may_come_from_any_iterable(self):
        self.assertEqual(majority_vote(iter((2, 1, 2))), 2)


class RankMetricsTest(unittest.TestCase):
    def test_hit_at_k_is_1_when_a_graded_result_is_in_the_first_k(self):
        self.assertEqual(hit_at_k([0, 0, 2], 3), 1)
        self.assertEqual(hit_at_k([1, 0, 0], 1), 1)
        self.assertEqual(hit_at_k([0, 0, 2], 2), 0)
        self.assertEqual(hit_at_k([0, 0, 0], 3), 0)
        self.assertEqual(hit_at_k([], 10), 0)

    def test_wrp_at_k_adds_grade_over_rank(self):
        self.assertEqual(wrp_at_k([3, 2, 0, 1], 10), 3 / 1 + 2 / 2 + 0 / 3 + 1 / 4)
        self.assertEqual(wrp_at_k([3, 2, 0, 1], 2), 3 / 1 + 2 / 2)
        self.assertEqual(wrp_at_k([0, 0, 3], 2), 0.0)
        self.assertEqual(wrp_at_k([], 10), 0.0)

    def test_dcg_at_k_adds_two_to_the_grade_minus_one_over_log2_of_rank_plus_one(
        self,
    ):
        self.assertAlmostEqual(
            dcg_at_k([3, 2, 0, 1], 10),
            (2**3 - 1) / math.log2(2)
            + (2**2 - 1) / math.log2(3)
            + 0
            + (2**1 - 1) / math.log2(5),
        )
        self.assertAlmostEqual(dcg_at_k([3, 2, 0, 1], 2), 7 / 1 + 3 / math.log2(3))
        self.assertEqual(dcg_at_k([0, 0, 3], 2), 0.0)
        self.assertEqual(dcg_at_k([], 10), 0.0)

    def test_ndcg_at_k_divides_by_the_dcg_of_the_best_page_of_the_labels(self):
        self.assertAlmostEqual(
            ndcg_at_k([0, 3, 2], [3, 2, 1], 3),
            (7 / math.log2(3) + 3 / math.log2(4))
            / (7 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)),
        )
        self.assertAlmostEqual(
            ndcg_at_k([3, 0], [3, 3, 3], 2),
            (7 / math.log2(2)) / (7 / math.log2(2) + 7 / math.log2(3)),
        )
        self.assertAlmostEqual(
            ndcg_at_k([0, 3, 0], (3, 1), 3), (7 / math.log2(3)) / (7 + 1 / math.log2(3))
        )

    def test_ndcg_at_k_ignores_ranks_beyond_k(self):
        self.assertEqual(ndcg_at_k([0, 0, 3], [3], 2), 0.0)
        self.assertEqual(ndcg_at_k([3, 0, 0], [3], 1), 1.0)

    def test_ndcg_of_an_empty_page_is_zero(self):
        self.assertEqual(ndcg_at_k([], [3, 2, 1], 10), 0.0)

    def test_ndcg_is_zero_when_every_label_is_zero_or_there_is_none(self):
        self.assertEqual(ndcg_at_k([0, 0, 0], [0, 0, 0], 10), 0.0)
        self.assertEqual(ndcg_at_k([0, 0], [], 10), 0.0)
        self.assertEqual(ndcg_at_k([], [], 10), 0.0)


class WorkedExampleTest(unittest.TestCase):
    """The bad page and its two fixes, from the article."""

    def test_hit_at_10_is_1_for_all_three_pages(self):
        for page in (BAD, FIX_A, FIX_B):
            self.assertEqual(hit_at_k(page, 10), 1)

    def test_wrp_at_10_is_0_2_then_1_then_1_and_a_sixth(self):
        self.assertAlmostEqual(wrp_at_k(BAD, 10), 1 / 5)
        self.assertAlmostEqual(wrp_at_k(FIX_A, 10), 1 / 1)
        self.assertAlmostEqual(wrp_at_k(FIX_B, 10), 3 / 3 + 1 / 6)

    def test_ndcg_at_10_ranks_bad_below_a_below_b_and_b_above_three_times_a(self):
        bad, fix_a, fix_b = (
            ndcg_at_k(page, LABELS, 10) for page in (BAD, FIX_A, FIX_B)
        )
        self.assertAlmostEqual(bad, (1 / math.log2(6)) / IDEAL_DCG)
        self.assertAlmostEqual(fix_a, (1 / math.log2(2)) / IDEAL_DCG)
        self.assertAlmostEqual(fix_b, (7 / math.log2(4) + 1 / math.log2(7)) / IDEAL_DCG)
        self.assertLess(bad, fix_a)
        self.assertLess(fix_a, fix_b)
        self.assertGreater(fix_b, 3 * fix_a)


class BestPageTest(unittest.TestCase):
    def test_the_best_page_scores_1_and_no_page_scores_above_1(self):
        for labels in ([3, 2, 1, 0, 0], [3, 3, 2, 1, 1, 0], [1, 0, 0, 0]):
            for k in (1, 3, len(labels)):
                with self.subTest(labels=labels, k=k):
                    pages = set(permutations(labels, k))
                    best = max(dcg_at_k(list(page), k) for page in pages)
                    scores = [ndcg_at_k(list(page), labels, k) for page in pages]
                    self.assertAlmostEqual(max(scores), 1.0)
                    self.assertTrue(all(score <= 1.0 + 1e-12 for score in scores))
                    for page in pages:
                        self.assertAlmostEqual(
                            ndcg_at_k(list(page), labels, k),
                            dcg_at_k(list(page), k) / best,
                        )


class JaccardTest(unittest.TestCase):
    def test_identical_pages_overlap_fully(self):
        self.assertEqual(jaccard(["b1", "b2", "b3"], ["b1", "b2", "b3"]), 1.0)

    def test_disjoint_pages_do_not_overlap(self):
        self.assertEqual(jaccard(["b1", "b2"], ["b3", "b4"]), 0.0)
        self.assertEqual(jaccard(["b1"], []), 0.0)

    def test_two_empty_pages_overlap_fully(self):
        self.assertEqual(jaccard([], []), 1.0)

    def test_a_partial_overlap_is_shared_ids_over_all_ids(self):
        # Shared: b2, b3. On either page: b1, b2, b3, b4.
        self.assertEqual(jaccard(["b1", "b2", "b3"], ["b2", "b3", "b4"]), 2 / 4)
        self.assertEqual(jaccard(["b1", "b2", "b3", "b4", "b5"], ["b5"]), 1 / 5)

    def test_order_does_not_matter(self):
        self.assertEqual(
            jaccard(["b3", "b1", "b2"], ["b4", "b3", "b2"]),
            jaccard(["b1", "b2", "b3"], ["b2", "b3", "b4"]),
        )
        self.assertEqual(jaccard(["b1", "b2"], ["b2", "b1"]), 1.0)


def body(took_ms, *results):
    return {
        "took_ms": took_ms,
        "results": [{"id": id_, "copies_available": copies} for id_, copies in results],
    }


class DifferingTest(unittest.TestCase):
    def test_the_positions_of_the_responses_that_differ_are_returned(self):
        baseline = [body(5, ("b1", 1)), body(5, ("b2", 1)), body(5, ("b3", 1))]
        candidate = [body(5, ("b1", 1)), body(5, ("b9", 1)), body(5, ("b3", 1))]
        self.assertEqual(differing(baseline, candidate), [1])
        self.assertEqual(differing(baseline, baseline), [])
        self.assertEqual(differing(baseline, baseline[::-1]), [0, 2])

    def test_with_nothing_ignored_a_timing_difference_is_reported(self):
        self.assertEqual(differing([body(5, ("b1", 1))], [body(6, ("b1", 1))]), [0])

    def test_ignore_removes_a_field_at_any_depth(self):
        baseline = [body(5, ("b1", 1), ("b2", 0))]
        candidate = [body(6, ("b1", 2), ("b2", 0))]
        self.assertEqual(differing(baseline, candidate, ["took_ms"]), [0])
        self.assertEqual(differing(baseline, candidate, ["copies_available"]), [0])
        self.assertEqual(
            differing(baseline, candidate, ["took_ms", "copies_available"]), []
        )
        deep = [{"a": [{"b": {"c": [{"took_ms": 1, "id": "b1"}]}}]}]
        deeper = [{"a": [{"b": {"c": [{"took_ms": 2, "id": "b1"}]}}]}]
        self.assertEqual(differing(deep, deeper), [0])
        self.assertEqual(differing(deep, deeper, ["took_ms"]), [])

    def test_ignore_leaves_every_other_field_compared(self):
        baseline = [body(5, ("b1", 1))]
        candidate = [body(6, ("b2", 1))]
        self.assertEqual(differing(baseline, candidate, ["took_ms"]), [0])

    def test_ignore_order_makes_a_reordered_list_equal(self):
        baseline = [body(5, ("b1", 1), ("b2", 0), ("b3", 4))]
        candidate = [body(5, ("b3", 4), ("b1", 1), ("b2", 0))]
        self.assertEqual(differing(baseline, candidate), [0])
        self.assertEqual(differing(baseline, candidate, ignore_order=True), [])

    def test_a_list_with_another_member_still_differs_with_ignore_order(self):
        baseline = [body(5, ("b1", 1), ("b2", 0))]
        for candidate in (
            [body(5, ("b2", 0), ("b9", 1))],
            [body(5, ("b2", 0), ("b1", 1), ("b1", 1))],
            [body(5, ("b2", 0))],
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(differing(baseline, candidate, ignore_order=True), [0])

    def test_ignore_order_treats_equal_records_with_another_key_order_as_equal(self):
        # Two dicts with the same items are equal in Python, whatever the
        # order of their keys. A list of them is the same list, reordered.
        baseline = [{"results": [{"a": 1, "z": 0}, {"m": 0}]}]
        candidate = [{"results": [{"m": 0}, {"z": 0, "a": 1}]}]
        self.assertEqual(differing(baseline, candidate, ignore_order=True), [])

    def test_a_response_that_only_one_run_has_is_reported(self):
        two = [body(5, ("b1", 1)), body(5, ("b2", 1))]
        self.assertEqual(differing(two, two[:1]), [1])
        self.assertEqual(differing(two[:1], two), [1])


class RecordingJudge:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, query, document):
        self.calls.append((prompt, query, document))
        return {"grade": len(self.calls) % 4, "call": len(self.calls)}


class JudgeCacheTest(unittest.TestCase):
    def setUp(self):
        self.ask = RecordingJudge()
        self.cache = JudgeCache("model-1", "Grade 0 to 3. (v2)", self.ask)

    def test_each_new_pair_of_query_and_document_is_asked_once(self):
        for query, document in (("dune", "Dune"), ("dune", "Emma"), ("emma", "Dune")):
            self.cache.judge(query, document)
        self.assertEqual(
            self.ask.calls,
            [
                ("Grade 0 to 3. (v2)", "dune", "Dune"),
                ("Grade 0 to 3. (v2)", "dune", "Emma"),
                ("Grade 0 to 3. (v2)", "emma", "Dune"),
            ],
        )
        self.assertEqual(self.cache.calls, 3)

    def test_a_repeated_pair_asks_nothing_and_returns_the_same_answer(self):
        first = self.cache.judge("dune", "Dune")
        self.cache.judge("dune", "Emma")
        self.assertEqual(self.cache.judge("dune", "Dune"), first)
        self.assertEqual(self.cache.judge("dune", "Dune"), {"grade": 1, "call": 1})
        self.assertEqual(len(self.ask.calls), 2)
        self.assertEqual(self.cache.calls, 2)

    def test_a_changed_prompt_asks_again_with_the_new_prompt(self):
        first = self.cache.judge("dune", "Dune")
        self.cache.prompt = "Grade 0 to 3. (v3)"
        second = self.cache.judge("dune", "Dune")
        self.assertNotEqual(second, first)
        self.assertEqual(self.ask.calls[-1], ("Grade 0 to 3. (v3)", "dune", "Dune"))
        self.assertEqual(self.cache.calls, 2)

    def test_a_changed_model_asks_again(self):
        self.cache.judge("dune", "Dune")
        self.cache.model = "model-2"
        self.cache.judge("dune", "Dune")
        self.assertEqual(self.cache.calls, 2)
        self.assertEqual(len(self.ask.calls), 2)

    def test_a_rerun_with_the_saved_answers_asks_only_a_new_evaluator(self):
        self.cache.judge("dune", "Dune")
        for model, prompt, calls in (
            ("model-1", "Grade 0 to 3. (v2)", 1),
            ("model-1", "Grade 0 to 3. (v3)", 2),
            ("model-2", "Grade 0 to 3. (v2)", 2),
        ):
            with self.subTest(model=model, prompt=prompt):
                ask = RecordingJudge()
                rerun = JudgeCache(model, prompt, ask)
                rerun.answers = dict(self.cache.answers)
                rerun.judge("dune", "Dune")
                rerun.judge("dune", "Emma")
                self.assertEqual(len(ask.calls), calls)

    def test_the_key_is_the_sha256_of_the_json_of_model_prompt_query_document(self):
        expected = hashlib.sha256(
            json.dumps(["model-1", "Grade 0 to 3. (v2)", "dune", "Dune"]).encode()
        ).hexdigest()
        self.assertEqual(self.cache.key("dune", "Dune"), expected)
        answer = self.cache.judge("dune", "Dune")
        self.assertEqual(self.cache.answers, {expected: answer})

    def test_query_and_document_cannot_trade_words_and_share_a_key(self):
        self.cache.judge("the left hand", "of darkness")
        self.cache.judge("the left", "hand of darkness")
        self.assertEqual(self.cache.calls, 2)


if __name__ == "__main__":
    unittest.main()
