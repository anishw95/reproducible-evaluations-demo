"""Tests for book_library/health.py, on runs of responses built here.

Nothing in this file imports the rest of the demo, so these tests show that
the module works on its own.

    python3 -m unittest discover -s book_library/tests
"""

import sys
import unittest
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from health import health, is_complete, latency, percentile


class Response(NamedTuple):
    status: str
    took_ms: float
    shards_answered: tuple[bool, ...]
    fallback: bool


EVERY_SHARD = (True, True, True)


def ok(took_ms=10.0, shards=EVERY_SHARD, fallback=False):
    return Response("ok", took_ms, shards, fallback)


def timed_out(took_ms=500.0, shards=(True, False, True), fallback=False):
    return Response("timeout", took_ms, shards, fallback)


class PercentileTest(unittest.TestCase):
    def test_the_percentiles_of_1_to_100_are_their_own_ranks(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_the_p99_9_of_1_to_1000_is_999(self):
        # Nearest rank: ceil(99.9 / 100 * n). For 1000 values the rank is
        # 999, for 2000 it is 1998, and for 10,000 it is 9990.
        for count, expected in ((1000, 999), (2000, 1998), (10_000, 9990)):
            with self.subTest(count=count):
                self.assertEqual(percentile(range(1, count + 1), 99.9), expected)

    def test_a_rank_between_two_values_rounds_up_to_the_next_value(self):
        values = [10, 20, 30, 40, 50]
        # p20: rank 0.2 * 5 = 1. p21: rank 1.05, so 2. p50: rank 2.5, so 3.
        self.assertEqual(percentile(values, 20), 10)
        self.assertEqual(percentile(values, 21), 20)
        self.assertEqual(percentile(values, 50), 30)
        self.assertEqual(percentile(values, 81), 50)

    def test_one_value_is_every_percentile_of_itself(self):
        for percent in (0, 1, 50, 95, 99, 99.9, 100):
            with self.subTest(percent=percent):
                self.assertEqual(percentile([42.5], percent), 42.5)


class LatencyTest(unittest.TestCase):
    def test_latency_of_a_hand_made_list(self):
        measured = latency([40.0, 10.0, 30.0, 20.0])
        # Sorted: 10, 20, 30, 40. p50: rank 2. p95: rank ceil(3.8) = 4.
        self.assertEqual(measured.count, 4)
        self.assertEqual(measured.avg, (40 + 10 + 30 + 20) / 4)
        self.assertEqual(measured.p50, 20.0)
        self.assertEqual(measured.p95, 40.0)
        self.assertEqual(measured.p99, 40.0)
        self.assertEqual(measured.p999, 40.0)
        self.assertEqual(measured.max, 40.0)

    def test_each_percentile_of_1500_values_is_its_own_nearest_rank(self):
        measured = latency(list(range(1500, 0, -1)))
        # Ranks: 0.5 * 1500 = 750, 0.95 * 1500 = 1425, 0.99 * 1500 = 1485,
        # 0.999 * 1500 = 1498.5, so 1499.
        self.assertEqual(measured.count, 1500)
        self.assertEqual(measured.avg, (1 + 1500) / 2)
        self.assertEqual(measured.p50, 750)
        self.assertEqual(measured.p95, 1425)
        self.assertEqual(measured.p99, 1485)
        self.assertEqual(measured.p999, 1499)
        self.assertEqual(measured.max, 1500)


class HealthTest(unittest.TestCase):
    def test_a_request_that_timed_out_is_counted_apart_and_not_in_the_latency(self):
        run = [ok(10.0), timed_out(900.0), ok(20.0), ok(30.0), timed_out(800.0)]
        checked = health(run)
        self.assertEqual(checked.requests, 5)
        self.assertEqual(checked.succeeded, 3)
        self.assertEqual(checked.timed_out, 2)
        self.assertEqual(checked.latency.count, 3)
        self.assertEqual(checked.latency.avg, (10 + 20 + 30) / 3)
        self.assertEqual(checked.latency.max, 30.0)

    def test_a_run_without_a_success_has_no_latency_and_fails_the_gate(self):
        checked = health([timed_out(), timed_out()])
        self.assertIsNone(checked.latency)
        self.assertEqual((checked.succeeded, checked.timed_out), (0, 2))
        self.assertEqual(checked.complete, 0)
        self.assertFalse(checked.passes)

    def test_partial_counts_the_successes_that_lack_a_shard(self):
        run = [
            ok(),
            ok(shards=(True, False, True)),
            ok(shards=(False, False, False)),
            ok(shards=(True, True, False), fallback=True),
            timed_out(shards=(True, False, True)),
        ]
        self.assertEqual(health(run).partial, 3)

    def test_fallbacks_counts_the_successes_that_the_default_scores_ranked(self):
        run = [
            ok(),
            ok(fallback=True),
            ok(shards=(True, False, True), fallback=True),
            timed_out(fallback=True),
        ]
        self.assertEqual(health(run).fallbacks, 2)

    def test_complete_counts_the_successes_with_every_shard_and_the_ranker(self):
        run = [
            ok(),
            ok(25.0),
            ok(shards=(True, False, True)),
            ok(fallback=True),
            timed_out(shards=EVERY_SHARD),
        ]
        checked = health(run)
        self.assertEqual(checked.complete, 2)
        self.assertEqual(checked.complete_rate, 2 / 5)

    def test_shard_answers_counts_the_answers_of_each_shard_over_every_request(self):
        run = [
            ok(shards=(True, True, True)),
            ok(shards=(True, False, True)),
            timed_out(shards=(True, False, False)),
            timed_out(shards=(False, False, True)),
        ]
        self.assertEqual(health(run).shard_answers, (3, 1, 3))

    def test_warmup_skipped_is_passed_through_and_not_counted_as_a_request(self):
        checked = health([ok(), ok()], warmup_skipped=20)
        self.assertEqual(checked.warmup_skipped, 20)
        self.assertEqual(checked.requests, 2)
        self.assertEqual(health([ok()]).warmup_skipped, 0)


class IsCompleteTest(unittest.TestCase):
    def test_a_success_with_every_shard_and_the_ranker_is_complete(self):
        self.assertTrue(is_complete(ok()))

    def test_a_request_that_timed_out_is_not_complete(self):
        self.assertFalse(is_complete(timed_out(shards=EVERY_SHARD, fallback=False)))

    def test_a_success_that_lacks_a_shard_is_not_complete(self):
        self.assertFalse(is_complete(ok(shards=(True, False, True))))

    def test_a_success_that_the_default_scores_ranked_is_not_complete(self):
        self.assertFalse(is_complete(ok(fallback=True)))


class GateTest(unittest.TestCase):
    def run_of(self, requests, complete):
        degraded = (timed_out(), ok(shards=(False, True, True)), ok(fallback=True))
        return [ok()] * complete + [degraded[n % 3] for n in range(requests - complete)]

    def test_a_run_with_exactly_99_percent_complete_responses_passes(self):
        for requests, complete in ((100, 99), (1000, 990), (300, 297)):
            with self.subTest(requests=requests):
                checked = health(self.run_of(requests, complete))
                self.assertEqual(checked.complete, complete)
                self.assertTrue(checked.passes)

    def test_a_run_with_one_complete_response_fewer_fails(self):
        for requests, complete in ((100, 98), (1000, 989), (300, 296)):
            with self.subTest(requests=requests):
                checked = health(self.run_of(requests, complete))
                self.assertEqual(checked.complete, complete)
                self.assertFalse(checked.passes)


if __name__ == "__main__":
    unittest.main()
