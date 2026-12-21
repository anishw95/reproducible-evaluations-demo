"""Tests for book_library/sampling.py, on small request logs built here.

Nothing in this file imports the rest of the demo, so these tests show that
the module works on its own.

    python3 -m unittest discover -s book_library/tests
"""

import inspect
import random
import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from sampling import EmptySampleError, draw_positions, sample_requests

NOW = 10_000
HOUR = 60
WINDOW = "outside the window"
NOT_DRAWN = "matched, not drawn"


class Request(NamedTuple):
    minute: int
    traffic: str = "live"
    use_case: str = "search"
    client: str = "web"
    took_ms: int = 50
    query: str = "moby-dick"


def ago(minutes, **fields):
    return Request(NOW - minutes, **fields)


def counted(sample):
    """The reasons that removed at least one request, with their counts."""
    return {reason: count for reason, count in sample.excluded.items() if count}


def mixed_log(seed, count=3000):
    """A log in time order over the last 30 hours and the next hour."""
    rng = random.Random(seed)
    minutes = sorted(rng.randrange(NOW - 30 * HOUR, NOW + HOUR) for _ in range(count))
    return [
        Request(
            minute,
            rng.choice(("live", "live", "live", "shadow", "replay")),
            rng.choice(("search", "search", "suggest")),
            rng.choice(("web", "mobile", "kiosk")),
            rng.randrange(400),
            f"query {number}",
        )
        for number, minute in enumerate(minutes)
    ]


def first_reason(request, hours, client=None, took_ms=None):
    """The first filter of the documented order that removes the request."""
    if not NOW - hours * HOUR <= request.minute < NOW:
        return WINDOW
    if request.traffic != "live":
        return f"{request.traffic} traffic"
    if request.use_case != "search":
        return f"use case {request.use_case}"
    if client is not None and request.client != client:
        return "another client"
    if took_ms is not None and not took_ms[0] <= request.took_ms < took_ms[1]:
        return "outside the latency band"
    return None


class StepsTest(unittest.TestCase):
    def test_the_window_keeps_the_requests_of_the_last_window_hours(self):
        log = [ago(3 * HOUR), ago(2 * HOUR + 1), ago(90), ago(1)]
        sample = sample_requests(log, NOW, size=2, window_hours=2)
        self.assertEqual(sample.requests, (ago(90), ago(1)))
        self.assertEqual(sample.window_hours, 2)
        self.assertEqual(counted(sample), {WINDOW: 2})

    def test_a_request_exactly_window_hours_before_now_is_in_the_window(self):
        log = [ago(2 * HOUR + 1), ago(2 * HOUR)]
        sample = sample_requests(log, NOW, size=1, window_hours=2)
        self.assertEqual(sample.requests, (ago(2 * HOUR),))
        self.assertEqual(sample.window_hours, 2)

    def test_a_request_at_now_or_later_is_outside_the_window(self):
        log = [ago(1), ago(0), ago(-1), ago(-HOUR)]
        sample = sample_requests(log, NOW, size=1)
        self.assertEqual(sample.requests, (ago(1),))
        self.assertEqual(counted(sample), {WINDOW: 3})

    def test_only_live_traffic_is_kept(self):
        log = [
            ago(50, traffic="shadow"),
            ago(40),
            ago(30, traffic="replay"),
            ago(20, traffic="shadow"),
            ago(10),
        ]
        sample = sample_requests(log, NOW, size=2)
        self.assertEqual(sample.requests, (ago(40), ago(10)))
        self.assertEqual(counted(sample), {"shadow traffic": 2, "replay traffic": 1})

    def test_only_the_use_case_asked_for_is_kept(self):
        log = [ago(30, use_case="suggest"), ago(20), ago(10, use_case="suggest")]
        search = sample_requests(log, NOW, size=1)
        self.assertEqual(search.requests, (ago(20),))
        self.assertEqual(counted(search), {"use case suggest": 2})
        suggest = sample_requests(log, NOW, size=2, use_case="suggest")
        self.assertEqual(suggest.requests, (log[0], log[2]))
        self.assertEqual(counted(suggest), {"use case search": 1})

    def test_every_client_is_kept_unless_one_is_asked_for(self):
        log = [ago(30, client="web"), ago(20, client="mobile"), ago(10, client="kiosk")]
        self.assertEqual(sample_requests(log, NOW, size=3).requests, tuple(log))
        mobile = sample_requests(log, NOW, size=1, client="mobile")
        self.assertEqual(mobile.requests, (log[1],))
        self.assertEqual(counted(mobile), {"another client": 2})

    def test_the_latency_band_includes_its_first_value_and_excludes_its_second(self):
        log = [
            ago(40, took_ms=99),
            ago(30, took_ms=100),
            ago(20, took_ms=199),
            ago(10, took_ms=200),
        ]
        sample = sample_requests(log, NOW, size=2, took_ms=(100, 200))
        self.assertEqual(sample.requests, (log[1], log[2]))
        self.assertEqual(counted(sample), {"outside the latency band": 2})


class WideningTest(unittest.TestCase):
    LOG = (ago(25 * HOUR), ago(20 * HOUR), ago(5 * HOUR), ago(3 * HOUR), ago(HOUR))

    def test_too_few_matches_in_the_narrow_window_widen_it(self):
        log = [*self.LOG, ago(10)]
        sample = sample_requests(log, NOW, size=3, window_hours=2, widen_to_hours=24)
        self.assertEqual(sample.window_hours, 24)
        self.assertEqual(sample.narrow_matched, 2)
        self.assertEqual(sample.matched, 5)
        self.assertEqual(len(sample.requests), 3)
        self.assertLessEqual(set(sample.requests), set(log[1:]))
        self.assertEqual(counted(sample), {WINDOW: 1, NOT_DRAWN: 2})

    def test_enough_matches_in_the_narrow_window_keep_it(self):
        log = [*self.LOG, ago(10)]
        sample = sample_requests(log, NOW, size=2, window_hours=2, widen_to_hours=24)
        self.assertEqual(sample.window_hours, 2)
        self.assertIsNone(sample.narrow_matched)
        self.assertEqual(sample.matched, 2)
        self.assertEqual(sample.requests, (ago(HOUR), ago(10)))
        self.assertEqual(counted(sample), {WINDOW: 4})

    def test_a_wide_window_that_is_narrower_than_the_narrow_one_is_an_error(self):
        log = [ago(30 * HOUR), ago(10)]
        with self.assertRaises(ValueError):
            sample_requests(log, NOW, size=1, window_hours=48, widen_to_hours=24)
        sample = sample_requests(log, NOW, size=2, window_hours=48, widen_to_hours=48)
        self.assertEqual((sample.window_hours, sample.matched), (48, 2))

    def test_a_narrow_window_with_no_match_widens_and_says_so(self):
        sample = sample_requests(self.LOG[:3], NOW, size=1)
        self.assertEqual(sample.window_hours, 24)
        self.assertEqual(sample.narrow_matched, 0)
        self.assertEqual(sample.matched, 2)
        self.assertEqual(len(sample.requests), 1)
        self.assertIn(sample.requests[0], self.LOG[1:3])
        self.assertEqual(counted(sample), {WINDOW: 1, NOT_DRAWN: 1})

    def test_no_match_even_in_the_wide_window_raises_empty_sample_error(self):
        self.assertTrue(issubclass(EmptySampleError, LookupError))
        for log in (
            [],
            [ago(25 * HOUR)],
            [ago(25 * HOUR), ago(10, traffic="shadow"), ago(0)],
        ):
            with self.subTest(log=log), self.assertRaises(EmptySampleError):
                sample_requests(log, NOW, size=5)

    def test_a_pool_smaller_than_size_is_returned_whole_in_time_order(self):
        sample = sample_requests(self.LOG, NOW, size=10)
        self.assertEqual(sample.requests, tuple(self.LOG[1:]))
        self.assertEqual(sample.matched, 4)
        self.assertEqual(sample.window_hours, 24)
        self.assertEqual(sample.narrow_matched, 1)
        self.assertEqual(sample.excluded.get(NOT_DRAWN, 0), 0)


class AccountingTest(unittest.TestCase):
    def test_a_request_that_fails_several_filters_is_counted_under_the_first(self):
        every = {"traffic": "replay", "use_case": "suggest", "client": "kiosk"}
        log = [
            ago(3 * HOUR, took_ms=999, **every),
            ago(60, took_ms=999, **every),
            ago(50, took_ms=999, use_case="suggest", client="kiosk"),
            ago(40, took_ms=999, client="kiosk"),
            ago(30, took_ms=999),
            ago(20),
            ago(0, took_ms=999, **every),
        ]
        sample = sample_requests(log, NOW, size=1, client="web", took_ms=(0, 500))
        self.assertEqual(sample.requests, (ago(20),))
        self.assertEqual(
            counted(sample),
            {
                WINDOW: 2,
                "replay traffic": 1,
                "use case suggest": 1,
                "another client": 1,
                "outside the latency band": 1,
            },
        )

    def test_every_request_is_counted_once_under_the_first_reason_that_removes_it(
        self,
    ):
        log = mixed_log(seed=1)
        used = set()
        for size in (50, 2000):
            for client, took_ms in ((None, None), ("mobile", (100, 300))):
                with self.subTest(size=size, client=client):
                    narrow = sum(
                        first_reason(request, 2, client, took_ms) is None
                        for request in log
                    )
                    hours = 2 if narrow >= size else 24
                    used.add(hours)
                    sample = sample_requests(
                        log, NOW, size=size, client=client, took_ms=took_ms, seed=5
                    )
                    self.assertEqual(sample.window_hours, hours)
                    reasons = Counter(
                        first_reason(request, hours, client, took_ms) for request in log
                    )
                    self.assertEqual(sample.matched, reasons.pop(None))
                    left_out = counted(sample)
                    left_out.pop(NOT_DRAWN, None)
                    self.assertEqual(left_out, dict(reasons))
        self.assertEqual(used, {2, 24})

    def test_matched_and_the_reasons_other_than_not_drawn_add_up_to_the_log(self):
        log = mixed_log(seed=2)
        for size in (1, 50, 400, 2000, 5000):
            with self.subTest(size=size):
                sample = sample_requests(log, NOW, size=size)
                left_out = sum(
                    count
                    for reason, count in sample.excluded.items()
                    if reason != NOT_DRAWN
                )
                self.assertEqual(sample.matched + left_out, len(log))

    def test_not_drawn_is_matched_minus_size(self):
        log = [ago(minute) for minute in range(100, 0, -1)]
        for size, not_drawn in ((1, 99), (30, 70), (99, 1), (100, 0), (150, 0)):
            with self.subTest(size=size):
                sample = sample_requests(log, NOW, size=size)
                self.assertEqual(sample.matched, 100)
                self.assertEqual(sample.excluded.get(NOT_DRAWN, 0), not_drawn)


class DrawTest(unittest.TestCase):
    def test_the_sample_is_size_different_requests_of_the_pool_in_time_order(self):
        log = mixed_log(seed=3)
        pool = [request for request in log if first_reason(request, 2) is None]
        sample = sample_requests(log, NOW, size=40, seed=11)
        self.assertGreater(len(pool), 40)
        self.assertEqual(len(sample.requests), 40)
        self.assertEqual(len(set(sample.requests)), 40)
        self.assertLessEqual(set(sample.requests), set(pool))
        positions = [log.index(request) for request in sample.requests]
        self.assertEqual(positions, sorted(positions))

    def test_the_same_seed_draws_the_same_sample_and_another_seed_another(self):
        log = mixed_log(seed=4)
        first = sample_requests(log, NOW, size=40, seed=7)
        self.assertEqual(sample_requests(log, NOW, size=40, seed=7), first)
        self.assertNotEqual(
            sample_requests(log, NOW, size=40, seed=8).requests, first.requests
        )

    def test_no_parameter_filters_on_what_the_system_returned(self):
        self.assertEqual(
            set(inspect.signature(sample_requests).parameters),
            {
                "log",
                "now_minute",
                "size",
                "window_hours",
                "widen_to_hours",
                "use_case",
                "client",
                "took_ms",
                "seed",
            },
        )


class OnlyRandom:
    """A generator that offers random() and nothing else."""

    __slots__ = ("_next",)

    def __init__(self, seed):
        self._next = random.Random(seed).random

    def random(self):
        return self._next()


class DrawPositionsTest(unittest.TestCase):
    def test_positions_are_size_different_values_below_count_in_ascending_order(
        self,
    ):
        for count, size in ((1, 1), (10, 3), (100, 99), (1000, 7), (5, 0)):
            for seed in range(20):
                with self.subTest(count=count, size=size, seed=seed):
                    positions = draw_positions(count, size, random.Random(seed))
                    self.assertEqual(len(set(positions)), size)
                    self.assertEqual(positions, sorted(positions))
                    self.assertTrue(all(0 <= p < count for p in positions))

    def test_a_draw_of_every_position_returns_every_position(self):
        for count in (0, 1, 5, 50):
            with self.subTest(count=count):
                self.assertEqual(
                    draw_positions(count, count, random.Random(3)), list(range(count))
                )

    def test_the_draw_calls_only_random_on_the_generator(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                self.assertEqual(
                    draw_positions(50, 10, OnlyRandom(seed)),
                    draw_positions(50, 10, random.Random(seed)),
                )

    def test_every_position_is_drawn_about_equally_often(self):
        draws = 3000
        counts = Counter()
        for seed in range(draws):
            counts.update(draw_positions(10, 3, random.Random(seed)))
        # Each position is in a draw with probability 3/10: 900 times on
        # average, with a standard deviation of sqrt(3000 * 0.3 * 0.7) = 25.
        for position in range(10):
            with self.subTest(position=position):
                self.assertLess(abs(counts[position] - draws * 3 / 10), 100)

    def test_every_set_of_positions_is_drawn_about_equally_often(self):
        draws = 3000
        sets = Counter(
            tuple(draw_positions(5, 2, random.Random(seed))) for seed in range(draws)
        )
        # 10 sets of 2 positions out of 5: 300 draws each on average, with a
        # standard deviation of sqrt(3000 * 0.1 * 0.9) = 16.
        self.assertEqual(len(sets), 10)
        for positions, count in sets.items():
            with self.subTest(positions=positions):
                self.assertLess(abs(count - draws / 10), 70)


if __name__ == "__main__":
    unittest.main()
