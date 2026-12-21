"""Tests for book_library/noise.py, on changes and runs built here.

Nothing in this file imports the rest of the demo, so these tests show that
the module works on its own.

    python3 -m unittest discover -s book_library/tests
"""

import math
import random
import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from noise import (
    INCONCLUSIVE,
    NOISE,
    NOT_TRUSTED,
    SIGNAL,
    T_95,
    change,
    compare,
    critical_t,
    interval,
    spread,
    verdict,
)


def t_density(x, df):
    """The density of Student's t with df degrees of freedom."""
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2))
    return scale / math.sqrt(df * math.pi) * (1 + x * x / df) ** (-(df + 1) / 2)


def t_cdf(t, df, steps=2000):
    """P(T <= t) for t >= 0, with Simpson's rule on [0, t]."""
    h = t / steps
    total = t_density(0.0, df) + t_density(t, df)
    total += 4 * math.fsum(
        t_density((2 * i - 1) * h, df) for i in range(1, steps // 2 + 1)
    )
    total += 2 * math.fsum(t_density(2 * i * h, df) for i in range(1, steps // 2))
    return 0.5 + total * h / 3


def margin_over_standard_error(changes):
    mean, _, high = interval(changes)
    return (high - mean) / (statistics.stdev(changes) / math.sqrt(len(changes)))


def steady(values):
    """A run of one system per pair, healthy, with the value given for the pair."""
    return lambda pair: (values[pair - 1], "")


def healthy_except(side, pair, complaint):
    """Runs of A and of C that are healthy, except the run of one side in one pair."""

    def system(this_side):
        def run(this_pair):
            unhealthy = (this_side, this_pair) == (side, pair)
            return 0.8, complaint if unhealthy else ""

        return run

    return system("A"), system("C")


class CriticalValueTest(unittest.TestCase):
    def test_the_integration_agrees_with_the_closed_form_for_1_degree_of_freedom(self):
        for t in (0.5, 1.0, 4.0, 12.706):
            with self.subTest(t=t):
                self.assertAlmostEqual(
                    t_cdf(t, 1), 0.5 + math.atan(t) / math.pi, places=9
                )

    def test_each_value_of_the_table_leaves_2_5_percent_in_the_upper_tail(self):
        self.assertEqual(len(T_95), 30)
        for df, t in enumerate(T_95, start=1):
            with self.subTest(df=df, t=t):
                self.assertAlmostEqual(t_cdf(t, df), 0.975, delta=0.0005)
                self.assertEqual(critical_t(df), t)

    def test_beyond_the_table_the_value_leaves_2_5_percent_in_the_upper_tail(self):
        for df in (31, 32, 39, 60, 120, 500, 5000):
            with self.subTest(df=df):
                self.assertAlmostEqual(t_cdf(critical_t(df), df), 0.975, delta=0.00002)

    def test_beyond_the_table_the_value_agrees_with_a_printed_table(self):
        for df, t in ((40, 2.021), (60, 2.000), (120, 1.980), (10**9, 1.960)):
            with self.subTest(df=df):
                self.assertAlmostEqual(critical_t(df), t, places=3)
        self.assertAlmostEqual(critical_t(10**12), 1.959964, places=6)

    def test_fewer_than_1_degree_of_freedom_raises_value_error(self):
        for df in (0, -1, -5):
            with self.subTest(df=df), self.assertRaises(ValueError):
                critical_t(df)

    def test_the_value_falls_as_the_degrees_of_freedom_rise(self):
        values = [critical_t(df) for df in range(1, 200)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(len(set(values)), len(values))


class IntervalTest(unittest.TestCase):
    def test_the_interval_of_1_2_3_4_by_hand(self):
        # mean = 10 / 4 = 2.5
        # variance = (1.5^2 + 0.5^2 + 0.5^2 + 1.5^2) / 3 = 5 / 3
        # standard error = sqrt(5 / 3 / 4) = sqrt(5 / 12)
        # 3 degrees of freedom: t = 3.182
        mean, low, high = interval([1.0, 2.0, 3.0, 4.0])
        margin = 3.182 * math.sqrt(5 / 12)
        self.assertAlmostEqual(mean, 2.5)
        self.assertAlmostEqual(low, 2.5 - margin)
        self.assertAlmostEqual(high, 2.5 + margin)

    def test_the_interval_is_symmetric_around_the_mean(self):
        rng = random.Random(9)
        for count in (2, 3, 8, 31, 32, 60):
            with self.subTest(count=count):
                mean, low, high = interval([rng.gauss(1, 2) for _ in range(count)])
                self.assertLess(low, mean)
                self.assertAlmostEqual(mean - low, high - mean)

    def test_fewer_than_2_changes_raise_value_error(self):
        for changes in ([], [1.5]):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                interval(changes)

    def test_equal_changes_give_an_interval_of_width_0(self):
        for changes in ([0.0, 0.0], [1.25] * 8, [-3.5] * 40):
            with self.subTest(changes=changes):
                self.assertEqual(interval(changes), (changes[0],) * 3)

    def test_the_critical_value_is_t_of_the_degrees_of_freedom_up_to_31_changes(self):
        # Two-sided 95% values of Student's t, from a printed table.
        for count, t in ((2, 12.706), (4, 3.182), (8, 2.365), (11, 2.228), (31, 2.042)):
            with self.subTest(count=count):
                changes = [float(n % 5) for n in range(count)]
                self.assertAlmostEqual(margin_over_standard_error(changes), t)

    def test_more_than_31_changes_use_t_of_their_degrees_of_freedom(self):
        # Two-sided 95% values of Student's t, from a printed table.
        for count, t in ((32, 2.040), (41, 2.021), (61, 2.000), (121, 1.980)):
            with self.subTest(count=count):
                changes = [float(n % 5) for n in range(count)]
                self.assertAlmostEqual(margin_over_standard_error(changes), t, places=3)


class VerdictTest(unittest.TestCase):
    def assert_row(self, changes, expected, min_effect=None):
        options = {} if min_effect is None else {"min_effect": min_effect}
        self.assertEqual(verdict(changes, **options), expected)

    def test_an_interval_entirely_below_0_with_a_mean_of_minus_1_5_is_signal(self):
        changes = [-1.3, -1.7, -1.5, -1.5]
        mean, _, high = interval(changes)
        self.assertAlmostEqual(mean, -1.5)
        self.assertLess(high, 0)
        self.assert_row(changes, SIGNAL)

    def test_an_interval_entirely_above_0_with_a_mean_of_1_2_is_signal(self):
        changes = [1.0, 1.4, 1.2, 1.2]
        mean, low, _ = interval(changes)
        self.assertAlmostEqual(mean, 1.2)
        self.assertGreater(low, 0)
        self.assert_row(changes, SIGNAL)

    def test_an_interval_inside_half_a_percent_either_side_is_noise(self):
        changes = [0.1, -0.1, 0.0, 0.0]
        _, low, high = interval(changes)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertGreater(low, -0.5)
        self.assertLess(high, 0.5)
        self.assert_row(changes, NOISE)

    def test_an_interval_inside_half_a_percent_that_excludes_0_is_noise(self):
        changes = [0.2, 0.3, 0.25, 0.25]
        _, low, high = interval(changes)
        self.assertGreater(low, 0)
        self.assertLess(high, 0.5)
        self.assert_row(changes, NOISE)

    def test_an_interval_that_excludes_0_with_a_mean_of_0_45_reaching_past_0_5_is_inconclusive(
        self,
    ):
        changes = [0.3, 0.6, 0.45, 0.45]
        mean, low, high = interval(changes)
        self.assertAlmostEqual(mean, 0.45)
        self.assertGreater(low, 0)
        self.assertGreater(high, 0.5)
        self.assert_row(changes, INCONCLUSIVE)

    def test_an_interval_that_includes_0_and_reaches_past_0_5_is_inconclusive(self):
        for changes in ([-1.0, 1.0, 0.5, -0.5], [0.1, 0.9, 0.5, 0.5]):
            with self.subTest(changes=changes):
                _, low, high = interval(changes)
                self.assertLess(low, 0)
                self.assertGreater(high, 0.5)
                self.assert_row(changes, INCONCLUSIVE)

    def test_a_mean_of_exactly_min_effect_with_an_interval_that_excludes_0_is_signal(
        self,
    ):
        self.assert_row([0.5, 0.5, 0.5], SIGNAL)
        self.assert_row([-0.5, -0.5, -0.5], SIGNAL)

    def test_a_custom_min_effect_moves_the_line(self):
        self.assert_row([0.2, 0.3, 0.25, 0.25], SIGNAL, min_effect=0.2)
        self.assert_row([1.0, 1.4, 1.2, 1.2], NOISE, min_effect=2.0)
        self.assert_row([0.3, 0.6, 0.45, 0.45], SIGNAL, min_effect=0.4)
        self.assert_row([0.3, 0.6, 0.45, 0.45], NOISE, min_effect=0.7)


class CompareTest(unittest.TestCase):
    def test_compare_runs_a_then_c_for_pair_1_then_for_pair_2_and_so_on(self):
        calls = []

        def system(side):
            def run(pair):
                calls.append((side, pair))
                return 0.8, ""

            return run

        compare(system("A"), system("C"), pairs=4)
        self.assertEqual(
            calls,
            [
                ("A", 1),
                ("C", 1),
                ("A", 2),
                ("C", 2),
                ("A", 3),
                ("C", 3),
                ("A", 4),
                ("C", 4),
            ],
        )

    def test_the_change_of_a_pair_is_c_minus_a_in_percent_of_a(self):
        # Pair 1: (3 - 2) / 2 * 100 = 50. Pair 2: (5 - 4) / 4 * 100 = 25.
        # mean 37.5, standard error sqrt((12.5^2 + 12.5^2) / 1 / 2) = 12.5,
        # 1 degree of freedom: t = 12.706.
        result = compare(steady([2.0, 4.0]), steady([3.0, 5.0]), pairs=2)
        self.assertEqual(result.pairs, 2)
        self.assertAlmostEqual(result.mean, 37.5)
        self.assertAlmostEqual(result.low, 37.5 - 12.706 * 12.5)
        self.assertAlmostEqual(result.high, 37.5 + 12.706 * 12.5)
        self.assertEqual(result.verdict, INCONCLUSIVE)

    def test_a_complaint_from_either_side_makes_the_comparison_not_trusted(self):
        for side, pair in (("A", 3), ("C", 1), ("C", 8)):
            with self.subTest(side=side, pair=pair):
                complaint = "12.0% of its responses are incomplete"
                result = compare(*healthy_except(side, pair, complaint), pairs=8)
                self.assertEqual(result.verdict, NOT_TRUSTED)
                self.assertEqual((result.mean, result.low, result.high), (None,) * 3)
                self.assertEqual(result.pairs, 8)
                self.assertRegex(result.reason, rf"\bpair {pair}\b")
                self.assertRegex(result.reason, rf"\b{side}\b")
                self.assertIn("12.0% of its responses are incomplete", result.reason)

    def test_a_baseline_value_of_0_makes_the_comparison_not_trusted(self):
        result = compare(steady([0.8, 0.0, 0.8]), steady([0.8, 0.8, 0.8]), pairs=3)
        self.assertEqual(result.verdict, NOT_TRUSTED)
        self.assertEqual((result.mean, result.low, result.high), (None,) * 3)
        self.assertRegex(result.reason, r"^pair 2, run A: its value is 0")

    def test_a_candidate_value_of_0_is_a_change_of_minus_100_percent(self):
        result = compare(steady([0.8, 0.8]), steady([0.0, 0.0]), pairs=2)
        self.assertEqual(result.verdict, SIGNAL)
        self.assertEqual((result.mean, result.low, result.high), (-100.0,) * 3)

    def test_a_change_is_in_percent_of_the_size_of_the_baseline(self):
        self.assertEqual(change(2.0, 3.0), 50.0)
        self.assertEqual(change(4.0, 3.0), -25.0)
        self.assertEqual(change(-2.0, -1.0), 50.0)
        self.assertEqual(change(-2.0, -3.0), -50.0)
        result = compare(steady([-2.0, -2.0]), steady([-1.0, -1.0]), pairs=2)
        self.assertEqual((result.mean, result.verdict), (50.0, SIGNAL))

    def test_the_complaint_of_a_run_is_kept_when_its_value_is_0(self):
        result = compare(
            lambda pair: (0.0, "12.0% of its responses are incomplete"),
            steady([0.8, 0.8]),
            pairs=2,
        )
        self.assertEqual(
            result.reason, "pair 1, run A: 12.0% of its responses are incomplete"
        )

    def test_a_value_of_0_of_run_a_is_named_before_the_complaint_of_run_c(self):
        result = compare(
            steady([0.0, 0.8]), lambda pair: (0.8, "C is unhealthy"), pairs=2
        )
        self.assertRegex(result.reason, r"^pair 1, run A: its value is 0")

    def test_run_a_is_named_before_run_c_of_the_same_pair(self):
        result = compare(
            lambda pair: (0.8, "A is unhealthy" if pair == 2 else ""),
            lambda pair: (0.8, "C is unhealthy"),
            pairs=3,
        )
        self.assertEqual(result.reason, "pair 1, run C: C is unhealthy")
        result = compare(
            lambda pair: (0.8, "A is unhealthy"),
            lambda pair: (0.8, "C is unhealthy"),
            pairs=3,
        )
        self.assertEqual(result.reason, "pair 1, run A: A is unhealthy")

    def test_8_pairs_of_equal_values_are_noise(self):
        result = compare(steady([0.8] * 8), steady([0.8] * 8))
        self.assertEqual(result.pairs, 8)
        self.assertEqual((result.mean, result.low, result.high), (0.0, 0.0, 0.0))
        self.assertEqual(result.verdict, NOISE)
        self.assertEqual(result.reason, "")

    def test_compare_passes_min_effect_to_the_verdict(self):
        # Each pair changes by (100.3 - 100) / 100 * 100 = 0.3 percent.
        baseline, candidate = steady([100.0] * 8), steady([100.3] * 8)
        self.assertEqual(compare(baseline, candidate).verdict, NOISE)
        self.assertEqual(compare(baseline, candidate, min_effect=0.2).verdict, SIGNAL)


class SpreadTest(unittest.TestCase):
    def test_spread_is_the_range_in_percent_of_the_mean(self):
        # mean (2 + 3 + 7) / 3 = 4. (7 - 2) / 4 * 100 = 125.
        self.assertAlmostEqual(spread([2.0, 3.0, 7.0]), 125.0)
        # mean 10. (12 - 8) / 10 * 100 = 40.
        self.assertAlmostEqual(spread([10.0, 8.0, 12.0, 10.0]), 40.0)
        self.assertEqual(spread([0.8, 0.8, 0.8]), 0.0)


def noisy(rng, mean, sd):
    return lambda pair: (rng.gauss(mean, sd), "")


class CalibrationTest(unittest.TestCase):
    SEEDS = 400

    def share_of_signals(self, candidate_mean):
        signals = 0
        for seed in range(self.SEEDS):
            rng = random.Random(seed)
            result = compare(noisy(rng, 0.80, 0.01), noisy(rng, candidate_mean, 0.01))
            signals += result.verdict == SIGNAL
        return signals / self.SEEDS

    def test_the_interval_holds_the_true_mean_in_95_percent_of_experiments(self):
        # 20,000 experiments: the share has a standard error of 0.15 points.
        # With 1.96 in place of t, 8 changes would give about 91%.
        for count in (3, 8, 31, 32, 40):
            with self.subTest(count=count):
                rng = random.Random(count)
                held = 0
                for _ in range(20000):
                    _, low, high = interval([rng.gauss(1.0, 2.0) for _ in range(count)])
                    held += low <= 1.0 <= high
                self.assertAlmostEqual(held / 20000, 0.95, delta=0.006)

    def test_a_system_compared_with_itself_is_a_signal_in_fewer_than_8_percent(self):
        self.assertLessEqual(self.share_of_signals(0.80), 0.08)

    def test_a_true_difference_of_5_percent_is_signal_nearly_always(self):
        self.assertGreaterEqual(self.share_of_signals(0.80 * 1.05), 0.95)


class AlternationTest(unittest.TestCase):
    def test_a_drift_reports_a_change_many_times_larger_when_runs_are_blocked(self):
        # One system whose value grows by 0.1 on every run, from 100.
        def drifting():
            runs = iter(range(16))
            return lambda pair: (100 + 0.1 * next(runs), "")

        system = drifting()
        alternating = compare(system, system)

        system = drifting()
        a_runs = [system(pair)[0] for pair in range(1, 9)]
        c_runs = [system(pair)[0] for pair in range(1, 9)]
        blocked = compare(steady(a_runs), steady(c_runs))

        # Alternating: pair k compares run 2k - 2 with run 2k - 1, a gap of 1
        # run. Blocked: pair k compares run k - 1 with run k + 7, a gap of 8.
        self.assertAlmostEqual(
            alternating.mean,
            statistics.fmean(0.1 / (100 + 0.2 * (k - 1)) * 100 for k in range(1, 9)),
        )
        self.assertAlmostEqual(
            blocked.mean,
            statistics.fmean(0.8 / (100 + 0.1 * (k - 1)) * 100 for k in range(1, 9)),
        )
        self.assertGreater(blocked.mean, 7 * alternating.mean)
        self.assertEqual(alternating.verdict, NOISE)
        self.assertEqual(blocked.verdict, SIGNAL)


if __name__ == "__main__":
    unittest.main()
