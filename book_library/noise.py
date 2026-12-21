"""Decide whether a difference between two systems is larger than the noise.

The protocol:

    1. Run the baseline (A) and the candidate (C) in turn: A, C, A, C, ...
       Each A and the C after it are one pair.
    2. For each pair, take the change from A to C in percent.
    3. Compute the mean of those changes and its 95% confidence interval.
    4. Give one of four verdicts, see verdict() and compare().
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

SIGNAL = "signal"
NOISE = "noise"
INCONCLUSIVE = "inconclusive"
NOT_TRUSTED = "not trusted"

# The smallest change, in percent, that is worth acting on.
MIN_EFFECT = 0.5

# Two-sided 95% critical values of Student's t, for 1 to 30 degrees of freedom.
T_95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


@dataclass(frozen=True)
class Comparison:
    """The result of comparing a candidate with a baseline over several pairs.

    mean, low, and high are in percent of the baseline. They are None when
    the verdict is NOT_TRUSTED, and reason then names the run that failed.
    """

    pairs: int
    mean: float | None
    low: float | None
    high: float | None
    verdict: str
    reason: str = ""


def spread(values: Sequence[float]) -> float:
    """Return the gap between the highest and the lowest value, in percent of the mean."""
    return (max(values) - min(values)) / (math.fsum(values) / len(values)) * 100


def critical_t(degrees_of_freedom: int) -> float:
    """Return the two-sided 95% critical value of Student's t.

    Beyond the table, a series in 1 / degrees_of_freedom around the normal
    value 1.96 gives the value to 4 decimals.
    """
    if degrees_of_freedom < 1:
        raise ValueError("the degrees of freedom must be at least 1")
    if degrees_of_freedom <= len(T_95):
        return T_95[degrees_of_freedom - 1]
    z, df = 1.959964, degrees_of_freedom
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def change(a: float, c: float) -> float:
    """Return the change from a to c, in percent of the size of a."""
    return (c - a) / abs(a) * 100


def interval(changes: Sequence[float]) -> tuple[float, float, float]:
    """Return the mean of the changes and its 95% confidence interval.

    The interval is the mean plus and minus t standard errors, with
    Student's t for one degree of freedom fewer than the number of changes.
    """
    count = len(changes)
    if count < 2:
        raise ValueError("a confidence interval needs at least 2 pairs")
    mean = math.fsum(changes) / count
    variance = math.fsum((change - mean) ** 2 for change in changes) / (count - 1)
    margin = critical_t(count - 1) * math.sqrt(variance / count)
    return mean, mean - margin, mean + margin


def verdict(changes: Sequence[float], min_effect: float = MIN_EFFECT) -> str:
    """Classify the changes of several pairs, given in percent.

    signal        the interval excludes 0, and the mean is at least min_effect
                  away from 0
    noise         the whole interval is closer to 0 than min_effect
    inconclusive  anything else: run more pairs
    """
    mean, low, high = interval(changes)
    if (low > 0 or high < 0) and abs(mean) >= min_effect:
        return SIGNAL
    if -min_effect < low and high < min_effect:
        return NOISE
    return INCONCLUSIVE


def compare(
    measure_a: Callable[[int], tuple[float, str]],
    measure_c: Callable[[int], tuple[float, str]],
    pairs: int = 8,
    min_effect: float = MIN_EFFECT,
) -> Comparison:
    """Run A and C in turn and classify the change from A to C.

    Each function takes the number of the pair, runs its system once, and
    returns the value of the run and a complaint. The complaint is an empty
    string when the run was healthy. One unhealthy run makes the whole
    comparison NOT_TRUSTED, because its value measures the environment. So
    does a run of A with the value 0, because a change from 0 has no
    percentage.
    """
    changes = []
    for pair in range(1, pairs + 1):
        (a, a_complaint), (c, c_complaint) = measure_a(pair), measure_c(pair)
        if not a_complaint and a == 0:
            a_complaint = "its value is 0, so a change in percent has no meaning"
        for side, complaint in (("A", a_complaint), ("C", c_complaint)):
            if complaint:
                reason = f"pair {pair}, run {side}: {complaint}"
                return Comparison(pairs, None, None, None, NOT_TRUSTED, reason)
        changes.append(change(a, c))
    mean, low, high = interval(changes)
    return Comparison(pairs, mean, low, high, verdict(changes, min_effect))
