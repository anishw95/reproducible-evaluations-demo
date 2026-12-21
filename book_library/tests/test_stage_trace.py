"""Tests for book_library/stage_trace.py: the stored form of a trace, the byte
cap, and what fate() and funnel() read back from it.

Most tests use a four-boundary trace built here. The last ones store a real
trace from pipeline.search().

    python3 -m unittest discover -s book_library/tests
"""

import json
import sys
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from pipeline import WORDS_X_POPULARITY, Config, search
from stage_trace import (
    EXAMPLE_IDS,
    Dropped,
    Kept,
    Snapshot,
    cap,
    fate,
    funnel,
    not_captured,
    store,
)

LARGE = 10**6
BOTH = {"available_now": 0.05, "new_arrival": 0.03}
SHARD_NOTES = {"shards selected": 2, "shards answered": 2, "shards down": []}

COLLECTION = Snapshot(
    "shard collection",
    kept=(
        Kept("a", 0, 1, 3.0, {"words": 2.0, "popularity": 1.5}),
        Kept("b", 0, 2, 2.0),
        Kept("c", 1, 1, 2.5),
        Kept("d", 1, 2, 1.5),
        Kept("e", 1, 3, 1.0),
    ),
    notes=SHARD_NOTES,
    ranked_per_source=True,
)
FAN_OUT = Snapshot(
    "fan-out",
    kept=(
        Kept("a", 0, 1, 3.0, {"words": 2.0, "popularity": 1.5}),
        Kept("b", 0, 2, 2.0),
        Kept("c", 1, 1, 2.5),
        Kept("d", 1, 2, 1.5),
    ),
    dropped=(Dropped("e", 1, 3, 1.0, "shard cutoff", "rank 3 > top 2 on shard 1"),),
    notes={**SHARD_NOTES, "cutoff": 2},
    ranked_per_source=True,
)
MERGE = Snapshot(
    "first-phase merge",
    kept=(
        Kept("a", 0, 1, 3.0),
        Kept("c", 1, 2, 2.5),
        Kept("b", 0, 3, 2.0),
        Kept("d", 1, 4, 1.5),
    ),
)
PAGE = Snapshot(
    "final page",
    kept=(
        Kept("a", 0, 1, 3.08, boosts=BOTH),
        Kept("c", 1, 2, 2.55, boosts={"available_now": 0.05}),
        Kept("b", 0, 3, 2.0),
    ),
    dropped=(Dropped("d", 1, 4, 1.5, "page cutoff", "rank 4 > top 3"),),
    notes={"cutoff": 3},
)
TRACE = (COLLECTION, FAN_OUT, MERGE, PAGE)

# (boundary, total, per source, dropped total, dropped by reason), counted by hand.
COUNTS = [
    ("shard collection", 5, {"0": 2, "1": 3}, 0, {}),
    ("fan-out", 4, {"0": 2, "1": 2}, 1, {"shard cutoff": 1}),
    ("first-phase merge", 4, {"0": 2, "1": 2}, 0, {}),
    ("final page", 3, {"0": 2, "1": 1}, 1, {"page cutoff": 1}),
]
CAPS = (0, 1, 2, 60, 200, LARGE)

BASELINE = Config("baseline")
CANDIDATE = Config("candidate", first_phase=WORDS_X_POPULARITY)
EXAMPLE = "the war of the worlds"


def counts(stored):
    return [
        (
            snapshot["boundary"],
            snapshot["total"],
            snapshot["per_source"],
            snapshot["dropped_total"],
            snapshot["dropped_by_reason"],
        )
        for snapshot in stored
    ]


def compact_size(value):
    return len(json.dumps(value, separators=(",", ":")).encode())


def marker(size, max_bytes):
    return {"not_captured": True, "size_bytes": size, "max_bytes": max_bytes}


def answers(story):
    return [answer for _, answer in story]


class StoreTest(unittest.TestCase):
    def test_the_counts_are_complete_whatever_the_byte_cap(self):
        for max_bytes in CAPS:
            self.assertEqual(counts(store(TRACE, max_bytes)), COUNTS, max_bytes)

    def test_the_boundary_notes_and_rank_scope_are_kept_whatever_the_byte_cap(self):
        for max_bytes in CAPS:
            stored = store(TRACE, max_bytes)
            self.assertEqual(
                [(s["boundary"], s["notes"], s["ranked_per_source"]) for s in stored],
                [(s.boundary, s.notes, s.ranked_per_source) for s in TRACE],
            )

    def test_example_ids_hold_the_first_ids_whatever_the_byte_cap(self):
        self.assertEqual(EXAMPLE_IDS, 3)
        for max_bytes in CAPS:
            stored = store(TRACE, max_bytes)
            self.assertEqual(
                [snapshot["example_ids"] for snapshot in stored],
                [["a", "b", "c"], ["a", "b", "c"], ["a", "c", "b"], ["a", "c", "b"]],
            )
        short = Snapshot("final page", kept=(Kept("z", 0, 1, 1.0),))
        self.assertEqual(store((short,), 0)[0]["example_ids"], ["z"])

    def test_a_list_under_the_cap_is_stored_whole_as_plain_rows(self):
        page = store(TRACE, LARGE)[3]
        a = {
            "id": "a",
            "source": 0,
            "rank": 1,
            "score": 3.08,
            "parts": {},
            "boosts": BOTH,
        }
        c = {
            "id": "c",
            "source": 1,
            "rank": 2,
            "score": 2.55,
            "parts": {},
            "boosts": {"available_now": 0.05},
        }
        b = {"id": "b", "source": 0, "rank": 3, "score": 2.0, "parts": {}, "boosts": {}}
        d = {
            "id": "d",
            "source": 1,
            "rank": 4,
            "score": 1.5,
            "reason": "page cutoff",
            "detail": "rank 4 > top 3",
        }
        self.assertEqual(page["kept"], [a, c, b])
        self.assertEqual(page["dropped"], [d])

    def test_each_list_is_whole_or_a_marker_never_shorter_at_every_cap(self):
        wholes = [
            {
                "kept": [asdict(row) for row in snapshot.kept],
                "dropped": [asdict(row) for row in snapshot.dropped],
            }
            for snapshot in TRACE
        ]
        biggest = max(compact_size(lists["kept"]) for lists in wholes)
        markers, whole = 0, 0
        for max_bytes in range(biggest + 3):
            stored = store(TRACE, max_bytes)
            self.assertEqual(counts(stored), COUNTS, max_bytes)
            for snapshot, lists in zip(stored, wholes):
                for name, rows in lists.items():
                    size = compact_size(rows)
                    expected = rows if size <= max_bytes else marker(size, max_bytes)
                    where = f"{snapshot['boundary']} {name} at {max_bytes} bytes"
                    self.assertEqual(snapshot[name], expected, where)
                    markers += not_captured(snapshot[name])
                    whole += not not_captured(snapshot[name])
        self.assertGreater(markers, 0)
        self.assertGreater(whole, 0)

    def test_an_empty_list_stays_empty_when_it_fits(self):
        stored = store(TRACE, 2)
        self.assertEqual(stored[0]["dropped"], [])
        self.assertTrue(not_captured(stored[0]["kept"]))

    def test_the_stored_form_survives_json_unchanged(self):
        for max_bytes in CAPS:
            stored = store(TRACE, max_bytes)
            self.assertEqual(json.loads(json.dumps(stored)), stored, max_bytes)


class CapTest(unittest.TestCase):
    def test_a_value_exactly_at_the_cap_is_kept(self):
        self.assertEqual(len('{"a":[1,2]}'), 11)
        self.assertEqual(cap({"a": [1, 2]}, 11), {"a": [1, 2]})

    def test_a_value_one_byte_over_the_cap_is_replaced_by_the_marker(self):
        self.assertEqual(
            cap({"a": [1, 2]}, 10),
            {"not_captured": True, "size_bytes": 11, "max_bytes": 10},
        )

    def test_the_size_is_the_length_of_the_compact_json_text(self):
        value = ["a b", {"k": 1.5, "l": [True, None]}]
        text = '["a b",{"k":1.5,"l":[true,null]}]'
        self.assertEqual(cap(value, 0)["size_bytes"], len(text))
        self.assertEqual(cap(value, len(text)), value)

    def test_an_empty_list_is_two_bytes(self):
        self.assertEqual(cap([], 2), [])
        self.assertEqual(cap([], 1), marker(2, 1))


class NotCapturedTest(unittest.TestCase):
    def test_the_marker_is_not_captured(self):
        self.assertTrue(not_captured(cap(["x"], 0)))
        self.assertTrue(not_captured(json.loads(json.dumps(cap(["x"], 0)))))

    def test_nothing_but_the_marker_is_not_captured(self):
        for value in (
            [],
            ["x"],
            {},
            [cap(["x"], 0)],
            {"not_captured": False, "size_bytes": 3, "max_bytes": 0},
            {"not_captured": 1, "size_bytes": 3, "max_bytes": 0},
            {"not_captured": "true", "size_bytes": 3, "max_bytes": 0},
            {"id": "a", "source": 0, "rank": 1, "score": 1.0},
            None,
            "not_captured",
        ):
            self.assertFalse(not_captured(value), value)


class FateTest(unittest.TestCase):
    def test_a_candidate_alive_to_the_end_has_a_rank_at_each_boundary(self):
        self.assertEqual(
            fate(store(TRACE, LARGE), "a"),
            [
                ("shard collection", "rank 1 of 2 on shard 0"),
                ("fan-out", "rank 1 of 2 on shard 0"),
                ("first-phase merge", "rank 1"),
                ("final page", "rank 1 (available_now +0.05, new_arrival +0.03)"),
            ],
        )

    def test_a_rank_before_the_merge_counts_within_its_shard(self):
        self.assertEqual(
            answers(fate(store(TRACE, LARGE), "c")),
            [
                "rank 1 of 3 on shard 1",
                "rank 1 of 2 on shard 1",
                "rank 2",
                "rank 2 (available_now +0.05)",
            ],
        )

    def test_after_a_drop_every_later_boundary_is_not_reached(self):
        self.assertEqual(
            answers(fate(store(TRACE, LARGE), "e")),
            [
                "rank 3 of 3 on shard 1",
                "DROPPED: shard cutoff (rank 3 > top 2 on shard 1)",
                "not reached",
                "not reached",
            ],
        )

    def test_a_drop_at_the_last_boundary_gives_its_reason_and_detail(self):
        self.assertEqual(
            answers(fate(store(TRACE, LARGE), "d"))[-1],
            "DROPPED: page cutoff (rank 4 > top 3)",
        )

    def test_a_candidate_on_no_list_of_the_first_boundary_was_not_matched(self):
        self.assertEqual(
            answers(fate(store(TRACE, LARGE), "zzz")),
            ["not matched", "not reached", "not reached", "not reached"],
        )

    def test_a_candidate_that_a_silent_shard_may_hold_was_not_collected(self):
        down = {"shards selected": 2, "shards answered": 1, "shards down": [1]}
        trace = (
            Snapshot(
                "shard collection",
                kept=COLLECTION.kept[:2],
                notes=down,
                ranked_per_source=True,
            ),
            Snapshot(
                "fan-out", kept=COLLECTION.kept[:2], notes=down, ranked_per_source=True
            ),
        )
        story = answers(fate(store(trace, LARGE), "c"))
        self.assertTrue(story[0].startswith("not collected: "), story)
        self.assertEqual(story[1], "not reached")
        self.assertEqual(
            answers(fate(store(trace, LARGE), "a"))[0], "rank 1 of 2 on shard 0"
        )

    def test_a_kept_list_that_was_not_captured_gives_unknown_at_that_boundary(self):
        stored = store(TRACE, LARGE)
        stored[0]["kept"] = cap(stored[0]["kept"], 0)
        for candidate in ("a", "b", "c", "d", "e", "zzz"):
            story = answers(fate(stored, candidate))
            self.assertEqual(story[0], "unknown (not captured)", candidate)
        self.assertEqual(answers(fate(stored, "a"))[1], "rank 1 of 2 on shard 0")
        self.assertEqual(
            answers(fate(stored, "e"))[1],
            "DROPPED: shard cutoff (rank 3 > top 2 on shard 1)",
        )

    def test_a_candidate_that_no_later_list_holds_was_not_matched(self):
        # The next boundary keeps or drops every candidate that was alive, and
        # both of its lists were captured. So the candidate was never alive.
        stored = store(TRACE, LARGE)
        stored[0]["kept"] = cap(stored[0]["kept"], 0)
        self.assertEqual(
            answers(fate(stored, "zzz")),
            ["unknown (not captured)", "not matched", "not reached", "not reached"],
        )

    def test_a_candidate_never_seen_is_absent_when_a_list_of_drops_was_not_captured(
        self,
    ):
        stored = store(TRACE, LARGE)
        stored[0]["kept"] = cap(stored[0]["kept"], 0)
        stored[0]["dropped"] = cap(stored[0]["dropped"], 0)
        story = answers(fate(stored, "zzz"))
        self.assertEqual(story[0], "unknown (not captured)")
        self.assertEqual(
            story[1],
            "absent: it never matched, or a boundary that was not captured dropped it",
        )
        self.assertEqual(story[2:], ["not reached", "not reached"])

    def test_a_candidate_on_a_captured_kept_list_has_its_rank_when_the_drops_are_a_marker(
        self,
    ):
        stored = store(TRACE, LARGE)
        stored[1]["dropped"] = cap(stored[1]["dropped"], 0)
        self.assertEqual(answers(fate(stored, "a"))[1], "rank 1 of 2 on shard 0")

    def test_a_drop_beside_a_kept_list_that_was_not_captured_is_named_once_it_is_sure(
        self,
    ):
        # The drop of "e" is captured, but another copy of "e" could be alive
        # in the kept list that was not captured. The next boundary settles it.
        stored = store(TRACE, LARGE)
        stored[1]["kept"] = cap(stored[1]["kept"], 0)
        self.assertEqual(
            answers(fate(stored, "e")),
            [
                "rank 3 of 3 on shard 1",
                "unknown (not captured)",
                "gone: fan-out dropped it: shard cutoff (rank 3 > top 2 on shard 1)",
                "not reached",
            ],
        )

    def test_a_dropped_copy_does_not_end_the_story_of_a_candidate_that_is_alive(self):
        # Two shards return "a". The merge drops one copy and keeps the other.
        merge = Snapshot(
            "first-phase merge",
            kept=(Kept("a", 0, 1, 3.0), Kept("c", 1, 2, 2.5)),
            dropped=(Dropped("a", 1, 2, 3.0, "duplicate", "same record on shard 0"),),
        )
        page = Snapshot("final page", kept=(Kept("a", 0, 1, 3.0),))
        whole = store((merge, page), LARGE)
        self.assertEqual(answers(fate(whole, "a")), ["rank 1", "rank 1"])
        capped = store((merge, page), LARGE)
        capped[0]["kept"] = cap(capped[0]["kept"], 0)
        self.assertEqual(
            answers(fate(capped, "a")), ["unknown (not captured)", "rank 1"]
        )

    def test_a_drop_whose_reason_was_not_captured_is_still_a_drop(self):
        stored = store(TRACE, LARGE)
        stored[1]["dropped"] = cap(stored[1]["dropped"], 0)
        self.assertEqual(
            answers(fate(stored, "e")),
            [
                "rank 3 of 3 on shard 1",
                "DROPPED: the reason was not captured",
                "not reached",
                "not reached",
            ],
        )

    def test_a_candidate_seen_before_a_gap_in_the_drops_is_gone(self):
        stored = store(TRACE, LARGE)
        stored[1]["kept"] = cap(stored[1]["kept"], 0)
        stored[1]["dropped"] = cap(stored[1]["dropped"], 0)
        self.assertEqual(
            answers(fate(stored, "e")),
            [
                "rank 3 of 3 on shard 1",
                "unknown (not captured)",
                "gone: a boundary that was not captured dropped it",
                "not reached",
            ],
        )

    def test_a_drop_beside_a_gap_in_the_drops_is_named_with_the_other_cause(self):
        # "e" has a captured drop at the fan-out, whose kept list is a marker.
        # The drops of the merge are a marker too, so either boundary could be
        # the one that ended it.
        stored = store(TRACE, LARGE)
        stored[1]["kept"] = cap(stored[1]["kept"], 0)
        stored[2]["kept"] = cap(stored[2]["kept"], 0)
        stored[2]["dropped"] = cap(stored[2]["dropped"], 0)
        self.assertEqual(
            answers(fate(stored, "e")),
            [
                "rank 3 of 3 on shard 1",
                "unknown (not captured)",
                "unknown (not captured)",
                (
                    "gone: fan-out dropped it: shard cutoff (rank 3 > top 2 on shard 1),"
                    " or a boundary that was not captured dropped it"
                ),
            ],
        )

    def test_a_candidate_seen_before_a_gap_in_the_kept_lists_only_is_missing(self):
        # No list of drops has "a", and every list of drops was captured.
        trace = (
            Snapshot("s0", kept=(Kept("a", 0, 1, 5.0),)),
            Snapshot("s1", kept=(Kept("a", 0, 1, 5.0),)),
            Snapshot("s2", kept=()),
        )
        stored = store(trace, LARGE)
        stored[1]["kept"] = cap(stored[1]["kept"], 0)
        self.assertEqual(
            answers(fate(stored, "a")),
            [
                "rank 1",
                "unknown (not captured)",
                "missing: the trace does not say what dropped it",
            ],
        )

    def test_with_every_list_a_marker_every_answer_is_unknown(self):
        stored = store(TRACE, 0)
        for candidate in ("a", "e", "zzz"):
            self.assertEqual(
                answers(fate(stored, candidate)), ["unknown (not captured)"] * 4
            )

    def test_an_alive_candidate_on_no_list_of_the_next_boundary_is_missing(self):
        stored = store(TRACE, LARGE)
        stored[3]["kept"] = [row for row in stored[3]["kept"] if row["id"] != "a"]
        story = answers(fate(stored, "a"))
        self.assertEqual(story[2], "rank 1")
        self.assertTrue(story[3].startswith("missing: "), story)

    def test_a_candidate_never_seen_may_be_on_a_silent_shard_after_an_unknown_boundary(
        self,
    ):
        down = {"shards selected": 2, "shards answered": 1, "shards down": [1]}
        trace = (
            Snapshot(
                "shard collection",
                kept=COLLECTION.kept[:2],
                notes=down,
                ranked_per_source=True,
            ),
            Snapshot("first-phase merge", kept=(Kept("a", 0, 1, 3.0),)),
        )
        stored = store(trace, LARGE)
        stored[0]["kept"] = cap(stored[0]["kept"], 0)
        self.assertEqual(
            answers(fate(stored, "c")),
            [
                "unknown (not captured)",
                "not collected: a shard that did not answer may hold it",
            ],
        )
        stored[0]["dropped"] = cap(stored[0]["dropped"], 0)
        story = answers(fate(stored, "c"))
        self.assertEqual(story[0], "unknown (not captured)")
        self.assertIn("a shard that did not answer holds it", story[1])
        self.assertTrue(story[1].startswith("absent: it never matched, "), story)

    def test_a_candidate_that_a_boosted_one_passes_is_behind_it(self):
        sort = Snapshot(
            "second-phase sort",
            kept=(Kept("a", 0, 1, 0.90), Kept("b", 0, 2, 0.88), Kept("c", 1, 3, 0.86)),
        )
        reorder = Snapshot(
            "second-phase reorder",
            kept=(
                Kept("b", 0, 1, 0.93, boosts={"available_now": 0.05}),
                Kept("c", 1, 2, 0.91, boosts={"available_now": 0.05}),
                Kept("a", 0, 3, 0.90),
            ),
        )
        stored = store((sort, reorder), LARGE)
        self.assertEqual(
            answers(fate(stored, "a")),
            [
                "rank 1",
                "rank 3, behind b (available_now +0.05), c (available_now +0.05)",
            ],
        )
        self.assertEqual(
            answers(fate(stored, "c")), ["rank 3", "rank 2 (available_now +0.05)"]
        )

    def test_a_candidate_is_not_behind_a_record_without_a_boost(self):
        sort = Snapshot(
            "second-phase sort", kept=(Kept("a", 0, 1, 0.90), Kept("b", 0, 2, 0.80))
        )
        reorder = Snapshot(
            "second-phase reorder", kept=(Kept("b", 0, 1, 0.95), Kept("a", 0, 2, 0.90))
        )
        story = answers(fate(store((sort, reorder), LARGE), "a"))
        self.assertEqual(story, ["rank 1", "rank 2"])

    def test_a_candidate_is_not_behind_a_boosted_record_that_is_new_on_the_list(self):
        sort = Snapshot("second-phase sort", kept=(Kept("a", 0, 1, 0.90),))
        reorder = Snapshot(
            "second-phase reorder",
            kept=(
                Kept("n", 1, 1, 0.95, boosts={"available_now": 0.05}),
                Kept("a", 0, 2, 0.90),
            ),
        )
        story = answers(fate(store((sort, reorder), LARGE), "a"))
        self.assertEqual(story, ["rank 1", "rank 2"])

    def test_behind_is_said_only_at_the_boundary_where_the_record_was_passed(self):
        boosted = (
            Kept("b", 0, 1, 0.93, boosts={"available_now": 0.05}),
            Kept("a", 0, 2, 0.90),
        )
        trace = (
            Snapshot(
                "first-phase merge", kept=(Kept("a", 0, 1, 2.0), Kept("b", 0, 2, 1.0))
            ),
            Snapshot(
                "second-phase sort", kept=(Kept("a", 0, 1, 0.90), Kept("b", 0, 2, 0.88))
            ),
            Snapshot("second-phase reorder", kept=boosted),
            Snapshot("final page", kept=boosted),
        )
        self.assertEqual(
            answers(fate(store(trace, LARGE), "a")),
            ["rank 1", "rank 1", "rank 2, behind b (available_now +0.05)", "rank 2"],
        )

    def test_a_candidate_is_not_behind_anyone_right_after_the_shards_ranked_alone(self):
        # Before the merge, a rank counts within one shard, so the ranks of
        # two shards say nothing about who was first.
        fan_out = Snapshot(
            "fan-out",
            kept=(Kept("a", 0, 1, 2.0), Kept("x", 1, 1, 3.0), Kept("b", 1, 2, 1.0)),
            ranked_per_source=True,
        )
        merge = Snapshot(
            "first-phase merge",
            kept=(
                Kept("b", 1, 1, 3.05, boosts={"available_now": 0.05}),
                Kept("x", 1, 2, 3.0),
                Kept("a", 0, 3, 2.0),
            ),
        )
        story = answers(fate(store((fan_out, merge), LARGE), "a"))
        self.assertEqual(story, ["rank 1 of 1 on shard 0", "rank 3"])

    def test_a_candidate_is_not_behind_one_that_was_above_it_before_the_boost(self):
        sort = Snapshot(
            "second-phase sort", kept=(Kept("a", 0, 1, 0.90), Kept("b", 0, 2, 0.80))
        )
        reorder = Snapshot(
            "second-phase reorder",
            kept=(
                Kept("a", 0, 1, 0.95, boosts={"available_now": 0.05}),
                Kept("b", 0, 2, 0.83, boosts={"new_arrival": 0.03}),
            ),
        )
        story = answers(fate(store((sort, reorder), LARGE), "b"))
        self.assertEqual(story, ["rank 2", "rank 2 (new_arrival +0.03)"])

    def test_no_candidate_is_behind_another_when_the_boundary_before_ranks_per_shard(
        self,
    ):
        for candidate in ("a", "b", "c", "d"):
            for _, answer in fate(store(TRACE, LARGE), candidate):
                self.assertNotIn("behind", answer)

    def test_fate_reads_the_stored_form_after_json_the_same_way(self):
        stored = store(TRACE, LARGE)
        reloaded = json.loads(json.dumps(stored))
        for candidate in ("a", "b", "c", "d", "e", "zzz"):
            self.assertEqual(fate(reloaded, candidate), fate(stored, candidate))


class FunnelTest(unittest.TestCase):
    def test_the_funnel_has_one_row_per_boundary_with_the_counts(self):
        expected = [
            (boundary, total, per_source, reasons)
            for boundary, total, per_source, _, reasons in COUNTS
        ]
        for max_bytes in (0, LARGE):
            self.assertEqual(funnel(store(TRACE, max_bytes)), expected, max_bytes)


class RealTraceTest(unittest.TestCase):
    def test_the_stored_candidate_trace_drops_the_ebook_at_the_first_phase_cutoff(self):
        trace = search(CANDIDATE, EXAMPLE).trace
        shard_rows = []
        for snapshot in trace[:2]:
            (row,) = [row for row in snapshot.kept if row.id == "b439"]
            on_shard = sum(other.source == row.source for other in snapshot.kept)
            shard_rows.append(f"rank {row.rank} of {on_shard} on shard {row.source}")
        self.assertEqual(
            fate(store(trace, LARGE), "b439"),
            [
                ("shard collection", shard_rows[0]),
                ("fan-out", shard_rows[1]),
                ("first-phase merge", "rank 16"),
                (
                    "first-phase reorder",
                    "DROPPED: first-phase cutoff (rank 16 > top 12)",
                ),
                ("second-phase sort", "not reached"),
                ("second-phase reorder", "not reached"),
                ("final page", "not reached"),
            ],
        )

    def test_the_stored_baseline_trace_ends_with_the_ebook_first_and_both_boosts(self):
        story = fate(store(search(BASELINE, EXAMPLE).trace, LARGE), "b439")
        self.assertEqual(
            story[-2:],
            [
                (
                    "second-phase reorder",
                    "rank 1 (available_now +0.05, new_arrival +0.03)",
                ),
                ("final page", "rank 1 (available_now +0.05, new_arrival +0.03)"),
            ],
        )
        self.assertFalse([answer for _, answer in story if "DROPPED" in answer])

    def test_a_small_cap_keeps_every_count_and_turns_each_full_list_into_a_marker(
        self,
    ):
        trace = search(CANDIDATE, EXAMPLE).trace
        large, small = store(trace, LARGE), store(trace, 2)
        for raw, whole, capped in zip(trace, large, small):
            self.assertEqual(
                {
                    key: value
                    for key, value in capped.items()
                    if key not in ("kept", "dropped")
                },
                {
                    key: value
                    for key, value in whole.items()
                    if key not in ("kept", "dropped")
                },
            )
            self.assertEqual(capped["total"], len(raw.kept))
            self.assertEqual(capped["dropped_total"], len(raw.dropped))
            self.assertEqual(
                capped["per_source"],
                {str(s): n for s, n in Counter(r.source for r in raw.kept).items()},
            )
            self.assertEqual(
                capped["dropped_by_reason"],
                dict(Counter(r.reason for r in raw.dropped)),
            )
            for name in ("kept", "dropped"):
                if whole[name]:
                    size = compact_size(whole[name])
                    self.assertEqual(capped[name], marker(size, 2), raw.boundary)
                else:
                    self.assertEqual(capped[name], [], raw.boundary)
        self.assertEqual(funnel(small), funnel(large))
        self.assertEqual(
            answers(fate(small, "b439")), ["unknown (not captured)"] * len(trace)
        )

    def test_a_record_only_on_a_shard_that_did_not_answer_was_not_collected(self):
        trace = search(BASELINE, EXAMPLE, frozenset({0})).trace
        story = answers(fate(store(trace, LARGE), "b439"))
        self.assertTrue(story[0].startswith("not collected: "), story)
        self.assertEqual(story[1:], ["not reached"] * 6)

    def test_a_real_record_that_a_rule_moves_down_is_behind_the_boosted_record(self):
        trace = search(BASELINE, "the great gatsby").trace
        story = dict(fate(store(trace, LARGE), "b280"))
        self.assertEqual(story["second-phase sort"], "rank 1")
        self.assertEqual(
            story["second-phase reorder"], "rank 2, behind b281 (available_now +0.05)"
        )
        self.assertEqual(story["final page"], "rank 2")
        above = {row.id: row for row in trace[5].kept}["b281"]
        self.assertEqual(above.rank, 1)
        self.assertEqual(above.boosts, {"available_now": 0.05})
        self.assertEqual({row.id: row.rank for row in trace[4].kept}["b281"], 2)

    def test_a_real_record_that_two_shards_hold_is_alive_when_the_kept_list_is_a_marker(
        self,
    ):
        found = search(CANDIDATE, EXAMPLE)
        (duplicate,) = found.trace[2].dropped
        self.assertEqual(duplicate.reason, "duplicate")
        whole = store(found.trace, LARGE)
        stored = store(found.trace, compact_size(whole[2]["kept"]) - 1)
        self.assertTrue(not_captured(stored[2]["kept"]))
        self.assertFalse(not_captured(stored[2]["dropped"]))
        story = dict(fate(stored, duplicate.id))
        self.assertEqual(story["first-phase merge"], "unknown (not captured)")
        rank = found.page.index(duplicate.id) + 1
        self.assertEqual(story["first-phase reorder"], f"rank {rank}")
        self.assertTrue(story["final page"].startswith(f"rank {rank}"), story)
        self.assertEqual(
            dict(fate(whole, duplicate.id))["first-phase merge"], f"rank {rank}"
        )

    def test_a_real_record_that_matches_no_query_word_is_not_matched_under_the_cap(
        self,
    ):
        stored = store(search(BASELINE, "coming of age").trace, 4096)
        self.assertTrue(not_captured(stored[0]["kept"]))
        self.assertFalse([s for s in stored if not_captured(s["dropped"])])
        self.assertEqual(
            answers(fate(stored, "b001"))[:3],
            ["unknown (not captured)", "not matched", "not reached"],
        )

    def test_a_stored_real_trace_survives_json_unchanged(self):
        for found in (
            search(CANDIDATE, EXAMPLE),
            search(BASELINE, EXAMPLE, frozenset({0}), ranker_up=False),
        ):
            for max_bytes in (2, 4096, LARGE):
                stored = store(found.trace, max_bytes)
                self.assertEqual(json.loads(json.dumps(stored)), stored, max_bytes)


if __name__ == "__main__":
    unittest.main()
