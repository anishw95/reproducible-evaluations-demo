"""Tests for book_library/pipeline.py: the word matching, the scores, and the
trace that search() takes at each stage boundary.

The invariants of the trace run over every query of simulate.INTENTS, the
queries that the article's numbers come from.

    python3 -m unittest discover -s book_library/tests
"""

import hashlib
import math
import os
import subprocess
import sys
import unittest
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from catalog import (
    AUDIOBOOK,
    BY_ID,
    CATALOG,
    EBOOK,
    LARGE_PRINT,
    PRINT,
    STUDY_GUIDE,
    Book,
    copies_yesterday,
    shards_of,
)
from pipeline import (
    ENTRIES,
    FIRST_PHASE,
    WORDS,
    WORDS_THEN_POPULARITY,
    WORDS_X_POPULARITY,
    YESTERDAY,
    Config,
    Indexed,
    popularity,
    ranker_score,
    search,
    word_score,
    words_of,
)
from simulate import INTENTS
from stage_trace import BOUNDARIES

BASELINE = Config("baseline")
CANDIDATE = Config("candidate", first_phase=WORDS_X_POPULARITY)
FIX = Config("fix", first_phase=WORDS_THEN_POPULARITY)
CUSTOM = Config(
    "custom", shard_keep=3, first_phase_keep=7, second_phase_keep=6, page_size=4
)
EXAMPLE = "the war of the worlds"

COLLECTION, FAN_OUT, MERGE, FIRST_REORDER, SECOND_SORT, SECOND_REORDER, PAGE = range(7)
REASONS = {
    FAN_OUT: "shard cutoff",
    MERGE: "duplicate",
    FIRST_REORDER: "first-phase cutoff",
    SECOND_SORT: "second-phase cutoff",
    PAGE: "page cutoff",
}
EDITION_ORDER = (PRINT, EBOOK, AUDIOBOOK, LARGE_PRINT, STUDY_GUIDE)


@cache
def sweep():
    """Return (case, config, found) for every query under every config tried."""
    cases = []
    for config in (BASELINE, CANDIDATE, FIX, CUSTOM):
        for text in INTENTS:
            cases.append((f"{config.name}: {text!r}", config, search(config, text)))
    for text in INTENTS:
        found = search(BASELINE, text, frozenset({2}))
        cases.append((f"shard 2 down: {text!r}", BASELINE, found))
        found = search(BASELINE, text, ranker_up=False)
        cases.append((f"ranker down: {text!r}", BASELINE, found))
    return cases


def ids(rows):
    return [row.id for row in rows]


def on_source(rows, source):
    return [row for row in rows if row.source == source]


def keys(rows, with_source):
    return sorted((row.id, row.source) if with_source else row.id for row in rows)


def synthetic(title, kind=PRINT, author="nobody", topics="", fmt=(), pop=3.0):
    book = Book("x001", title, author, (topics,), kind, 6, 1, 400)
    return Indexed(
        book=book,
        title=frozenset(title.split()),
        author=frozenset(author.split()),
        topics=frozenset(topics.split()),
        format=frozenset(fmt),
        popularity=pop,
    )


def editions(title):
    return [ENTRIES[book.id] for book in CATALOG if book.title == title]


class WordsTest(unittest.TestCase):
    def test_words_are_lower_case(self):
        self.assertEqual(words_of("MOBY Dick"), {"moby", "dick"})

    def test_stopwords_are_dropped(self):
        self.assertEqual(words_of("The War of the Worlds"), {"war", "worlds"})

    def test_one_letter_words_are_dropped(self):
        self.assertEqual(words_of("H. G. Wells"), {"wells"})

    def test_an_apostrophe_is_removed_and_joins_the_word(self):
        self.assertEqual(
            words_of("Alice's Adventures in Wonderland"),
            {"alices", "adventures", "wonderland"},
        )

    def test_a_hyphen_splits_the_word(self):
        self.assertEqual(words_of("Moby-Dick"), {"moby", "dick"})
        self.assertEqual(
            words_of("Through the Looking-Glass"), {"through", "looking", "glass"}
        )

    def test_a_text_of_only_stopwords_has_no_words(self):
        self.assertEqual(words_of("The Of and to"), frozenset())


class WordScoreTest(unittest.TestCase):
    ENTRY = synthetic(
        "war worlds", kind=EBOOK, author="wells", topics="science fiction", fmt={EBOOK}
    )

    def test_a_title_word_counts_1(self):
        self.assertEqual(word_score(frozenset({"war"}), self.ENTRY), 1.0)

    def test_an_author_word_counts_1(self):
        self.assertEqual(word_score(frozenset({"wells"}), self.ENTRY), 1.0)

    def test_a_topic_word_counts_half(self):
        self.assertEqual(word_score(frozenset({"science"}), self.ENTRY), 0.5)

    def test_a_named_format_counts_half(self):
        self.assertEqual(word_score(frozenset({"ebook"}), self.ENTRY), 0.5)

    def test_the_word_score_adds_up_the_fields_and_ignores_other_words(self):
        query = frozenset({"war", "worlds", "wells", "science", "ebook", "zebra"})
        self.assertEqual(word_score(query, self.ENTRY), 4.0)

    def test_the_index_gives_a_format_word_only_to_ebooks_and_audiobooks(self):
        self.assertEqual(word_score(frozenset({"ebook"}), ENTRIES["b439"]), 0.5)
        self.assertEqual(word_score(frozenset({"audiobook"}), ENTRIES["b440"]), 0.5)
        self.assertEqual(word_score(frozenset({"audiobook"}), ENTRIES["b439"]), 0.0)
        for book_id in ("b001", "b003", "b005"):
            words = frozenset({"print", "large", "study", "guide", "ebook"})
            self.assertEqual(word_score(words, ENTRIES[book_id]), 0.0, book_id)

    def test_the_war_of_the_worlds_audiobook_matches_two_title_words_and_its_format(
        self,
    ):
        query = words_of("the war of the worlds audiobook")
        self.assertEqual(word_score(query, ENTRIES["b440"]), 2.5)
        self.assertEqual(word_score(query, ENTRIES["b439"]), 2.0)


class PopularityTest(unittest.TestCase):
    def test_popularity_is_log2_of_2_plus_the_checkouts(self):
        for checkouts, expected in ((0, 1.0), (2, 2.0), (6, 3.0), (14, 4.0), (30, 5.0)):
            self.assertEqual(popularity(checkouts), expected, checkouts)
        self.assertAlmostEqual(popularity(2000), math.log(2002) / math.log(2), 9)


class FirstPhaseTest(unittest.TestCase):
    def test_there_are_three_first_phase_formulas(self):
        self.assertEqual(
            set(FIRST_PHASE), {WORDS, WORDS_X_POPULARITY, WORDS_THEN_POPULARITY}
        )

    def test_words_ignores_popularity(self):
        self.assertEqual(FIRST_PHASE[WORDS](2.0, 3.0), 2.0)
        self.assertEqual(FIRST_PHASE[WORDS](2.0, 11.0), 2.0)

    def test_words_x_popularity_multiplies_them(self):
        self.assertEqual(FIRST_PHASE[WORDS_X_POPULARITY](2.0, 3.0), 6.0)
        self.assertEqual(FIRST_PHASE[WORDS_X_POPULARITY](1.5, 4.0), 6.0)

    def test_words_then_popularity_adds_a_hundredth_of_the_popularity(self):
        self.assertAlmostEqual(FIRST_PHASE[WORDS_THEN_POPULARITY](2.0, 3.0), 2.03)

    def test_words_then_popularity_never_lets_popularity_outweigh_half_a_word(self):
        top = max(popularity(book.checkouts) for book in CATALOG)
        formula = FIRST_PHASE[WORDS_THEN_POPULARITY]
        self.assertLess(formula(1.5, top), formula(2.0, popularity(0)))


class RankerScoreTest(unittest.TestCase):
    def test_a_record_whose_whole_title_is_in_the_query_beats_one_sharing_a_word(
        self,
    ):
        query = frozenset({"war", "worlds"})
        whole, one = synthetic("war worlds"), synthetic("war peace")
        self.assertGreater(ranker_score(query, whole), ranker_score(query, one))

    def test_the_war_of_the_worlds_ebook_beats_the_print_of_war_and_peace(self):
        query = words_of(EXAMPLE)
        self.assertEqual(BY_ID["b056"].label, "War and Peace (print)")
        self.assertGreater(
            ranker_score(query, ENTRIES["b439"]), ranker_score(query, ENTRIES["b056"])
        )

    def test_a_named_format_beats_every_other_edition_of_the_work(self):
        for fmt in (AUDIOBOOK, EBOOK):
            for book in CATALOG:
                if book.kind != fmt:
                    continue
                query = words_of(f"{book.title} {fmt}")
                with self.subTest(record=book.label):
                    named = ranker_score(query, ENTRIES[book.id])
                    for other in editions(book.title):
                        if other.book.id != book.id:
                            self.assertGreater(named, ranker_score(query, other))

    def test_without_a_format_print_beats_ebook_audiobook_large_print_study_guide(
        self,
    ):
        titles = {book.title for book in CATALOG}
        for title in sorted(titles):
            query = words_of(title)
            found = sorted(
                editions(title), key=lambda entry: EDITION_ORDER.index(entry.book.kind)
            )
            scores = [ranker_score(query, entry) for entry in found]
            with self.subTest(work=title):
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertEqual(len(set(scores)), len(scores))


class SearchTest(unittest.TestCase):
    def test_search_returns_at_most_page_size_ids_and_no_id_twice(self):
        for case, config, found in sweep():
            self.assertLessEqual(len(found.page), config.page_size, case)
            self.assertEqual(len(set(found.page)), len(found.page), case)
            self.assertEqual(list(found.page), ids(found.trace[PAGE].kept), case)

    def test_each_answering_shard_collects_every_record_that_shares_a_query_word(
        self,
    ):
        fields = {}
        for book in CATALOG:
            text = " ".join((book.title, book.author, *book.topics))
            fields[book.id] = words_of(text) | ({book.kind} & {EBOOK, AUDIOBOOK})
        for down in (frozenset(), frozenset({2})):
            for text in INTENTS:
                query = words_of(text)
                expected = sorted(
                    (book.id, shard)
                    for book in CATALOG
                    if fields[book.id] & query
                    for shard in shards_of(book)
                    if shard not in down
                )
                collected = search(BASELINE, text, down).trace[COLLECTION].kept
                self.assertEqual(keys(collected, True), expected, text)

    def test_the_first_phase_score_is_the_formula_of_the_config(self):
        formulas = {
            BASELINE: lambda words, checkouts: words,
            CANDIDATE: lambda words, checkouts: words * math.log2(2 + checkouts),
            FIX: lambda words, checkouts: words + 0.01 * math.log2(2 + checkouts),
        }
        for config, formula in formulas.items():
            for text in INTENTS:
                query = words_of(text)
                for row in search(config, text).trace[COLLECTION].kept:
                    words = word_score(query, ENTRIES[row.id])
                    checkouts = BY_ID[row.id].checkouts
                    self.assertEqual(row.parts["words"], words, text)
                    self.assertEqual(
                        row.parts["popularity"], round(math.log2(2 + checkouts), 2)
                    )
                    self.assertAlmostEqual(
                        row.score,
                        formula(words, checkouts),
                        delta=1e-4,
                        msg=f"{text}: {row}",
                    )

    def test_search_gives_the_same_result_for_the_same_arguments(self):
        for config in (BASELINE, CANDIDATE, FIX):
            first = search.__wrapped__(config, EXAMPLE)
            self.assertEqual(search.__wrapped__(config, EXAMPLE), first)
            self.assertEqual(search(config, EXAMPLE), first)

    def test_a_fresh_interpreter_gives_the_same_traces_whatever_the_hash_seed(self):
        for seed in ("0", "4242"):
            with self.subTest(seed=seed):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import test_pipeline; print(test_pipeline.traces_digest())",
                    ],
                    capture_output=True,
                    text=True,
                    cwd=Path(__file__).resolve().parent,
                    env={**os.environ, "PYTHONHASHSEED": seed},
                    check=False,
                    timeout=60,
                )
                self.assertEqual(
                    (result.stdout, result.stderr), (traces_digest() + "\n", "")
                )


def traces_digest():
    found = [
        search(config, text) for config in (BASELINE, CANDIDATE) for text in INTENTS
    ]
    return hashlib.sha256(repr(found).encode()).hexdigest()


class TraceInvariantsTest(unittest.TestCase):
    def test_the_trace_has_the_seven_boundaries_in_order(self):
        expected = (
            "shard collection",
            "fan-out",
            "first-phase merge",
            "first-phase reorder",
            "second-phase sort",
            "second-phase reorder",
            "final page",
        )
        self.assertEqual(BOUNDARIES, expected)
        for case, _, found in sweep():
            self.assertEqual(tuple(s.boundary for s in found.trace), expected, case)

    def test_every_candidate_alive_before_a_boundary_is_alive_after_it_or_dropped(
        self,
    ):
        for case, _, found in sweep():
            for at in range(FAN_OUT, PAGE + 1):
                before, now = found.trace[at - 1], found.trace[at]
                with_source = at <= MERGE
                self.assertEqual(
                    keys(before.kept, with_source),
                    keys(now.kept + now.dropped, with_source),
                    f"{case} at {now.boundary}",
                )

    def test_a_record_is_alive_at_most_once_from_the_merge_on(self):
        for case, _, found in sweep():
            for snapshot in found.trace[MERGE:]:
                alive = ids(snapshot.kept)
                self.assertEqual(len(set(alive)), len(alive), case)

    def test_ranks_count_from_1_without_gaps_and_scores_never_rise_down_a_list(self):
        for case, _, found in sweep():
            for at, snapshot in enumerate(found.trace):
                lists = (
                    [on_source(snapshot.kept, s) for s in range(4)]
                    if at <= FAN_OUT
                    else [list(snapshot.kept)]
                )
                for rows in lists:
                    where = f"{case} at {snapshot.boundary}"
                    ranks = [row.rank for row in rows]
                    self.assertEqual(ranks, list(range(1, len(rows) + 1)), where)
                    scores = [row.score for row in rows]
                    self.assertEqual(scores, sorted(scores, reverse=True), where)

    def test_only_the_first_two_boundaries_rank_within_one_shard(self):
        for case, _, found in sweep():
            flags = [snapshot.ranked_per_source for snapshot in found.trace]
            self.assertEqual(flags, [True, True] + [False] * 5, case)

    def test_each_cutoff_keeps_the_top_of_its_list_up_to_its_size(self):
        for case, config, found in sweep():
            trace = found.trace
            for source in range(4):
                collected = ids(on_source(trace[COLLECTION].kept, source))
                returned = ids(on_source(trace[FAN_OUT].kept, source))
                self.assertEqual(returned, collected[: config.shard_keep], case)
            self.assertEqual(
                ids(trace[FIRST_REORDER].kept),
                ids(trace[MERGE].kept)[: config.first_phase_keep],
                case,
            )
            self.assertEqual(
                len(trace[SECOND_SORT].kept),
                min(len(trace[FIRST_REORDER].kept), config.second_phase_keep),
                case,
            )
            self.assertEqual(
                ids(trace[PAGE].kept),
                ids(trace[SECOND_REORDER].kept)[: config.page_size],
                case,
            )

    def test_a_custom_config_holds_its_own_cutoffs(self):
        sizes = Counter()
        for text in INTENTS:
            trace = search(CUSTOM, text).trace
            per_shard = Counter(row.source for row in trace[FAN_OUT].kept)
            self.assertLessEqual(max(per_shard.values(), default=0), 3, text)
            self.assertLessEqual(len(trace[FIRST_REORDER].kept), 7, text)
            self.assertLessEqual(len(trace[SECOND_SORT].kept), 6, text)
            self.assertLessEqual(len(trace[PAGE].kept), 4, text)
            sizes[len(trace[PAGE].kept)] += 1
        self.assertGreater(sizes[4], 0)

    def test_every_drop_has_the_reason_of_its_stage_and_names_rank_and_cutoff(self):
        seen = set()
        for case, config, found in sweep():
            cutoffs = {
                FAN_OUT: config.shard_keep,
                FIRST_REORDER: config.first_phase_keep,
                SECOND_SORT: config.second_phase_keep,
                PAGE: config.page_size,
            }
            for at, snapshot in enumerate(found.trace):
                for row in snapshot.dropped:
                    where = f"{case} at {snapshot.boundary}: {row}"
                    self.assertEqual(row.reason, REASONS.get(at), where)
                    seen.add(row.reason)
                    if at == MERGE:
                        continue
                    detail = f"rank {row.rank} > top {cutoffs[at]}"
                    if at == FAN_OUT:
                        detail += f" on shard {row.source}"
                    self.assertEqual(row.detail, detail, where)
                    self.assertGreater(row.rank, cutoffs[at], where)
        self.assertEqual(seen, set(REASONS.values()))

    def test_a_duplicate_names_the_shard_of_the_copy_that_was_kept(self):
        duplicates = 0
        for case, _, found in sweep():
            merged = {row.id: row.source for row in found.trace[MERGE].kept}
            for row in found.trace[MERGE].dropped:
                kept_on = merged[row.id]
                self.assertNotEqual(kept_on, row.source, case)
                self.assertEqual(
                    row.detail, f"same record also came from shard {kept_on}", case
                )
                duplicates += 1
        self.assertGreater(duplicates, 0)


class DuplicateTest(unittest.TestCase):
    def test_a_record_that_two_shards_hold_is_kept_once_after_the_merge(self):
        book = BY_ID["b056"]
        self.assertEqual(len(shards_of(book)), 2)
        trace = search(BASELINE, "war and peace").trace
        returned = sorted(row.source for row in trace[FAN_OUT].kept if row.id == "b056")
        self.assertEqual(returned, sorted(shards_of(book)))
        alive = [row for row in trace[MERGE].kept if row.id == "b056"]
        dropped = [row for row in trace[MERGE].dropped if row.id == "b056"]
        self.assertEqual(len(alive), 1)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0].reason, "duplicate")
        self.assertEqual({alive[0].source, dropped[0].source}, set(shards_of(book)))
        self.assertIn("b056", search(BASELINE, "war and peace").page)


class ShardsDownTest(unittest.TestCase):
    def test_a_record_only_on_a_shard_that_did_not_answer_is_on_no_boundary(self):
        (shard,) = shards_of(BY_ID["b439"])
        trace = search(BASELINE, EXAMPLE, frozenset({shard})).trace
        for snapshot in trace:
            everyone = snapshot.kept + snapshot.dropped
            self.assertNotIn("b439", ids(everyone), snapshot.boundary)
            self.assertNotIn(shard, {row.source for row in everyone})

    def test_the_notes_say_which_shards_were_selected_answered_and_down(self):
        trace = search(BASELINE, EXAMPLE, frozenset({1})).trace
        for snapshot in trace[: FAN_OUT + 1]:
            notes = snapshot.notes
            self.assertEqual(notes["shards selected"], 4, snapshot.boundary)
            self.assertEqual(notes["shards answered"], 3, snapshot.boundary)
            self.assertEqual(notes["shards down"], [1], snapshot.boundary)
        notes = search(BASELINE, EXAMPLE).trace[COLLECTION].notes
        self.assertEqual(
            (notes["shards answered"], notes["shards down"]), (4, []), "all up"
        )

    def test_a_record_on_two_shards_survives_when_one_of_them_is_down(self):
        for shard in shards_of(BY_ID["b056"]):
            with self.subTest(down=shard):
                found = search(BASELINE, "war and peace", frozenset({shard}))
                self.assertIn("b056", found.page)
                self.assertEqual(ids(found.trace[MERGE].kept).count("b056"), 1)
                self.assertNotIn("b056", ids(found.trace[MERGE].dropped))


class RankerDownTest(unittest.TestCase):
    def test_the_notes_of_the_second_phase_sort_say_whether_it_fell_back(self):
        down = search(BASELINE, EXAMPLE, ranker_up=False).trace[SECOND_SORT]
        up = search(BASELINE, EXAMPLE).trace[SECOND_SORT]
        self.assertIs(down.notes["fallback"], True)
        self.assertIs(up.notes["fallback"], False)

    def test_without_the_ranker_the_second_phase_keeps_the_first_phase_order(self):
        changed = 0
        for config in (BASELINE, CANDIDATE):
            for text in INTENTS:
                first = search(config, text, ranker_up=False).trace[FIRST_REORDER]
                down = search(config, text, ranker_up=False).trace[SECOND_SORT]
                keep = config.second_phase_keep
                self.assertEqual(ids(down.kept), ids(first.kept)[:keep], text)
                self.assertEqual(
                    [row.score for row in down.kept],
                    [row.score for row in first.kept[:keep]],
                    text,
                )
                up = search(config, text).trace[SECOND_SORT]
                changed += ids(up.kept) != ids(first.kept)[:keep]
        self.assertGreater(changed, 0)


class BusinessRulesTest(unittest.TestCase):
    @staticmethod
    def expected_boosts(book_id, availability_yesterday=False):
        book = BY_ID[book_id]
        free = copies_yesterday(book) if availability_yesterday else book.copies
        boosts = {}
        if free > 0:
            boosts["available_now"] = 0.05
        if book.author == "H. G. Wells":
            boosts["new_arrival"] = 0.03
        return boosts

    def test_each_rule_fires_exactly_for_the_records_it_names(self):
        for case, config, found in sweep():
            yesterday = config.availability == YESTERDAY
            for snapshot in found.trace[SECOND_REORDER:]:
                for row in snapshot.kept:
                    self.assertEqual(
                        row.boosts, self.expected_boosts(row.id, yesterday), case
                    )

    def test_available_now_follows_yesterdays_copies_when_the_index_is_a_day_old(
        self,
    ):
        config = Config("stale", availability=YESTERDAY)
        flipped = 0
        for text in INTENTS:
            for row in search(config, text).trace[SECOND_REORDER].kept:
                self.assertEqual(row.boosts, self.expected_boosts(row.id, True), text)
                flipped += copies_yesterday(BY_ID[row.id]) != BY_ID[row.id].copies
        self.assertGreater(flipped, 0)

    def test_no_boost_is_applied_before_the_rules(self):
        for case, _, found in sweep():
            for snapshot in found.trace[:SECOND_REORDER]:
                boosted = [row for row in snapshot.kept if row.boosts]
                self.assertEqual(boosted, [], case)

    def test_the_score_after_the_rules_is_the_ranker_score_plus_the_boosts(self):
        for case, _, found in sweep():
            ranked = {row.id: row.score for row in found.trace[SECOND_SORT].kept}
            for row in found.trace[SECOND_REORDER].kept:
                expected = ranked[row.id] + sum(self.expected_boosts(row.id).values())
                self.assertAlmostEqual(row.score, expected, 4, case)

    def test_the_notes_count_how_often_each_rule_fired(self):
        for case, _, found in sweep():
            snapshot = found.trace[SECOND_REORDER]
            fired = Counter(name for row in snapshot.kept for name in row.boosts)
            notes = snapshot.notes["rules fired"]
            self.assertTrue(set(notes) <= {"available_now", "new_arrival"}, case)
            for name in ("available_now", "new_arrival"):
                self.assertEqual(notes.get(name, 0), fired[name], case)

    def test_yesterdays_availability_changes_only_the_order_of_a_page(self):
        reordered = 0
        for config in (BASELINE, CANDIDATE):
            stale = Config(config.name, config.first_phase, availability=YESTERDAY)
            for text in INTENTS:
                today, yesterday = search(config, text).page, search(stale, text).page
                self.assertEqual(sorted(today), sorted(yesterday), text)
                reordered += today != yesterday
        self.assertGreater(reordered, 0)


class ArticleScenarioTest(unittest.TestCase):
    def test_the_two_records_are_the_war_of_the_worlds_ebook_and_audiobook(self):
        self.assertEqual(BY_ID["b439"].label, "The War of the Worlds (ebook)")
        self.assertEqual(BY_ID["b440"].label, "The War of the Worlds (audiobook)")

    def test_the_baseline_ranks_the_ebook_first_and_the_audiobook_second(self):
        self.assertEqual(search(BASELINE, EXAMPLE).page[:2], ("b439", "b440"))

    def test_the_candidate_loses_the_ebook_at_the_first_phase_cutoff(self):
        found = search(CANDIDATE, EXAMPLE)
        self.assertNotIn("b439", found.page)
        trace = found.trace
        for snapshot in trace[:FIRST_REORDER]:
            self.assertIn("b439", ids(snapshot.kept), snapshot.boundary)
        (merged,) = [row for row in trace[MERGE].kept if row.id == "b439"]
        self.assertEqual(merged.parts, {"words": 2.0, "popularity": 3.0})
        self.assertEqual(merged.score, 2.0 * 3.0)
        (dropped,) = [row for row in trace[FIRST_REORDER].dropped if row.id == "b439"]
        self.assertEqual(
            (dropped.reason, dropped.detail, dropped.rank, dropped.score),
            ("first-phase cutoff", "rank 16 > top 12", 16, 6.0),
        )
        for snapshot in trace[FIRST_REORDER:]:
            self.assertNotIn("b439", ids(snapshot.kept), snapshot.boundary)

    def test_the_fix_puts_the_ebook_back_at_rank_1(self):
        self.assertEqual(search(FIX, EXAMPLE).page[0], "b439")


class EmptyQueryTest(unittest.TestCase):
    def test_a_query_that_matches_nothing_gives_an_empty_page_and_empty_snapshots(
        self,
    ):
        for text in ("zyzzyva quokka", "the of and", ""):
            with self.subTest(query=text):
                found = search(BASELINE, text)
                self.assertEqual(found.page, ())
                self.assertEqual(len(found.trace), 7)
                for snapshot in found.trace:
                    self.assertEqual((snapshot.kept, snapshot.dropped), ((), ()))


if __name__ == "__main__":
    unittest.main()
