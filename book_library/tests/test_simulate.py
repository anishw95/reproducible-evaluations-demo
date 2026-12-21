"""Tests for book_library/simulate.py: the request log, the raters, and the clusters.

The parameters of the simulation can still be tuned, so no test pins a drawn
value. The tests check the rules that the draws follow, their bounds, and
that two calls give the same result.

    python3 -m unittest discover -s book_library/tests
"""

import hashlib
import subprocess
import sys
import unittest
from collections import Counter
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

import pipeline
import simulate
from catalog import (
    AUDIOBOOK,
    BY_ID,
    CATALOG,
    EBOOK,
    LARGE_PRINT,
    NEW_COLLECTION,
    PRINT,
    SHARDS,
    STUDY_GUIDE,
    WORKS,
)
from simulate import (
    ANNOUNCED_HOUR,
    AUTHOR_SHARE,
    HOURLY,
    INTENTS,
    KIOSK,
    KIOSK_HOURS,
    LIVE,
    LOG_DAYS,
    MOBILE,
    NOW_HOUR,
    OK,
    RANKER_DEADLINE_MS,
    RATER_SLIP,
    RATERS,
    REPLAY,
    REQUEST_TIMEOUT_MS,
    SEARCH,
    SHADOW,
    SHARD_DEADLINE_MS,
    SUGGEST,
    TIMEOUT,
    TITLE_SHARE,
    TOPIC_SHARE,
    WARMUP,
    WEB,
    Environment,
    Intent,
    Response,
    Run,
    rule_grade,
)

BASELINE = pipeline.Config("baseline")
CANDIDATE = pipeline.Config("candidate", first_phase=pipeline.WORDS_X_POPULARITY)
CONFIGS = {config.name: config for config in (BASELINE, CANDIDATE)}
QUERIES = tuple(sorted(INTENTS))
ALWAYS_BUSY = Environment("always busy", 1.0)
NEW_TITLES = frozenset(title for title, *_ in NEW_COLLECTION)


def book(title, kind):
    return next(b for b in CATALOG if b.title == title and b.kind == kind)


def digest(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def digest_in_a_fresh_interpreter(expression):
    """Return the digest of an expression that a new Python process evaluates."""
    code = (
        "import hashlib, pipeline, simulate\n"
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


def about_new_collection(query):
    intent = INTENTS.get(query)
    return (intent is not None and intent.target in NEW_TITLES) or (
        "wells" in query.split()
    )


def shares(announced):
    texts, cumulative = simulate.query_mix(announced)
    return dict(zip(texts, (b - a for a, b in pairwise((0.0, *cumulative)))))


def missed(run, shard):
    """Return the positions of the responses of a run that lack one shard."""
    return [
        position
        for position, response in enumerate(run.responses)
        if not response.shards_answered[shard]
    ]


def slices(positions, gap):
    """Split ascending positions where two neighbours are more than gap apart."""
    groups = [[positions[0]]]
    for position in positions[1:]:
        if position - groups[-1][-1] > gap:
            groups.append([])
        groups[-1].append(position)
    return groups


def whole_catalog_run(run_id):
    """A run of one response whose page holds every record of the catalog."""
    page = tuple(b.id for b in CATALOG)
    response = Response(
        query="every record",
        status=OK,
        page=page,
        took_ms=70.0,
        shard_ms=(20.0,) * SHARDS,
        shards_answered=(True,) * SHARDS,
        merge_ms=1.0,
        ranker_ms=40.0,
        fallback=False,
        rules_ms=0.4,
    )
    return Run("baseline", run_id, (response,), ())


class RequestLogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = simulate.request_log()
        cls.day = simulate.requests_between(20 * 24, 21 * 24)

    def test_lines_come_in_time_order_and_inside_the_hours_asked_for(self):
        for first, end in ((0, 3), (19, 21), (NOW_HOUR - 2, NOW_HOUR)):
            with self.subTest(first=first, end=end):
                lines = simulate.requests_between(first, end)
                minutes = [line.minute for line in lines]
                self.assertEqual(minutes, sorted(minutes))
                self.assertEqual({m // 60 for m in minutes}, set(range(first, end)))

    def test_an_hour_has_the_same_lines_whichever_range_asks_for_it(self):
        self.assertEqual(
            simulate.requests_between(100, 102) + simulate.requests_between(102, 104),
            simulate.requests_between(100, 104),
        )

    def test_a_fresh_interpreter_builds_the_same_log(self):
        self.assertEqual(
            digest_in_a_fresh_interpreter("simulate.request_log()"),
            (digest(self.log) + "\n", ""),
        )

    def test_the_log_covers_exactly_the_days_that_it_keeps_up_to_now(self):
        minutes = [line.minute for line in self.log]
        self.assertEqual(minutes, sorted(minutes))
        self.assertEqual(
            {m // 60 for m in minutes}, set(range(NOW_HOUR - LOG_DAYS * 24, NOW_HOUR))
        )

    def test_the_requests_of_an_hour_are_within_10_percent_of_its_hourly_count(self):
        counts = Counter(line.minute // 60 for line in self.log)
        outside = [
            (hour, count, HOURLY[hour % 24])
            for hour, count in sorted(counts.items())
            if abs(count - HOURLY[hour % 24]) > 0.1 * HOURLY[hour % 24] + 0.5
        ]
        self.assertEqual(outside, [])

    def test_kiosk_requests_occur_only_while_the_kiosks_are_open(self):
        self.assertEqual({line.client for line in self.log}, {WEB, MOBILE, KIOSK})
        hours = {(line.minute // 60) % 24 for line in self.log if line.client == KIOSK}
        self.assertLessEqual(hours, set(KIOSK_HOURS))

    def test_a_day_is_about_90_percent_live_7_percent_shadow_and_3_percent_replay(self):
        counts = Counter(line.traffic for line in self.day)
        self.assertEqual(set(counts), {LIVE, SHADOW, REPLAY})
        for traffic, share in ((LIVE, 0.90), (SHADOW, 0.07), (REPLAY, 0.03)):
            with self.subTest(traffic=traffic):
                self.assertAlmostEqual(
                    counts[traffic] / len(self.day), share, delta=0.01
                )

    def test_a_day_is_about_85_percent_search_and_the_rest_suggest(self):
        counts = Counter(line.use_case for line in self.day)
        self.assertEqual(set(counts), {SEARCH, SUGGEST})
        self.assertAlmostEqual(counts[SEARCH] / len(self.day), 0.85, delta=0.01)

    def test_every_search_query_is_a_query_that_a_reader_can_type(self):
        searched = {line.query for line in self.log if line.use_case == SEARCH}
        self.assertEqual(searched - INTENTS.keys(), set())

    def test_a_suggest_request_carries_the_start_of_a_query_that_a_reader_can_type(
        self,
    ):
        starts = {text[:length] for text in INTENTS for length in range(1, 7)}
        suggested = {line.query for line in self.log if line.use_case == SUGGEST}
        self.assertTrue(suggested)
        self.assertEqual(suggested - starts, set())

    def test_a_suggest_request_carries_3_to_6_characters_or_a_whole_shorter_query(
        self,
    ):
        suggested = {line.query for line in self.log if line.use_case == SUGGEST}
        self.assertEqual({text for text in suggested if len(text) > 6}, set())
        short = {text for text in suggested if len(text) < 3}
        self.assertLessEqual(short, set(INTENTS))
        self.assertEqual({len(text) for text in suggested - short}, {3, 4, 5, 6})

    def test_before_the_newsletter_no_search_asks_for_the_new_collection(self):
        searches = [line for line in self.log if line.use_case == SEARCH]
        before = [line.query for line in searches if line.minute < ANNOUNCED_HOUR * 60]
        after = [line.query for line in searches if line.minute >= ANNOUNCED_HOUR * 60]
        self.assertTrue(before)
        self.assertEqual(
            sorted({query for query in before if about_new_collection(query)}), []
        )
        self.assertTrue(any(about_new_collection(query) for query in after))


class QueryMixTest(unittest.TestCase):
    def test_the_cumulative_shares_rise_to_1(self):
        for announced in (False, True):
            with self.subTest(announced=announced):
                texts, cumulative = simulate.query_mix(announced)
                self.assertEqual(len(texts), len(cumulative))
                self.assertEqual(len(set(texts)), len(texts))
                self.assertGreater(cumulative[0], 0)
                self.assertTrue(all(a < b for a, b in pairwise(cumulative)))
                self.assertAlmostEqual(cumulative[-1], 1.0, places=9)

    def test_title_author_and_topic_queries_have_their_shares(self):
        for announced in (False, True):
            by_kind = Counter()
            for text, share in shares(announced).items():
                by_kind[INTENTS[text].kind] += share
            for kind, share in (
                ("title", TITLE_SHARE),
                ("author", AUTHOR_SHARE),
                ("topic", TOPIC_SHARE),
            ):
                with self.subTest(announced=announced, kind=kind):
                    self.assertAlmostEqual(by_kind[kind], share, delta=0.001)

    def test_readers_ask_for_a_work_in_proportion_to_its_demand(self):
        for announced in (False, True):
            works = WORKS + (NEW_COLLECTION if announced else ())
            demand = {
                title: simulate.NEWSLETTER_DEMAND.get(title, checkouts)
                for title, _, _, checkouts, _ in works
            }
            asked = Counter()
            for text, share in shares(announced).items():
                if INTENTS[text].kind == "title":
                    asked[INTENTS[text].target] += share
            with self.subTest(announced=announced):
                self.assertEqual(set(asked), set(demand))
                for title, amount in demand.items():
                    expected = TITLE_SHARE * amount / sum(demand.values())
                    self.assertAlmostEqual(asked[title], expected, delta=1e-12)

    def test_before_the_newsletter_nobody_asks_for_the_new_collection(self):
        before = [text for text in shares(False) if about_new_collection(text)]
        after = [text for text in shares(True) if about_new_collection(text)]
        self.assertEqual(before, [])
        self.assertIn("h g wells", after)
        self.assertIn("wells", after)


class QueryFormsTest(unittest.TestCase):
    def test_the_war_of_the_worlds_has_four_query_forms(self):
        title = "The War of the Worlds"
        self.assertEqual(INTENTS["the war of the worlds"], Intent("title", title))
        self.assertEqual(INTENTS["the war of the worlds wells"], Intent("title", title))
        self.assertEqual(INTENTS["the war of the wrlds"], Intent("title", title))
        self.assertEqual(
            INTENTS["the war of the worlds audiobook"],
            Intent("title", title, AUDIOBOOK),
        )

    def test_every_title_has_a_plain_form_a_surname_form_and_a_typo_form(self):
        for title, author, *_ in WORKS + NEW_COLLECTION:
            plain = title.lower()
            surname = author.lower().split()[-1]
            words = plain.split()
            longest = max(len(word) for word in words)
            typos = [
                " ".join(words[:i] + [word[0] + word[2:]] + words[i + 1 :])
                for i, word in enumerate(words)
                if len(word) == longest
            ]
            with self.subTest(title=title):
                self.assertEqual(INTENTS.get(plain), Intent("title", title))
                self.assertEqual(
                    INTENTS.get(f"{plain} {surname}"), Intent("title", title)
                )
                self.assertIn(
                    Intent("title", title), [INTENTS.get(typo) for typo in typos]
                )

    def test_a_title_has_an_audiobook_form_only_when_the_catalog_has_its_audiobook(
        self,
    ):
        with_audiobook = {b.title for b in CATALOG if b.kind == AUDIOBOOK}
        titles = [title for title, *_ in WORKS + NEW_COLLECTION]
        self.assertTrue(set(titles) - with_audiobook)
        for title in titles:
            text = f"{title.lower()} audiobook"
            with self.subTest(title=title):
                if title in with_audiobook:
                    self.assertEqual(
                        INTENTS.get(text), Intent("title", title, AUDIOBOOK)
                    )
                else:
                    self.assertNotIn(text, INTENTS)


class RuleGradeTest(unittest.TestCase):
    WORK = "A Tale of Two Cities"
    SAME_AUTHOR = "Great Expectations"
    OTHER_AUTHOR = "Jane Eyre"

    def grades(self, intent, title, kinds):
        return [rule_grade(intent, book(title, kind)) for kind in kinds]

    def test_a_title_intent_gives_3_to_the_print_ebook_and_large_print_of_the_work(
        self,
    ):
        intent = Intent("title", self.WORK)
        self.assertEqual(
            self.grades(intent, self.WORK, (PRINT, EBOOK, LARGE_PRINT)), [3, 3, 3]
        )

    def test_a_title_intent_gives_2_to_the_audiobook_of_the_work(self):
        self.assertEqual(
            self.grades(Intent("title", self.WORK), self.WORK, (AUDIOBOOK,)), [2]
        )

    def test_a_title_intent_gives_1_to_the_study_guide_of_the_work(self):
        self.assertEqual(
            self.grades(Intent("title", self.WORK), self.WORK, (STUDY_GUIDE,)), [1]
        )

    def test_a_title_intent_gives_1_to_another_book_by_the_author_in_print_or_ebook(
        self,
    ):
        intent = Intent("title", self.WORK)
        self.assertEqual(self.grades(intent, self.SAME_AUTHOR, (PRINT, EBOOK)), [1, 1])

    def test_a_title_intent_gives_0_to_the_other_editions_of_another_book_by_the_author(
        self,
    ):
        intent = Intent("title", self.WORK)
        kinds = (LARGE_PRINT, AUDIOBOOK, STUDY_GUIDE)
        self.assertEqual(self.grades(intent, self.SAME_AUTHOR, kinds), [0, 0, 0])

    def test_a_title_intent_gives_0_to_a_book_by_another_author(self):
        intent = Intent("title", self.WORK)
        self.assertEqual(self.grades(intent, self.OTHER_AUTHOR, (PRINT, EBOOK)), [0, 0])
        self.assertEqual(rule_grade(intent, book("Les Miserables", PRINT)), 0)

    def test_an_audiobook_intent_gives_3_to_the_audiobook_of_the_work(self):
        intent = Intent("title", self.WORK, AUDIOBOOK)
        self.assertEqual(self.grades(intent, self.WORK, (AUDIOBOOK,)), [3])

    def test_an_audiobook_intent_gives_2_to_the_other_formats_of_the_work(self):
        intent = Intent("title", self.WORK, AUDIOBOOK)
        self.assertEqual(
            self.grades(intent, self.WORK, (PRINT, EBOOK, LARGE_PRINT)), [2, 2, 2]
        )

    def test_an_audiobook_intent_gives_1_to_the_study_guide_of_the_work(self):
        intent = Intent("title", self.WORK, AUDIOBOOK)
        self.assertEqual(self.grades(intent, self.WORK, (STUDY_GUIDE,)), [1])

    def test_an_audiobook_intent_grades_the_other_books_like_a_title_intent(self):
        intent = Intent("title", self.WORK, AUDIOBOOK)
        kinds = (PRINT, EBOOK, AUDIOBOOK)
        self.assertEqual(self.grades(intent, self.SAME_AUTHOR, kinds), [1, 1, 0])
        self.assertEqual(self.grades(intent, self.OTHER_AUTHOR, kinds), [0, 0, 0])

    def test_an_author_intent_by_full_name_grades_the_editions_of_the_author(self):
        intent = INTENTS["charles dickens"]
        self.assertEqual(intent, Intent("author", "charles dickens"))
        kinds = (PRINT, EBOOK, LARGE_PRINT, AUDIOBOOK, STUDY_GUIDE)
        self.assertEqual(self.grades(intent, self.SAME_AUTHOR, kinds), [3, 3, 3, 2, 1])
        self.assertEqual(self.grades(intent, self.OTHER_AUTHOR, (PRINT,)), [0])

    def test_an_author_intent_by_full_name_matches_a_name_with_initials(self):
        intent = INTENTS["h g wells"]
        self.assertEqual(intent, Intent("author", "h g wells"))
        kinds = (EBOOK, AUDIOBOOK)
        self.assertEqual(self.grades(intent, "The Time Machine", kinds), [3, 2])

    def test_an_author_intent_by_surname_grades_the_editions_of_the_author(self):
        intent = INTENTS["dickens"]
        self.assertEqual(intent, Intent("author", "dickens"))
        kinds = (PRINT, EBOOK, LARGE_PRINT, AUDIOBOOK, STUDY_GUIDE)
        self.assertEqual(self.grades(intent, self.SAME_AUTHOR, kinds), [3, 3, 3, 2, 1])
        self.assertEqual(self.grades(intent, self.OTHER_AUTHOR, (PRINT,)), [0])

    def test_a_surname_that_two_authors_share_matches_both(self):
        intent = INTENTS["bronte"]
        self.assertEqual(intent, Intent("author", "bronte"))
        works = ("Jane Eyre", "Wuthering Heights", "The Tenant of Wildfell Hall")
        self.assertEqual(
            [rule_grade(intent, book(title, PRINT)) for title in works], [3, 3, 3]
        )
        emily = INTENTS["emily bronte"]
        self.assertEqual(
            [rule_grade(emily, book(title, PRINT)) for title in works], [0, 3, 0]
        )

    def test_a_topic_intent_gives_2_to_a_book_on_the_topic_and_1_to_its_audiobook(self):
        intent = INTENTS["gothic horror"]
        self.assertEqual(intent, Intent("topic", "gothic horror"))
        kinds = (PRINT, EBOOK, LARGE_PRINT, AUDIOBOOK)
        self.assertEqual(self.grades(intent, "Dracula", kinds), [2, 2, 2, 1])

    def test_a_topic_intent_gives_0_to_a_study_guide_and_to_a_book_off_the_topic(self):
        intent = INTENTS["gothic horror"]
        self.assertEqual(self.grades(intent, "Dracula", (STUDY_GUIDE,)), [0])
        self.assertEqual(self.grades(intent, "Emma", (PRINT,)), [0])


class RatingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rated = {query: simulate.ratings(query) for query in QUERIES}

    def test_a_record_has_an_entry_exactly_when_the_rule_grades_it_above_0(self):
        wrong = [
            query
            for query, votes in self.rated.items()
            if set(votes)
            != {b.id for b in CATALOG if rule_grade(INTENTS[query], b) > 0}
        ]
        self.assertEqual(wrong, [])

    def test_each_entry_has_one_vote_per_rater_within_1_grade_of_the_rule(self):
        wrong = []
        for query, rated in self.rated.items():
            for book_id, votes in rated.items():
                grade = rule_grade(INTENTS[query], BY_ID[book_id])
                if len(votes) != RATERS or any(
                    not 0 <= vote <= 3 or abs(vote - grade) > 1 for vote in votes
                ):
                    wrong.append((query, book_id, grade, votes))
        self.assertEqual(wrong, [])

    def test_a_fresh_interpreter_gives_the_same_votes(self):
        expression = "[simulate.ratings(query) for query in sorted(simulate.INTENTS)]"
        self.assertEqual(
            digest_in_a_fresh_interpreter(expression),
            (digest([self.rated[query] for query in QUERIES]) + "\n", ""),
        )

    def test_about_1_vote_in_10_slips_less_the_slips_that_grade_3_cannot_take_up(self):
        votes = slipped = at_3 = 0
        for query, rated in self.rated.items():
            for book_id, entry in rated.items():
                grade = rule_grade(INTENTS[query], BY_ID[book_id])
                votes += len(entry)
                slipped += sum(vote != grade for vote in entry)
                at_3 += len(entry) * (grade == 3)
        share = slipped / votes
        # At most every slip of a grade 3 goes up, where 3 caps it.
        self.assertGreater(share, RATER_SLIP * (1 - at_3 / votes) - 0.01)
        self.assertLess(share, RATER_SLIP + 0.01)


class ClusterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def runs(config, environment, prefix, count):
            return [
                simulate.execute(config, QUERIES, environment, f"{prefix} {number}")
                for number in range(count)
            ]

        cls.quiet = runs(BASELINE, simulate.QUIET, "quiet", 10)
        cls.shared = runs(BASELINE, simulate.SHARED, "shared", 20)
        cls.busy = runs(BASELINE, ALWAYS_BUSY, "busy", 10)
        cls.candidate = runs(CANDIDATE, ALWAYS_BUSY, "candidate", 3)
        cls.responses = [
            (run, response)
            for run in cls.quiet + cls.shared + cls.busy + cls.candidate
            for response in run.warmup + run.responses
        ]

    def test_a_run_has_one_response_per_query_in_order_and_warm_ups_for_the_first(self):
        run = self.shared[0]
        self.assertEqual((run.system, run.run_id), ("baseline", "shared 0"))
        self.assertEqual([r.query for r in run.responses], list(QUERIES))
        self.assertEqual([r.query for r in run.warmup], list(QUERIES[:WARMUP]))
        short = simulate.execute(BASELINE, QUERIES[:5], simulate.QUIET, "short")
        self.assertEqual([r.query for r in short.responses], list(QUERIES[:5]))
        self.assertEqual([r.query for r in short.warmup], list(QUERIES[:5]))

    def test_the_same_run_id_gives_the_same_run_and_another_run_id_another_run(self):
        again = simulate.execute(BASELINE, QUERIES, simulate.SHARED, "shared 0")
        self.assertEqual(again, self.shared[0])
        first, second = ([r.took_ms for r in run.responses] for run in self.shared[:2])
        self.assertNotEqual(first, second)

    def test_a_fresh_interpreter_gives_the_same_run(self):
        expression = (
            "simulate.execute(pipeline.Config('baseline'),"
            " tuple(sorted(simulate.INTENTS)), simulate.SHARED, 'shared 0')"
        )
        self.assertEqual(
            digest_in_a_fresh_interpreter(expression),
            (digest(self.shared[0]) + "\n", ""),
        )

    def test_no_call_takes_longer_than_its_deadline(self):
        late = [
            (run.run_id, response.query)
            for run, response in self.responses
            if max(response.shard_ms) > SHARD_DEADLINE_MS
            or response.ranker_ms > RANKER_DEADLINE_MS
            or response.took_ms > REQUEST_TIMEOUT_MS
        ]
        self.assertEqual(late, [])

    def test_a_call_that_missed_its_deadline_counts_as_the_whole_deadline(self):
        wrong = []
        for run, response in self.responses:
            for took, answered in zip(response.shard_ms, response.shards_answered):
                if not answered and took != SHARD_DEADLINE_MS:
                    wrong.append((run.run_id, response.query, "shard", took))
            if response.fallback and response.ranker_ms != RANKER_DEADLINE_MS:
                wrong.append((run.run_id, response.query, "ranker", response.ranker_ms))
        self.assertEqual(wrong, [])

    def test_a_request_that_ran_out_of_time_has_an_empty_page_and_took_the_timeout(
        self,
    ):
        self.assertEqual(
            {response.status for _, response in self.responses}, {OK, TIMEOUT}
        )
        for run, response in self.responses:
            if response.status == TIMEOUT:
                with self.subTest(run=run.run_id, query=response.query):
                    self.assertEqual(response.page, ())
                    self.assertEqual(response.took_ms, REQUEST_TIMEOUT_MS)
                    spent = (
                        max(response.shard_ms)
                        + response.merge_ms
                        + response.ranker_ms
                        + response.rules_ms
                    )
                    self.assertGreater(spent, REQUEST_TIMEOUT_MS)

    def test_a_request_that_succeeded_took_its_slowest_shard_plus_merge_ranker_rules(
        self,
    ):
        wrong = [
            (run.run_id, response.query)
            for run, response in self.responses
            if response.status == OK
            and abs(
                response.took_ms
                - (
                    max(response.shard_ms)
                    + response.merge_ms
                    + response.ranker_ms
                    + response.rules_ms
                )
            )
            > 0.05 + 1e-9
        ]
        self.assertEqual(wrong, [])

    def test_the_page_comes_from_the_shards_that_answered_and_from_the_ranker_if_up(
        self,
    ):
        wrong, shards_mattered, fallbacks = [], 0, 0
        for run, response in self.responses:
            if response.status != OK:
                continue
            config = CONFIGS[run.system]
            down = frozenset(
                shard
                for shard, answered in enumerate(response.shards_answered)
                if not answered
            )
            expected = pipeline.search(
                config, response.query, down, not response.fallback
            ).page
            if response.page != expected:
                wrong.append((run.run_id, response.query))
            full = pipeline.search(config, response.query).page
            shards_mattered += bool(down) and expected != full
            fallbacks += response.fallback
        self.assertEqual(wrong, [])
        self.assertTrue(shards_mattered, "no missing shard changed a page")
        self.assertTrue(fallbacks, "no response fell back to the default scores")
        self.assertTrue(
            any(
                pipeline.search(CANDIDATE, query).page
                != pipeline.search(BASELINE, query).page
                for query in QUERIES
            )
        )

    def test_the_quiet_cluster_has_no_busy_shard(self):
        for run in self.quiet:
            partial = sum(not all(r.shards_answered) for r in run.responses)
            with self.subTest(run=run.run_id):
                self.assertLess(partial / len(run.responses), 0.01)

    def test_some_shared_cluster_runs_have_one_busy_shard_and_some_have_none(self):
        busy = calm = 0
        for run in self.shared:
            misses = sorted(
                (len(missed(run, shard)) for shard in range(SHARDS)), reverse=True
            )
            with self.subTest(run=run.run_id, misses=misses):
                if misses[0] > 0.1 * len(QUERIES):
                    busy += 1
                    self.assertLess(misses[1], 0.01 * len(QUERIES))
                else:
                    calm += 1
                    self.assertLess(misses[0], 0.01 * len(QUERIES))
        self.assertGreater(busy, 0)
        self.assertGreater(calm, 0)

    def test_a_busy_job_slows_one_shard_for_one_slice_of_20_to_45_percent_of_the_run(
        self,
    ):
        length = len(QUERIES)
        for run in self.busy:
            misses = {shard: missed(run, shard) for shard in range(SHARDS)}
            slow = [shard for shard, at in misses.items() if len(at) > 0.1 * length]
            with self.subTest(
                run=run.run_id, misses=[len(at) for at in misses.values()]
            ):
                self.assertEqual(len(slow), 1)
                for shard, at in misses.items():
                    if shard != slow[0]:
                        self.assertLess(len(at), 0.01 * length)
                busy = max(slices(misses[slow[0]], gap=10), key=len)
                self.assertLess(len(misses[slow[0]]) - len(busy), 0.01 * length)
                span = busy[-1] - busy[0] + 1
                # The first and the last calls of the slice can still make the deadline.
                self.assertGreaterEqual(span, 0.18 * length)
                self.assertLessEqual(span, 0.45 * length)
                self.assertGreater(len(busy) / span, 0.7)

    def test_warm_up_responses_are_slower_on_average_than_the_responses_of_the_run(
        self,
    ):
        def mean(responses):
            return sum(r.took_ms for r in responses) / len(responses)

        for run in self.quiet:
            with self.subTest(run=run.run_id):
                self.assertGreater(mean(run.warmup), mean(run.responses[:WARMUP]))
                self.assertGreater(mean(run.warmup), mean(run.responses))


class PayloadsTest(unittest.TestCase):
    def test_a_payload_has_one_body_per_response_with_its_time_and_its_page(self):
        run = simulate.execute(BASELINE, QUERIES, ALWAYS_BUSY, "payloads")
        bodies = simulate.payloads(run)
        self.assertEqual(len(bodies), len(run.responses))
        for body, response in zip(bodies, run.responses):
            self.assertEqual(set(body), {"took_ms", "results"})
            self.assertEqual(body["took_ms"], response.took_ms)
            self.assertEqual(
                [result["id"] for result in body["results"]], list(response.page)
            )
            for result in body["results"]:
                self.assertEqual(set(result), {"id", "copies_available"})

    def test_the_same_run_gives_the_same_payloads(self):
        first, second = (
            simulate.payloads(
                simulate.execute(BASELINE, QUERIES, simulate.QUIET, "same")
            )
            for _ in range(2)
        )
        self.assertEqual(first, second)

    def test_copies_available_is_the_catalog_count_or_one_more(self):
        extra = Counter()
        for number in range(20):
            for result in simulate.payloads(whole_catalog_run(f"copies {number}"))[0][
                "results"
            ]:
                extra[result["copies_available"] - BY_ID[result["id"]].copies] += 1
        self.assertEqual(set(extra), {0, 1})

    def test_two_runs_of_one_system_differ_in_copies_available_for_1_record_in_10(self):
        differ = compared = 0
        for number in range(10):
            available = [
                {
                    result["id"]: result["copies_available"]
                    for body in simulate.payloads(
                        simulate.execute(
                            BASELINE, QUERIES, simulate.QUIET, f"copies {number} {side}"
                        )
                    )
                    for result in body["results"]
                }
                for side in "AB"
            ]
            for book_id in available[0].keys() & available[1].keys():
                compared += 1
                differ += available[0][book_id] != available[1][book_id]
        # Each run shows one copy more for 1 record in 20, and the two runs
        # choose their records independently: 2 * (1 / 20) * (19 / 20).
        self.assertAlmostEqual(differ / compared, 0.095, delta=0.02)


class MatchesPerShardTest(unittest.TestCase):
    def test_the_matches_of_the_shards_add_up_to_the_records_of_the_first_boundary(
        self,
    ):
        wrong = []
        for config in (BASELINE, CANDIDATE):
            for query in QUERIES:
                matches = simulate.matches_per_shard(config, query)
                collected = pipeline.search(config, query).trace[0].kept
                per_shard = Counter(row.source for row in collected)
                if sum(matches) != len(collected) or matches != tuple(
                    per_shard[shard] for shard in range(SHARDS)
                ):
                    wrong.append((config.name, query))
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
