"""Tests for book_library/walkthrough.py: the real command, the statements that
the article makes about its output, and the README of the folder.

    python3 -m unittest discover -s book_library/tests
"""

import ast
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "book_library"
SCRIPT = FOLDER / "walkthrough.py"
README = FOLDER / "README.md"
sys.path.insert(0, str(FOLDER))

import harness
import pipeline_figure
import simulate
import walkthrough
from catalog import SHARDS
from harness import HIT, NDCG, P95
from noise import INCONCLUSIVE, NOISE, NOT_TRUSTED, SIGNAL, spread
from pipeline import MAX_POPULARITY, search
from pipeline import popularity as pipeline_popularity
from simulate import QUIET, SHARED
from stage_trace import BOUNDARIES, fate, not_captured, store
from walkthrough import BASELINE, CANDIDATE, EXAMPLE, FIX, REBUILT, UNCHANGED

TOOLKIT = ("sampling", "metrics", "health", "noise", "stage_trace")
HEADINGS = (
    "== 1. Dataset: do the queries match today's traffic? ==",
    "== 2. Metrics: what does the score count? ==",
    "== 3. Metric intuition: what does the metric reward? ==",
    "== 4. System health: was each run healthy? ==",
    "== 5. Noise floor: is the difference larger than the noise? ==",
    "== 6. Stage trace: which stage lost the right result? ==",
    "== 7. Fix: does the repair hold? ==",
)
EBOOK, AUDIOBOOK = "b439", "b440"


def line_with(lines, text):
    """Return the one line that has a text."""
    (found,) = [line for line in lines if text in line]
    return found


def lines_between(lines, first, last):
    """Return the lines after the one that has first, up to the one that has last."""
    start = lines.index(line_with(lines, first)) + 1
    return lines[start : lines.index(line_with(lines, last))]


def whole_number(text):
    return int(text.replace(",", ""))


def run_script(*arguments, flags=(), cwd=ROOT):
    return subprocess.run(
        [sys.executable, *flags, str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )


def imports(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module.split(".")[0])
    return found


def modules():
    return sorted(FOLDER.glob("*.py"))


class ScriptRunTest(unittest.TestCase):
    """Runs the real command twice, the second time from another directory
    and with assert statements off."""

    @classmethod
    def setUpClass(cls):
        cls.first = run_script()
        with tempfile.TemporaryDirectory() as elsewhere:
            cls.second = run_script(flags=("-O",), cwd=elsewhere)
        cls.stdout = cls.first.stdout

    def test_the_command_exits_cleanly(self):
        for result in (self.first, self.second):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")

    def test_a_second_run_prints_the_same_text(self):
        self.assertEqual(self.second.stdout, self.stdout)

    def test_the_output_is_ascii_without_trailing_spaces(self):
        self.assertTrue(self.stdout.isascii())
        self.assertEqual(
            [line for line in self.stdout.split("\n") if line != line.rstrip()], []
        )

    def test_the_output_has_the_seven_numbered_sections_in_order(self):
        found = [line for line in self.stdout.split("\n") if line.startswith("== ")]
        self.assertEqual(tuple(found), HEADINGS)

    def test_the_output_is_the_sections_joined_by_one_empty_line(self):
        sections = "\n\n".join(
            "\n".join(section()) for section in walkthrough.SECTIONS.values()
        )
        self.assertEqual(self.stdout, sections + "\n")

    def test_naming_sections_prints_only_those_sections(self):
        result = run_script("trace", "fix")
        expected = "\n\n".join(
            "\n".join(walkthrough.SECTIONS[name]()) for name in ("trace", "fix")
        )
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(result.stdout, expected + "\n")
        self.assertIn(result.stdout, self.stdout)

    def test_an_unknown_section_exits_with_2_and_names_the_sections(self):
        result = run_script("trace", "latency")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown section: latency", result.stdout)
        for name in walkthrough.SECTIONS:
            self.assertIn(name, result.stdout)

    def test_importing_the_walkthrough_prints_nothing(self):
        result = subprocess.run(
            [sys.executable, "-c", "import walkthrough"],
            capture_output=True,
            text=True,
            cwd=FOLDER,
            check=False,
        )
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

    def test_the_readme_shows_the_output_of_a_real_run(self):
        blocks = re.findall(
            r"```text\n(Book library search: .*?)```", README.read_text(), re.DOTALL
        )
        self.assertEqual(len(blocks), 1, "README needs one expected-output block")
        self.assertEqual(blocks[0], self.stdout)


class DatasetStoryTest(unittest.TestCase):
    """The statements of the article about the query sets."""

    @classmethod
    def setUpClass(cls):
        cls.fresh = walkthrough.queries(walkthrough.fresh())
        cls.static = walkthrough.queries(walkthrough.static())

    def test_both_query_sets_have_2000_requests_from_a_window_of_2_hours(self):
        for sample in (walkthrough.fresh(), walkthrough.static()):
            self.assertEqual(len(sample.requests), 2000)
            self.assertEqual(sample.window_hours, 2)
            self.assertIsNone(sample.narrow_matched)

    def test_the_static_set_has_no_request_for_the_new_collection(self):
        asked = [text for text in self.static if walkthrough.about_new_collection(text)]
        self.assertEqual(asked, [])

    def test_the_fresh_sample_has_more_than_100_requests_for_the_new_collection(self):
        asked = [text for text in self.fresh if walkthrough.about_new_collection(text)]
        self.assertGreater(len(asked), 100)

    def test_the_example_is_the_most_frequent_query_of_the_fresh_sample(self):
        (top, count), (_, next_count) = Counter(self.fresh).most_common(2)
        self.assertEqual(top, EXAMPLE)
        self.assertGreater(count, next_count)

    def test_the_wrong_order_leaves_less_than_2_percent_of_the_draw(self):
        line = next(
            line
            for line in walkthrough.dataset()
            if "are from the last 2 hours" in line
        )
        left = int(line.split()[0])
        self.assertGreater(left, 0)
        self.assertLess(left, 0.02 * walkthrough.SAMPLE_SIZE)

    def test_some_requests_of_each_set_return_no_results_and_stay_in_the_set(self):
        for texts in (self.fresh, self.static):
            empty = [text for text in texts if not search(BASELINE, text).page]
            self.assertGreater(len(empty), 0)
            self.assertLess(len(empty), 0.02 * len(texts))

    def test_a_slice_without_requests_raises_and_a_thin_slice_widens(self):
        lines = walkthrough.dataset()
        self.assertEqual(
            line_with(lines, "  slice ").split(),
            ["slice", "matched", "in", "2h", "window", "matched", "drawn"],
        )
        *_, in_2h, window, matched, drawn = line_with(lines, "  all clients").split()
        self.assertEqual((in_2h, window, drawn), (matched, "2h", "2,000"))
        self.assertGreater(whole_number(matched), 2000)
        _, in_2h, window, matched, drawn = line_with(lines, "  mobile").split()
        self.assertEqual((window, drawn), ("24h", "2,000"))
        self.assertLess(whole_number(in_2h), 2000)
        self.assertGreater(whole_number(matched), 2000)
        *_, in_2h, window, matched, drawn = line_with(lines, "  slow, ").split()
        self.assertEqual((window, drawn), ("24h", matched))
        self.assertLess(whole_number(in_2h), whole_number(matched))
        self.assertLess(whole_number(matched), 2000)
        self.assertIn(
            "0        EmptySampleError: no request matches in the last 24 hours",
            line_with(lines, "  speaker"),
        )

    def test_the_reasons_for_leaving_requests_out_add_up_to_the_log(self):
        lines = walkthrough.dataset()
        reasons = lines_between(lines, "Left out of the", "Static set")[:-1]
        left_out = sum(whole_number(line.split()[-1]) for line in reasons)
        self.assertEqual(
            left_out + len(walkthrough.fresh().requests), len(simulate.request_log())
        )
        self.assertEqual(
            [line.strip().rsplit("  ", 1)[0].strip() for line in reasons],
            [
                "outside the window",
                "matched, not drawn",
                "use case suggest",
                "shadow traffic",
                "replay traffic",
            ],
        )


class MetricStoryTest(unittest.TestCase):
    """The statements of the article about the metrics and the two pages."""

    def test_the_labels_of_the_example_are_one_3_one_2_and_ebooks_by_the_author(self):
        labels = harness.labels(EXAMPLE)
        self.assertEqual((labels[EBOOK], labels[AUDIOBOOK]), (3, 2))
        others = {book_id: grade for book_id, grade in labels.items() if grade == 1}
        self.assertEqual(len(others), len(labels) - 2)
        for book_id in others:
            book = walkthrough.BY_ID[book_id]
            self.assertEqual((book.author, book.kind), ("H. G. Wells", "ebook"))

    def test_a_label_without_a_majority_is_the_middle_grade(self):
        rated = [
            votes
            for text in set(walkthrough.queries(walkthrough.fresh()))
            for votes in simulate.ratings(text).values()
        ]
        split = [votes for votes in rated if len(set(votes)) == 3]
        self.assertGreater(len(split), 0)
        self.assertLess(len(split), 0.02 * len(rated))
        for votes in split:
            self.assertEqual(harness.majority_vote(votes), sorted(votes)[1])
        self.assertIn(
            "The label is the majority vote, or the middle grade when all 3 raters"
            " differ.",
            walkthrough.metrics(),
        )

    def test_the_baseline_page_starts_with_the_ebook_and_the_audiobook(self):
        page = search(BASELINE, EXAMPLE).page
        self.assertEqual(page[:2], (EBOOK, AUDIOBOOK))
        self.assertEqual(harness.grades(EXAMPLE, page), [3, 2, 0, 0, 0, 0, 0, 0, 0, 0])

    def test_the_candidate_page_has_10_records_with_war_in_the_title_and_no_label(self):
        page = search(CANDIDATE, EXAMPLE).page
        self.assertEqual(len(page), 10)
        self.assertEqual(harness.grades(EXAMPLE, page), [0] * 10)
        for book_id in page:
            book = walkthrough.BY_ID[book_id]
            self.assertIn("war", book.title.lower().split())
            self.assertNotEqual(book.author, "H. G. Wells")

    def test_the_fix_returns_the_ebook_and_the_audiobook_first_again(self):
        page = search(FIX, EXAMPLE).page
        self.assertEqual(page[:2], (EBOOK, AUDIOBOOK))
        self.assertEqual(
            harness.page_scores(EXAMPLE, page),
            harness.page_scores(EXAMPLE, search(BASELINE, EXAMPLE).page),
        )

    def test_the_bad_page_and_the_two_fixes_score_as_the_article_says(self):
        rows = dict(
            re.findall(
                r"^  (bad page|fix A|fix B) +((?:\d ){9}\d +\d +\d\.\d{4} +\d\.\d{4})$",
                "\n".join(walkthrough.intuition()),
                re.MULTILINE,
            )
        )
        pages = {name: row.split() for name, row in rows.items()}
        self.assertEqual(
            pages["bad page"][:10], ["0", "0", "0", "0", "1", "0", "0", "0", "0", "0"]
        )
        self.assertEqual(
            pages["fix A"][:10], ["1", "0", "0", "0", "0", "0", "0", "0", "0", "0"]
        )
        self.assertEqual(
            pages["fix B"][:10], ["0", "0", "3", "0", "0", "1", "0", "0", "0", "0"]
        )
        self.assertEqual([page[10] for page in pages.values()], ["1", "1", "1"])
        self.assertEqual(
            [page[11] for page in pages.values()],
            [f"{1 / 5:.4f}", f"{1 / 1:.4f}", f"{3 / 3 + 1 / 6:.4f}"],
        )
        bad, fix_a, fix_b = (float(page[12]) for page in pages.values())
        self.assertLess(bad, fix_a)
        self.assertGreater(fix_b / fix_a, 3.5)
        self.assertLess(fix_b / fix_a, 4.0)

    def test_the_text_about_the_two_fixes_names_the_ranks_of_the_pages(self):
        lines = walkthrough.intuition()
        self.assertIn("from rank 5 to rank 1.", line_with(lines, "  fix A     moves"))
        fix_b = line_with(lines, "  fix B     moves")
        self.assertIn("from rank 12 to rank 3.", fix_b)
        self.assertIn("The grade 1 record moves down to rank 6.", fix_b)

    def test_on_the_static_set_hit_is_the_same_for_each_request_and_ndcg_is_not(self):
        same_hit, other_ndcg = 0, 0
        texts = walkthrough.queries(walkthrough.static())
        for text in texts:
            before, after = (
                harness.page_scores(text, search(config, text).page)
                for config in (BASELINE, CANDIDATE)
            )
            same_hit += before[HIT] == after[HIT]
            other_ndcg += before[NDCG] != after[NDCG]
        self.assertEqual(same_hit, len(texts))
        self.assertGreater(other_ndcg, 100)
        lines = walkthrough.metrics()
        baseline, candidate = (
            line_with(lines, f"  static     {name}").split()
            for name in ("baseline", "candidate")
        )
        self.assertEqual(baseline[2], candidate[2])
        self.assertLess(float(baseline[4]), float(candidate[4]))

    def test_the_judge_asks_once_per_pair_and_again_after_a_prompt_edit(self):
        lines = walkthrough.judge()
        pairs = int(lines[1].split()[0])
        self.assertIn(f"first pass: {pairs} calls", lines[1])
        self.assertIn(f"second pass: 0 calls, {pairs} answers from the cache", lines[2])
        self.assertIn("same grades: yes", lines[2])
        self.assertIn(f"after an edit of the prompt: {pairs} calls", lines[3])

    def test_no_query_with_the_least_overlap_lost_ndcg(self):
        lines = walkthrough.side_by_side()
        rows = [line.split() for line in lines_between(lines, "  query  ", EXAMPLE)]
        self.assertEqual(len(rows), 3)
        for *_, overlap, baseline, candidate in rows:
            self.assertLess(float(overlap), 0.5)
            self.assertGreaterEqual(float(candidate), float(baseline))

    def test_the_query_that_loses_the_most_is_far_from_the_least_overlap(self):
        line = walkthrough.side_by_side()[-1]
        overlap, place, of = re.search(
            r"overlap (0\.\d{4}), number (\d+) of (\d+) by least overlap", line
        ).groups()
        self.assertIn(f'"{EXAMPLE}", the query that loses the most', line)
        self.assertGreater(int(place), 3)
        self.assertEqual(int(of), len(set(walkthrough.queries(walkthrough.fresh()))))
        self.assertGreater(float(overlap), 0.5)
        self.assertLess(float(overlap), 1.0)

    def test_both_sides_of_the_side_by_side_check_pass_the_success_gate(self):
        self.assertIn("gate 99.9%: pass", walkthrough.side_by_side()[1])

    def test_the_parity_check_is_printed_in_the_noise_section(self):
        self.assertEqual(
            walkthrough.noise_floor()[-len(walkthrough.parity()) :],
            walkthrough.parity(),
        )
        self.assertFalse([line for line in walkthrough.metrics() if "parity" in line])

    def test_parity_finds_the_rebuilt_index_until_the_check_ignores_the_order(self):
        lines = walkthrough.parity()
        compared = whole_number(lines[1].split()[0])
        rows = [
            tuple(map(whole_number, line.split()[-2:]))
            for line in lines_between(lines, "ignored in the comparison", "mean NDCG")
        ]
        nothing, timing, unreliable, order = rows
        for count in nothing:
            self.assertGreater(count, 0.95 * compared)
        self.assertGreater(timing[0], 100)
        self.assertLess(timing[0], compared)
        self.assertEqual(unreliable[0], 0)
        self.assertGreater(unreliable[1], 100)
        self.assertLess(unreliable[1], 0.5 * compared)
        self.assertEqual(order, (0, 0))

    def test_the_fields_that_parity_ignores_differ_between_two_baseline_runs(self):
        texts = walkthrough.queries(walkthrough.fresh())
        bodies = [
            simulate.payloads(simulate.execute(BASELINE, texts, QUIET, run_id))
            for run_id in ("parity, baseline, run 1", "parity, baseline, run 2")
        ]
        differ = {
            field
            for first, second in zip(*bodies)
            for field in ("took_ms",)
            if first[field] != second[field]
        }
        copies = [
            [[result["copies_available"] for result in body["results"]] for body in run]
            for run in bodies
        ]
        self.assertEqual(differ, {"took_ms"})
        self.assertNotEqual(copies[0], copies[1])
        self.assertEqual(walkthrough.UNRELIABLE_FIELDS, ("took_ms", "copies_available"))

    def test_ndcg_calls_the_rebuilt_index_noise(self):
        result = walkthrough.comparison("rebuilt index", REBUILT, "fresh", QUIET)
        self.assertEqual(result.verdict, NOISE)


class VerdictStoryTest(unittest.TestCase):
    """The statements of the article about the noise floor and the verdicts."""

    @classmethod
    def setUpClass(cls):
        cls.shared = walkthrough.noise_runs(SHARED)
        cls.quiet = walkthrough.noise_runs(QUIET)

    def scores(self, runs):
        return [run.values[NDCG] for run in runs]

    def test_the_same_baseline_spreads_more_than_5_percent_on_the_shared_cluster(self):
        self.assertGreater(spread(self.scores(self.shared)), 5.0)
        self.assertLess(spread(self.scores(self.shared)), 8.0)

    def test_the_same_baseline_spreads_less_than_half_a_percent_on_the_quiet_cluster(
        self,
    ):
        self.assertLess(spread(self.scores(self.quiet)), 0.5)
        self.assertTrue(all(run.health.passes for run in self.quiet))

    def test_single_pairs_on_the_shared_cluster_say_a_large_loss_or_a_gain(self):
        cells = walkthrough.pair_changes(SHARED)
        self.assertEqual(len(cells), walkthrough.PAIRS)
        unhealthy = [float(cell[:-2]) for cell in cells if cell.endswith("*")]
        healthy = [float(cell[:-1]) for cell in cells if not cell.endswith("*")]
        self.assertEqual(len(unhealthy), 2)
        self.assertLess(min(unhealthy), -4.0)
        self.assertGreater(max(unhealthy), 2.0)
        for change in healthy:
            self.assertLess(abs(change - -1.54), 0.2)

    def test_every_pair_on_the_quiet_cluster_says_about_the_same_loss(self):
        cells = walkthrough.pair_changes(QUIET)
        self.assertEqual(len(cells), walkthrough.PAIRS)
        for cell in cells:
            self.assertFalse(cell.endswith("*"))
            self.assertLess(abs(float(cell[:-1]) - -1.54), 0.1)

    def test_healthy_pairs_disagree_on_the_sign_of_the_change_in_p95(self):
        cells = walkthrough.pair_changes(QUIET, P95)
        self.assertEqual(len(cells), walkthrough.PAIRS)
        changes = [float(cell[:-1]) for cell in cells]
        self.assertFalse([cell for cell in cells if cell.endswith("*")])
        self.assertGreater(max(changes), 1.0)
        self.assertLess(min(changes), -1.0)
        result = walkthrough.comparison("candidate", CANDIDATE, "fresh", QUIET, P95)
        self.assertEqual(result.verdict, INCONCLUSIVE)
        self.assertAlmostEqual(sum(changes) / len(changes), result.mean, delta=0.005)

    def test_the_noise_section_shows_each_of_the_four_verdicts(self):
        lines = walkthrough.noise_floor()
        rows = lines_between(lines, "  change   ", "  not trusted: ")
        self.assertEqual(
            [
                tuple(row.split()[-1:]) if "trusted" not in row else ("not trusted",)
                for row in rows
            ],
            [
                (NOISE,),
                (NOISE,),
                (SIGNAL,),
                (SIGNAL,),
                (INCONCLUSIVE,),
                (NOT_TRUSTED,),
            ],
        )

    def test_the_changes_of_the_pairs_are_the_changes_that_the_verdict_reads(self):
        cells = walkthrough.pair_changes(QUIET)
        result = walkthrough.comparison("candidate", CANDIDATE, "fresh", QUIET)
        mean = sum(float(cell[:-1]) for cell in cells) / len(cells)
        self.assertAlmostEqual(mean, result.mean, delta=0.005)

    def test_the_spread_of_the_shared_cluster_is_over_4_times_the_loss(self):
        result = walkthrough.comparison("candidate", CANDIDATE, "fresh", QUIET)
        self.assertGreater(spread(self.scores(self.shared)), 4 * abs(result.mean))

    def test_the_runs_that_fail_the_health_gate_are_the_runs_that_score_low(self):
        failed = [run for run in self.shared if not run.health.passes]
        passed = [run for run in self.shared if run.health.passes]
        self.assertEqual((len(failed), len(passed)), (3, 7))
        self.assertLess(
            max(run.values[NDCG] for run in failed),
            min(run.values[NDCG] for run in passed),
        )
        self.assertLess(spread(self.scores(passed)), 0.5)

    def test_the_run_that_scores_lowest_lost_the_answers_of_one_shard(self):
        worst = min(self.shared, key=lambda run: run.values[NDCG])
        answers = sorted(worst.health.shard_answers)
        self.assertLess(answers[0], 0.7 * worst.health.requests)
        self.assertGreater(answers[1], 0.99 * worst.health.requests)
        self.assertGreater(worst.health.partial, 0.3 * worst.health.requests)
        self.assertLess(worst.health.timed_out, 0.01 * worst.health.requests)

    def test_the_baseline_against_itself_is_noise(self):
        result = walkthrough.comparison("no change", UNCHANGED, "fresh", QUIET)
        self.assertEqual(result.verdict, NOISE)

    def test_the_candidate_is_a_gain_on_the_static_set(self):
        result = walkthrough.comparison("candidate", CANDIDATE, "static", QUIET)
        self.assertEqual(result.verdict, SIGNAL)
        self.assertGreater(result.low, 1.0)

    def test_the_candidate_is_a_loss_on_the_fresh_sample(self):
        result = walkthrough.comparison("candidate", CANDIDATE, "fresh", QUIET)
        self.assertEqual(result.verdict, SIGNAL)
        self.assertLess(result.high, -1.0)

    def test_the_loss_is_smaller_than_the_spread_of_the_shared_cluster(self):
        result = walkthrough.comparison("candidate", CANDIDATE, "fresh", QUIET)
        self.assertLess(abs(result.mean), spread(self.scores(self.shared)))

    def test_the_candidate_on_the_shared_cluster_is_not_trusted(self):
        result = walkthrough.comparison("candidate", CANDIDATE, "fresh", SHARED)
        self.assertEqual(result.verdict, NOT_TRUSTED)
        self.assertRegex(
            result.reason, r"^pair \d, run [AC]: \d+\.\d\d% of its responses"
        )

    def test_the_fix_is_a_gain_in_quality_and_inconclusive_in_latency(self):
        quality = walkthrough.comparison("fix", FIX, "fresh", QUIET)
        latency = walkthrough.comparison("fix", FIX, "fresh", QUIET, P95)
        self.assertEqual(quality.verdict, SIGNAL)
        self.assertGreater(quality.low, 0.5)
        self.assertEqual(latency.verdict, INCONCLUSIVE)
        self.assertLess(latency.low, -0.5)
        self.assertGreater(latency.high, 0.5)

    def test_the_health_section_names_the_runs_that_fail_the_gate(self):
        failed = [
            str(number)
            for number, run in enumerate(self.shared, start=1)
            if not run.health.passes
        ]
        self.assertEqual(
            walkthrough.system_health()[-1],
            f"Runs that fail the gate: {', '.join(failed)}. 7 of the 10 runs pass."
            f" The spread of their NDCG@10 is"
            f" {spread(self.scores([r for r in self.shared if r.health.passes])):.2f}%.",
        )

    def test_the_health_table_counts_the_requests_of_each_kind(self):
        lines = walkthrough.system_health()
        worst = min(self.shared, key=lambda run: run.values[NDCG]).health
        first = self.shared[0].health
        for name, values in (
            ("  requests  ", (first.requests, worst.requests)),
            ("  timed out  ", (first.timed_out, worst.timed_out)),
            ("in ms: count", (first.latency.count, worst.latency.count)),
            ("  partial responses", (first.partial, worst.partial)),
            ("  ranker fallbacks", (first.fallbacks, worst.fallbacks)),
        ):
            with self.subTest(row=name):
                cells = line_with(lines, name).split()[-2:]
                self.assertEqual(tuple(map(whole_number, cells)), values)
        for health in (first, worst):
            self.assertEqual(health.latency.count, health.requests - health.timed_out)

    def test_counting_the_warm_up_raises_the_p99_of_the_first_run(self):
        line = line_with(walkthrough.system_health(), "warm-up responses counted")
        with_warmup, without = re.findall(r"(\d+\.\d) ms", line)
        self.assertGreater(float(with_warmup), float(without))
        self.assertEqual(
            float(without), round(self.shared[0].health.latency.p99, 1), line
        )

    def test_the_first_partial_response_shows_one_shard_at_its_deadline(self):
        tree = lines_between(
            walkthrough.system_health(), "The first partial response", "With its"
        )
        self.assertEqual(len(tree), 3 + SHARDS + 2)
        late = [line for line in tree if "deadline passed" in line]
        self.assertEqual(len(late), 1)
        self.assertIn(f"{simulate.SHARD_DEADLINE_MS:.1f}", late[0])
        took = [float(line.split()[-1]) for line in tree[-3:]]
        shards = max(float(line.split()[2]) for line in tree[2 : 2 + SHARDS])
        self.assertAlmostEqual(
            float(tree[0].split()[2]), shards + sum(took), delta=0.11
        )


class TraceStoryTest(unittest.TestCase):
    """The statements of the article about the stage trace."""

    @classmethod
    def setUpClass(cls):
        cap = walkthrough.TRACE_VALUE_CAP
        cls.baseline = store(search(BASELINE, EXAMPLE).trace, cap)
        cls.candidate = store(search(CANDIDATE, EXAMPLE).trace, cap)

    def test_the_example_loses_the_most_ndcg_of_the_fresh_sample(self):
        row = walkthrough.stage_trace()[3]
        self.assertTrue(row.strip().startswith(EXAMPLE + "  "), row)
        self.assertEqual(row.split()[-1], "0.0000")
        text, count = walkthrough.biggest_losses()[0]
        self.assertEqual(text, EXAMPLE)
        self.assertEqual(count, walkthrough.queries(walkthrough.fresh()).count(text))

    def test_the_funnel_shows_the_count_of_each_shard_and_they_add_up(self):
        lines = walkthrough.stage_trace()
        rows = lines_between(lines, "  boundary              alive", "  dropped at")
        self.assertEqual(len(rows), len(BOUNDARIES))
        for row, boundary in zip(rows, BOUNDARIES):
            alive, per_shard = row[len(boundary) + 2 :].split()[:2]
            self.assertTrue(row.strip().startswith(boundary), row)
            self.assertEqual(sum(map(int, per_shard.split("+"))), int(alive))
            self.assertEqual(len(per_shard.split("+")), SHARDS)

    def test_the_same_question_finds_a_loss_at_each_other_stage(self):
        lines = walkthrough.stage_trace()
        block = lines_between(lines, "The first boundary that loses", "A wider query")
        answers = {}
        for line in block:
            if line.startswith('  "'):
                request = line
                answers[request] = []
            else:
                answers[request].append(line.strip())
        self.assertEqual(
            answers,
            {
                '  "mcbeth", b385 Macbeth (print), grade 3': [
                    "shard collection: not matched"
                ],
                '  "coming of age", b251 Adventures of Huckleberry Finn (print), grade 3': [
                    "fan-out: DROPPED: shard cutoff (rank 9 > top 8 on shard 2)"
                ],
                '  "jane austen", b003 Pride and Prejudice (large print), grade 3': [
                    "second-phase sort: DROPPED: second-phase cutoff (rank 11 > top 10)"
                ],
                '  "a christmas carol", b042 A Christmas Carol (ebook), grade 3': [
                    "second-phase reorder: rank 3, behind b044 (available_now +0.05)",
                    "b044 is A Christmas Carol (audiobook), grade 2",
                ],
                '  "beowulf" while shard 0 did not answer, in run 10 of section 4,'
                " b374 Beowulf (audiobook), grade 2": [
                    (
                        "shard collection: not collected:"
                        " a shard that did not answer may hold it"
                    )
                ],
            },
        )

    def test_the_business_rule_moves_a_grade_3_record_behind_a_grade_2_record(self):
        labels = harness.labels("a christmas carol")
        self.assertEqual((labels["b042"], labels["b044"]), (3, 2))
        trace = search(BASELINE, "a christmas carol").trace
        before = {row.id: row.rank for row in trace[4].kept}
        after = {row.id: row for row in trace[5].kept}
        self.assertLess(before["b042"], before["b044"])
        self.assertGreater(after["b042"].rank, after["b044"].rank)
        self.assertEqual(after["b044"].boosts, {"available_now": 0.05})
        self.assertEqual(after["b042"].boosts, {})

    def test_each_other_stage_loses_a_record_of_grade_3_of_a_sampled_query(self):
        sampled = set(walkthrough.queries(walkthrough.fresh()))
        for text, target in walkthrough.OTHER_STAGES:
            with self.subTest(query=text):
                self.assertIn(text, sampled)
                self.assertEqual(harness.labels(text)[target], 3)

    def test_the_record_that_a_silent_shard_holds_is_on_the_page_when_it_answers(self):
        self.assertIn("b374", search(BASELINE, "beowulf").page)
        self.assertNotIn("b374", search(BASELINE, "beowulf", frozenset({0})).page)

    def test_the_trace_of_the_candidate_rules_out_a_health_problem(self):
        notes = self.candidate[1]["notes"]
        self.assertEqual((notes["shards answered"], notes["shards selected"]), (4, 4))
        self.assertFalse(self.candidate[4]["notes"]["fallback"])

    def test_the_candidate_drops_the_ebook_at_the_first_phase_cutoff(self):
        story = dict(fate(self.candidate, EBOOK))
        self.assertEqual(tuple(story), BOUNDARIES)
        self.assertTrue(story["shard collection"].startswith("rank "))
        self.assertTrue(story["fan-out"].startswith("rank "))
        self.assertEqual(story["first-phase merge"], "rank 16")
        self.assertEqual(
            story["first-phase reorder"],
            "DROPPED: first-phase cutoff (rank 16 > top 12)",
        )
        for boundary in BOUNDARIES[4:]:
            self.assertEqual(story[boundary], "not reached")

    def test_the_baseline_keeps_the_ebook_first_with_both_boosts(self):
        story = dict(fate(self.baseline, EBOOK))
        for boundary in BOUNDARIES[2:5]:
            self.assertEqual(story[boundary], "rank 1")
        self.assertEqual(
            story["final page"], "rank 1 (available_now +0.05, new_arrival +0.03)"
        )

    def test_one_word_on_a_popular_record_outscores_two_words_on_a_new_record(self):
        merged = {row["id"]: row for row in self.candidate[2]["kept"]}
        first = self.candidate[3]["kept"][0]
        ebook = merged[EBOOK]
        self.assertEqual(merged[first["id"]]["parts"]["words"], 1.0)
        self.assertEqual(ebook["parts"]["words"], 2.0)
        self.assertGreater(first["score"], ebook["score"])
        self.assertGreater(walkthrough.BY_ID[first["id"]].checkouts, 1000)
        self.assertLess(walkthrough.BY_ID[EBOOK].checkouts, 10)
        self.assertEqual(walkthrough.BY_ID[EBOOK].added_days_ago, 7)

    def test_the_funnel_of_the_candidate_counts_18_17_12_and_10_records(self):
        totals = [snapshot["total"] for snapshot in self.candidate]
        self.assertEqual(totals, [18, 18, 17, 12, 10, 10, 10])
        self.assertEqual(self.candidate[2]["dropped_by_reason"], {"duplicate": 1})

    def test_a_wider_query_keeps_its_counts_and_not_its_list(self):
        wide = store(
            search(CANDIDATE, f"{EXAMPLE} audiobook").trace, walkthrough.TRACE_VALUE_CAP
        )
        collection = wide[0]
        self.assertTrue(not_captured(collection["kept"]))
        self.assertGreater(collection["total"], 100)
        self.assertEqual(sum(collection["per_source"].values()), collection["total"])
        self.assertEqual(fate(wide, EBOOK)[0][1], "unknown (not captured)")


class FixStoryTest(unittest.TestCase):
    """The statements of the article about the two ranking changes."""

    def first_phase(self, config):
        """Return (word score, first-phase rank) rows of each query of the sample."""
        for text in sorted(set(walkthrough.queries(walkthrough.fresh()))):
            merged = search(config, text).trace[2].kept
            yield text, [(row.parts["words"], row.rank) for row in merged]

    def test_the_fix_never_ranks_a_record_above_one_with_a_higher_word_score(self):
        for text, rows in self.first_phase(FIX):
            scores = [words for words, _ in sorted(rows, key=lambda row: row[1])]
            self.assertEqual(scores, sorted(scores, reverse=True), text)

    def test_the_candidate_ranks_records_above_ones_with_a_higher_word_score(self):
        broken = set()
        for text, rows in self.first_phase(CANDIDATE):
            scores = [words for words, _ in sorted(rows, key=lambda row: row[1])]
            if scores != sorted(scores, reverse=True):
                broken.add(text)
        self.assertIn(EXAMPLE, broken)
        self.assertGreater(len(broken), 10)

    def test_the_share_of_popularity_in_the_fix_is_below_one_step_of_the_word_score(
        self,
    ):
        popular = max(book.checkouts for book in walkthrough.CATALOG)
        self.assertLessEqual(pipeline_popularity(popular), MAX_POPULARITY)
        self.assertLess(0.01 * MAX_POPULARITY, 0.5)
        steps = {
            words % 0.5 for _, rows in self.first_phase(BASELINE) for words, _ in rows
        }
        self.assertEqual(steps, {0.0})

    def test_the_fix_section_says_what_popularity_orders(self):
        self.assertEqual(
            walkthrough.fix()[1],
            "The fix scores the first phase by words, then popularity."
            " Popularity orders only the records that have the same word score.",
        )


class ReadmeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = README.read_text()

    def test_each_example_prints_what_the_readme_shows(self):
        examples = re.findall(
            r"```python\n(.*?)```\n\nThe example prints these lines:\n\n```text\n(.*?)```",
            self.text,
            re.DOTALL,
        )
        self.assertEqual(len(examples), 2)
        self.assertEqual(len(re.findall(r"```python\n", self.text)), len(examples))
        for code, shown in examples:
            with self.subTest(example=shown.splitlines()[0]):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    cwd=FOLDER,
                    check=False,
                )
                self.assertEqual((result.stdout, result.stderr), (shown, ""))

    def test_the_readme_gives_the_four_commands(self):
        self.assertEqual(
            re.findall(r"```bash\n(.*?)```", self.text, re.DOTALL),
            [
                "python3 book_library/walkthrough.py\n",
                "python3 book_library/walkthrough.py trace fix\n",
                "python3 book_library/verify_article.py path/to/article.md\n",
                "python3 -m unittest discover -s book_library/tests\n",
            ],
        )

    def test_the_readme_names_every_section(self):
        names = ", ".join(f"`{name}`" for name in list(walkthrough.SECTIONS)[:-1])
        last = list(walkthrough.SECTIONS)[-1]
        self.assertIn(f"The sections are {names}, and `{last}`:", self.text)

    def test_the_file_list_names_every_file_of_the_folder(self):
        blocks = re.findall(r"```text\n(README\.md\n.*?)```", self.text, re.DOTALL)
        self.assertEqual(len(blocks), 1)
        listed = {line.split()[0] for line in blocks[0].splitlines()}
        files = {
            path.relative_to(FOLDER).as_posix()
            for pattern in ("*.py", "*.md", "*.svg", "tests/*.py")
            for path in FOLDER.glob(pattern)
        }
        self.assertEqual(listed, files)

    def test_each_function_in_the_table_of_questions_is_in_its_module(self):
        rows = re.findall(r"^\| \d\. .*$", self.text, re.MULTILINE)
        self.assertEqual(len(rows), 6)
        named = 0
        for row in rows:
            code = row.split("|")[3]
            for module, names in re.findall(r"`(\w+)\.py`: ((?:`\w+`(?:, )?)+)", code):
                for name in re.findall(r"`(\w+)`", names):
                    with self.subTest(module=module, name=name):
                        self.assertTrue(hasattr(__import__(module), name))
                        named += 1
        self.assertGreater(named, 10)

    def test_the_two_changes_in_the_first_paragraph_are_in_the_output(self):
        output = "\n".join(walkthrough.noise_floor())
        self.assertIn("scores 1.24% higher", self.text)
        self.assertIn("1.54% lower", self.text)
        self.assertRegex(output, r"candidate +static +quiet +NDCG@10 +\+1\.24%")
        self.assertRegex(output, r"candidate +fresh +quiet +NDCG@10 +-1\.54%")

    def test_the_readme_is_ascii(self):
        self.assertTrue(self.text.isascii())


class FigureTest(unittest.TestCase):
    def test_the_figure_in_the_folder_is_what_the_code_draws(self):
        self.assertEqual(
            (FOLDER / "pipeline.svg").read_text(), pipeline_figure.render()
        )

    def test_the_figure_names_each_boundary_in_order(self):
        drawn = pipeline_figure.render()
        positions = [
            drawn.index(f"{number}. {boundary}")
            for number, boundary in enumerate(BOUNDARIES, start=1)
        ]
        self.assertEqual(positions, sorted(positions))

    def test_the_figure_has_the_four_stages_of_the_article(self):
        stages = list(dict.fromkeys(stage for stage, _, _ in pipeline_figure.STEPS))
        self.assertEqual(
            stages,
            [
                "Retrieval",
                "First-phase ranking",
                "Second-phase ranking",
                "Business rules",
            ],
        )
        self.assertEqual(len(pipeline_figure.STEPS), len(BOUNDARIES))

    def test_the_figure_shows_the_cutoffs_the_ranker_and_the_boosts_of_the_code(self):
        drawn = " ".join(re.sub(r"<[^>]+>", " ", pipeline_figure.render()).split())
        for part in (
            f"returns its top {BASELINE.shard_keep}",
            f"keeps the top {BASELINE.first_phase_keep}",
            (
                f"scores those {BASELINE.first_phase_keep} and keeps"
                f" {BASELINE.second_phase_keep}"
            ),
            f"sees the top {BASELINE.page_size}",
            f"Each of the {SHARDS} shards",
            "Stopwords and single letters do not count.",
            "The trace, at every boundary",
            "The health record, for every request",
            "ranker-v3",
            "available_now +0.05",
            "new_arrival +0.03",
        ):
            with self.subTest(part=part):
                self.assertIn(part, drawn)


class SourceTest(unittest.TestCase):
    def test_every_module_imports_only_the_standard_library_and_this_folder(self):
        local = {path.stem for path in modules()}
        for path in modules():
            with self.subTest(module=path.name):
                self.assertLessEqual(
                    imports(path), set(sys.stdlib_module_names) | local
                )

    def test_no_toolkit_module_imports_another_file_of_the_folder(self):
        local = {path.stem for path in modules()}
        for name in TOOLKIT:
            with self.subTest(module=name):
                self.assertEqual(imports(FOLDER / f"{name}.py") & local, set())

    def test_every_file_parses_as_python_3_10(self):
        for path in (*modules(), *sorted((FOLDER / "tests").glob("*.py"))):
            with self.subTest(file=path.name):
                ast.parse(path.read_text(), feature_version=(3, 10))

    def test_every_file_is_ascii(self):
        for path in (*modules(), *sorted((FOLDER / "tests").glob("*.py"))):
            with self.subTest(file=path.name):
                self.assertTrue(path.read_text().isascii())

    def test_no_module_name_hides_a_module_of_the_standard_library(self):
        self.assertEqual(
            {path.stem for path in modules()} & set(sys.stdlib_module_names), set()
        )


if __name__ == "__main__":
    unittest.main()
