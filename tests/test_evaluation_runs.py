"""Tests for examples/evaluation_runs.py: the five cases and the printed report.

python3 -m unittest discover -s tests
"""

import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
SCRIPT = EXAMPLES / "evaluation_runs.py"
OUT = ROOT / "results" / "evaluation"
README = ROOT / "README.md"
sys.path.insert(0, str(EXAMPLES))

import evaluation_runs as demo  # noqa: E402
from repro_eval import RecordError, compare, load, summarize  # noqa: E402

NAMES = ("baseline", "ranking-change", "confounded", "rescore", "partial")

# name: metric, cutoff, completed, attempted, hits, completed mean, attempted rate
EXPECTED_RUNS = {
    "baseline": ("Hit@1", 1, 20, 20, 10, "0.500000", "0.500000"),
    "ranking-change": ("Hit@1", 1, 20, 20, 15, "0.750000", "0.750000"),
    "confounded": ("Hit@1", 1, 20, 20, 15, "0.750000", "0.750000"),
    "rescore": ("Hit@3", 3, 20, 20, 20, "1.000000", "1.000000"),
    "partial": ("Hit@1", 1, 19, 20, 10, "0.526316", "0.500000"),
}

# name: comparable, declared, changed, undeclared, outputs must match, identical
EXPECTED_COMPARISONS = {
    "ranking-change": (True, ["ranking"], ["ranking"], [], False, False),
    "confounded": (
        False,
        ["ranking"],
        ["corpus", "index", "ranking"],
        ["corpus", "index"],
        False,
        False,
    ),
    "rescore": (True, ["evaluator"], ["evaluator"], [], True, True),
    "partial": (False, [], [], [], True, False),
}

EXPECTED_TABLE = """\
run             metric       completed  completed-query mean  attempted-query hit rate
baseline        Hit@1 (k=1)  20 / 20    0.500000 (10/20)      0.500000 (10/20)
ranking-change  Hit@1 (k=1)  20 / 20    0.750000 (15/20)      0.750000 (15/20)
confounded      Hit@1 (k=1)  20 / 20    0.750000 (15/20)      0.750000 (15/20)
rescore         Hit@3 (k=3)  20 / 20    1.000000 (20/20)      1.000000 (20/20)
partial         Hit@1 (k=1)  19 / 20    0.526316 (10/19)      0.500000 (10/20)
"""

EXPECTED_CASE_LINES = {
    "[1/5] baseline: reference run": [
        "verdict:            reference; every other run is compared with it",
    ],
    "[2/5] ranking-change: ranking v2": [
        "verdict:            comparable",
        "declared change:    ranking",
        "changed artifacts:  ranking",
        "undeclared changes: none",
        "outputs:            changed (allowed: a declared system artifact changed)",
        "coverage:           20 / 20 completed; timeouts: none",
        "per-query delta:    mean +0.250000 over 20 pairs; up 5, same 15, down 0",
        "moved up:           q10, q11, q12, q13, q14",
        "moved down:         none",
    ],
    "[3/5] confounded: ranking v2 and corpus revision 2": [
        "verdict:            rejected",
        "declared change:    ranking",
        "changed artifacts:  corpus, index, ranking",
        "undeclared changes: corpus, index",
        "outputs:            changed (allowed: a declared system artifact changed)",
        "coverage:           20 / 20 completed; timeouts: none",
        "per-query delta:    withheld (comparison rejected)",
    ],
    "[4/5] rescore: baseline outputs scored with Hit@3": [
        "verdict:            comparable",
        "declared change:    evaluator",
        "changed artifacts:  evaluator",
        "undeclared changes: none",
        "outputs:            identical to baseline",
        "coverage:           20 / 20 completed; timeouts: none",
        "per-query delta:    withheld (outputs are identical, so the system did"
        " not change)",
    ],
    "[5/5] partial: baseline rerun with a timeout on q19": [
        "verdict:            rejected",
        "declared change:    none",
        "changed artifacts:  none",
        "undeclared changes: none",
        "outputs:            changed (not allowed: no declared system artifact changed)",
        "coverage:           19 / 20 completed; timeouts: q19",
        "per-query delta:    withheld (comparison rejected)",
    ],
}


def run_script(*flags, cwd=ROOT):
    return subprocess.run(
        [sys.executable, *flags, str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )


def read_outputs():
    return {path.name: path.read_bytes() for path in sorted(OUT.iterdir())}


def imports(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module.split(".")[0])
    return found


class FixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_ = demo.fixture_run("baseline")

    def test_fixture_has_20_queries_and_30_catalog_entries(self):
        self.assertEqual(len(self.run_.system["queries"]), 20)
        self.assertEqual(len(self.run_.scoring["labels"]), 20)
        self.assertEqual(len(self.run_.system["corpus"]), 30)
        self.assertEqual(self.run_.system["index"]["entries"], 30)
        self.assertEqual(len(self.run_.outputs), 20)

    def test_every_query_has_one_relevant_catalog_entry(self):
        catalog = {entry["id"] for entry in self.run_.system["corpus"]}
        for query_id in self.run_.system["queries"]:
            relevant = self.run_.scoring["labels"][query_id]
            self.assertEqual(len(relevant), 1)
            self.assertIn(relevant[0], catalog)

    def test_every_output_has_three_catalog_entries_with_the_relevant_one_in_top_two(
        self,
    ):
        catalog = {entry["id"] for entry in self.run_.system["corpus"]}
        self.assertEqual(self.run_.system["retrieval"], {"depth": 3})
        for output in self.run_.outputs:
            relevant = self.run_.scoring["labels"][output.query_id][0]
            self.assertEqual(len(set(output.results)), 3)
            self.assertLessEqual(set(output.results), catalog)
            self.assertIn(relevant, output.results[:2])

    def test_fixture_is_deterministic(self):
        self.assertEqual(demo.fixture_run("baseline"), self.run_)
        self.assertEqual(demo.fixture_run("baseline").manifest, self.run_.manifest)

    def test_index_records_the_corpus_it_was_built_from(self):
        revised = demo.fixture_run("revised", corpus_revision=2)
        self.assertEqual(
            self.run_.manifest.changed(revised.manifest), {"corpus", "index"}
        )

    def test_run_records_the_artifacts_the_article_lists(self):
        self.assertEqual(
            set(self.run_.system),
            {
                "queries",
                "corpus",
                "index",
                "ranking",
                "retrieval",
                "execution",
                "code",
                "environment",
            },
        )
        self.assertEqual(set(self.run_.scoring), {"labels", "evaluator"})
        self.assertEqual(
            set(self.run_.system["code"]), {"repro_eval.py", "evaluation_runs.py"}
        )
        self.assertEqual(set(self.run_.system["environment"]), {"python"})

    def test_demo_uses_only_the_standard_library_and_the_core_module(self):
        self.assertLessEqual(
            imports(SCRIPT), set(sys.stdlib_module_names) | {"repro_eval"}
        )

    def test_core_module_does_not_import_the_demo(self):
        self.assertNotIn("evaluation_runs", imports(EXAMPLES / "repro_eval.py"))

    def test_demo_parses_as_python_3_10(self):
        ast.parse(SCRIPT.read_text(), feature_version=(3, 10))


class FiveCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline, candidates = demo.build_cases()
        cls.runs = {baseline.name: baseline}
        cls.declared = {}
        for run, _, declared in candidates:
            cls.runs[run.name] = run
            cls.declared[run.name] = declared
        cls.summaries = {name: summarize(run) for name, run in cls.runs.items()}

    def verdict(self, name):
        return compare(self.runs["baseline"], self.runs[name], self.declared[name])

    def test_the_five_cases_in_report_order(self):
        self.assertEqual(tuple(self.runs), NAMES)

    def test_each_case_has_the_documented_numbers(self):
        for name, expected in EXPECTED_RUNS.items():
            with self.subTest(run=name):
                s = self.summaries[name]
                got = (
                    s.metric,
                    s.cutoff,
                    s.completed,
                    s.attempted,
                    s.hits,
                    f"{s.completed_mean:.6f}",
                    f"{s.attempted_hit_rate:.6f}",
                )
                self.assertEqual(got, expected)

    def test_each_comparison_has_the_documented_verdict(self):
        for name, expected in EXPECTED_COMPARISONS.items():
            with self.subTest(run=name):
                v = self.verdict(name)
                got = (
                    v.comparable,
                    list(v.declared),
                    list(v.changed),
                    list(v.undeclared),
                    v.outputs_must_match,
                    v.outputs_identical,
                )
                self.assertEqual(got, expected)

    def test_case_1_baseline_hits_q00_to_q09(self):
        hits = [q for q, score in self.summaries["baseline"].scores.items() if score]
        self.assertEqual(hits, [f"q{i:02}" for i in range(10)])

    def test_case_2_ranking_change_moves_q10_to_q14_from_0_to_1(self):
        delta = demo.describe_delta(
            self.verdict("ranking-change"),
            self.summaries["baseline"],
            self.summaries["ranking-change"],
        )
        self.assertEqual(
            delta,
            {
                "pairs": 20,
                "mean": 0.25,
                "up": ["q10", "q11", "q12", "q13", "q14"],
                "same": 15,
                "down": [],
            },
        )
        for query_id in delta["up"]:
            self.assertEqual(self.summaries["baseline"].scores[query_id], 0)
            self.assertEqual(self.summaries["ranking-change"].scores[query_id], 1)

    def test_case_3_corpus_revision_does_not_change_outputs_but_is_still_rejected(
        self,
    ):
        self.assertEqual(
            self.runs["confounded"].outputs, self.runs["ranking-change"].outputs
        )
        self.assertFalse(self.verdict("confounded").comparable)

    def test_case_3_declaring_the_corpus_and_index_makes_it_comparable(self):
        verdict = compare(
            self.runs["baseline"],
            self.runs["confounded"],
            ["ranking", "corpus", "index"],
        )
        self.assertTrue(verdict.comparable)

    def test_case_4_rescore_reuses_the_baseline_outputs(self):
        self.assertEqual(self.runs["rescore"].outputs, self.runs["baseline"].outputs)
        self.assertEqual(self.runs["rescore"].system, self.runs["baseline"].system)
        self.assertEqual(
            self.runs["rescore"].manifest.outputs,
            self.runs["baseline"].manifest.outputs,
        )

    def test_case_4_every_relevant_entry_is_in_the_top_two_so_hit_at_3_is_1(self):
        self.assertEqual(set(self.summaries["rescore"].scores.values()), {1})

    def test_case_5_only_q19_times_out_and_it_scored_zero_in_the_baseline(self):
        scores = self.summaries["partial"].scores
        self.assertEqual([q for q, score in scores.items() if score is None], ["q19"])
        self.assertEqual(self.summaries["baseline"].scores["q19"], 0)

    def test_case_5_changes_no_artifact_and_is_rejected_by_its_outputs_alone(self):
        baseline, partial = self.runs["baseline"], self.runs["partial"]
        self.assertEqual(partial.system, baseline.system)
        self.assertEqual(partial.scoring, baseline.scoring)
        verdict = self.verdict("partial")
        self.assertEqual((verdict.changed, verdict.undeclared), ((), ()))
        self.assertTrue(verdict.outputs_must_match)
        self.assertFalse(verdict.outputs_identical)
        self.assertFalse(verdict.comparable)

    def test_case_5_mean_rises_without_a_new_hit(self):
        base, partial = self.summaries["baseline"], self.summaries["partial"]
        self.assertEqual(base.hits, partial.hits)
        self.assertEqual(partial.completed_mean, 10 / 19)
        self.assertGreater(partial.completed_mean, base.completed_mean)
        self.assertEqual(partial.attempted_hit_rate, base.attempted_hit_rate)

    def test_the_two_rates_differ_only_in_the_timeout_case(self):
        for name, summary in self.summaries.items():
            with self.subTest(run=name):
                same = summary.completed_mean == summary.attempted_hit_rate
                self.assertEqual(same, name != "partial")

    def test_delta_is_withheld_unless_it_measures_a_system_change(self):
        base = self.summaries["baseline"]
        for name in ("confounded", "rescore", "partial"):
            with self.subTest(run=name):
                delta = demo.describe_delta(
                    self.verdict(name), base, self.summaries[name]
                )
                self.assertEqual(set(delta), {"withheld"})


class ScriptRunTest(unittest.TestCase):
    """Runs the real command twice and checks what it printed and wrote."""

    @classmethod
    def setUpClass(cls):
        cls.first = run_script()
        cls.first_files = read_outputs() if cls.first.returncode == 0 else {}
        cls.second = run_script()
        cls.second_files = read_outputs() if cls.second.returncode == 0 else {}
        cls.report = json.loads(cls.second_files.get("report.json", b"{}"))
        cls.stdout = cls.second.stdout

    def test_command_exits_cleanly(self):
        for result in (self.first, self.second):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")

    def test_writes_five_bundles_and_a_report(self):
        expected = {f"{name}.json" for name in NAMES} | {"report.json"}
        self.assertEqual(set(self.second_files), expected)

    def test_a_second_run_writes_the_same_bytes_and_prints_the_same_text(self):
        self.assertEqual(self.first_files, self.second_files)
        self.assertEqual(self.first.stdout, self.second.stdout)

    def test_output_is_the_same_with_assert_disabled(self):
        optimized = run_script("-O")
        self.assertEqual(optimized.returncode, 0, optimized.stderr)
        self.assertEqual(optimized.stdout, self.stdout)
        self.assertEqual(read_outputs(), self.second_files)

    def test_output_is_the_same_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as elsewhere:
            result = run_script(cwd=elsewhere)
        self.assertEqual(result.stdout, self.stdout)
        self.assertEqual(read_outputs(), self.second_files)

    def test_report_labels_the_fixture_as_fictional(self):
        self.assertEqual(
            self.report["fixture"],
            {"description": "fictional fixture", "queries": 20, "catalog_entries": 30},
        )
        self.assertIn("(fictional fixture: 20 queries, 30", self.stdout.splitlines()[0])

    def test_report_has_all_five_runs_with_exact_numbers(self):
        runs = self.report["runs"]
        self.assertEqual(tuple(runs), NAMES)
        got = {
            name: (
                run["metric"],
                run["cutoff"],
                run["completed"],
                run["attempted"],
                run["hits"],
                f"{run['completed_mean']:.6f}",
                f"{run['attempted_hit_rate']:.6f}",
            )
            for name, run in runs.items()
        }
        self.assertEqual(got, EXPECTED_RUNS)

    def test_report_keeps_a_score_or_null_for_every_attempted_query(self):
        for name, run in self.report["runs"].items():
            with self.subTest(run=name):
                self.assertEqual(len(run["scores"]), 20)
                self.assertLessEqual(set(run["scores"].values()), {0, 1, None})
        self.assertIsNone(self.report["runs"]["partial"]["scores"]["q19"])

    def test_report_has_the_four_comparisons(self):
        self.assertEqual(self.report["baseline"], "baseline")
        got = {
            name: (
                c["comparable"],
                c["declared"],
                c["changed"],
                c["undeclared"],
                c["outputs_must_match"],
                c["outputs_identical"],
            )
            for name, c in self.report["comparisons"].items()
        }
        self.assertEqual(got, EXPECTED_COMPARISONS)

    def test_report_has_a_delta_only_for_the_valid_ranking_comparison(self):
        deltas = {
            name: c["per_query_delta"] for name, c in self.report["comparisons"].items()
        }
        self.assertEqual(
            deltas["ranking-change"],
            {
                "pairs": 20,
                "mean": 0.25,
                "up": ["q10", "q11", "q12", "q13", "q14"],
                "same": 15,
                "down": [],
            },
        )
        for name in ("confounded", "rescore", "partial"):
            self.assertEqual(set(deltas[name]), {"withheld"})

    def test_report_records_the_refused_edit(self):
        self.assertEqual(
            self.report["tamper_check"],
            {
                "bundle": "baseline.json",
                "edit": "one label",
                "refused": "baseline: content does not match its manifest: labels",
            },
        )

    def test_bundles_on_disk_load_and_reproduce_the_report(self):
        for name in NAMES:
            with self.subTest(bundle=name):
                run = load(OUT / f"{name}.json")
                self.assertEqual(run.name, name)
                summary = summarize(run)
                reported = self.report["runs"][name]
                self.assertEqual(summary.scores, reported["scores"])
                self.assertEqual(summary.completed_mean, reported["completed_mean"])
                self.assertEqual(
                    summary.attempted_hit_rate, reported["attempted_hit_rate"]
                )

    def test_an_edited_bundle_on_disk_is_refused(self):
        edits = {
            "labels": lambda b: b["scoring"]["labels"].update(q19=["b20"]),
            "corpus": lambda b: b["system"]["corpus"][0].update(revision=2),
            "ranking": lambda b: b["system"]["ranking"].update(relevant_first=20),
            "outputs": lambda b: b["outputs"][19].update(results=["b19", "b20", "b21"]),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, change in edits.items():
                with self.subTest(edit=name):
                    bundle = json.loads(self.second_files["baseline.json"])
                    change(bundle)
                    path = Path(directory) / "edited.json"
                    path.write_text(json.dumps(bundle))
                    with self.assertRaisesRegex(RecordError, f"manifest: {name}$"):
                        load(path)

    def test_stdout_is_the_report_rendered_plus_one_closing_line(self):
        closing = "\n\nWrote 5 run bundles and report.json to results/evaluation/\n"
        self.assertEqual(self.stdout, demo.render(self.report) + closing)

    def test_stdout_table_labels_metric_cutoff_and_both_rates_for_each_run(self):
        self.assertIn("\n\n" + EXPECTED_TABLE + "\n", self.stdout)

    def test_stdout_defines_both_rates(self):
        self.assertIn(
            "\ncompleted-query mean     = hits / completed queries\n"
            "attempted-query hit rate = hits / attempted queries (success-and-hit)\n",
            self.stdout,
        )

    def test_stdout_reports_each_case(self):
        blocks = re.split(r"\n\n(?=\[\d/5\] |Tamper check)", self.stdout)
        self.assertEqual(len(blocks), 7)
        for block, (title, lines) in zip(blocks[1:6], EXPECTED_CASE_LINES.items()):
            with self.subTest(case=title):
                self.assertEqual(block.splitlines()[0], title)
                for line in lines:
                    self.assertIn("\n  " + line, block)

    def test_stdout_shows_the_refused_edit(self):
        self.assertIn(
            "\nTamper check: one label edited in a copy of baseline.json\n"
            "  refused on load:    baseline: content does not match its manifest:"
            " labels\n",
            self.stdout,
        )

    def test_readme_expected_output_matches_a_real_run(self):
        blocks = re.findall(
            r"```text\n(Evaluation report .*?)```", README.read_text(), re.DOTALL
        )
        self.assertEqual(len(blocks), 1, "README needs one expected-output block")
        self.assertEqual(blocks[0], self.stdout)

    def test_readme_usage_example_prints_what_the_readme_shows(self):
        text = README.read_text()
        code = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
        shown = re.findall(r"```text\n(comparable: .*?)```", text, re.DOTALL)
        self.assertEqual((len(code), len(shown)), (1, 1))
        result = subprocess.run(
            [sys.executable, "-c", code[0]],
            capture_output=True,
            text=True,
            cwd=EXAMPLES,
            check=False,
        )
        self.assertEqual((result.stdout, result.stderr), (shown[0], ""))

    def test_readme_layout_lists_every_source_file(self):
        layout = re.findall(
            r"```text\n(\.gitignore\n.*?)```", README.read_text(), re.DOTALL
        )
        self.assertEqual(len(layout), 1)
        listed = {line.split()[0] for line in layout[0].splitlines()}
        sources = {
            path.relative_to(ROOT).as_posix()
            for folder in ("examples", "tests")
            for path in (ROOT / folder).glob("*.py")
        }
        self.assertLessEqual(sources, listed)
        for entry in listed:
            self.assertTrue((ROOT / entry).exists(), entry)


if __name__ == "__main__":
    unittest.main()
