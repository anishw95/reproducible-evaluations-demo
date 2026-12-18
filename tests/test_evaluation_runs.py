"""Tests for examples/evaluation_runs.py.

Run from the repository root:

    python3 -m unittest discover -s tests
"""

import ast
import copy
import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "evaluation_runs.py"
OUT = ROOT / "results" / "evaluation"
README = ROOT / "README.md"
BUNDLES = ("baseline", "ranking-change", "confounded", "rescore", "partial")

_spec = importlib.util.spec_from_file_location("evaluation_runs", SCRIPT)
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def run_script(*flags):
    return subprocess.run(
        [sys.executable, *flags, str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def read_outputs():
    return {p.name: p.read_bytes() for p in sorted(OUT.iterdir())}


def rehash(run):
    """Recompute both hashes, as a writer with full access to the bundle could."""
    run["manifest"] = {k: demo.digest(v) for k, v in run["artifacts"].items()}
    run["output_hash"] = demo.digest(run["rows"])
    return run


class FixtureTest(unittest.TestCase):
    def test_fixture_has_20_queries_and_30_catalog_entries(self):
        artifacts = demo.make_run("baseline")["artifacts"]
        self.assertEqual(len(artifacts["queries"]), 20)
        self.assertEqual(len(artifacts["labels"]), 20)
        self.assertEqual(len(artifacts["corpus"]), 30)
        self.assertEqual(len(artifacts["index"]), 30)

    def test_fixture_is_deterministic(self):
        self.assertEqual(demo.make_run("baseline"), demo.make_run("baseline"))

    def test_every_query_has_one_relevant_catalog_entry(self):
        artifacts = demo.make_run("baseline")["artifacts"]
        catalog = {entry["id"] for entry in artifacts["corpus"]}
        for query in artifacts["queries"]:
            labels = artifacts["labels"][query["id"]]
            self.assertEqual(len(labels), 1)
            self.assertIn(labels[0], catalog)

    def test_artifacts_cover_what_the_article_lists(self):
        run = demo.make_run("baseline")
        self.assertEqual(
            set(run["artifacts"]),
            {
                "queries",
                "labels",
                "corpus",
                "index",
                "ranking",
                "evaluator",
                "rubric",
                "preprocessing",
                "retrieval",
                "code",
                "environment",
                "randomness",
                "execution",
            },
        )
        self.assertEqual(set(run["manifest"]), set(run["artifacts"]))
        self.assertEqual(run["artifacts"]["code"], SCRIPT.read_text())
        self.assertEqual(set(run["artifacts"]["environment"]), {"python"})

    def test_script_uses_only_the_standard_library(self):
        tree = ast.parse(SCRIPT.read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported, {"hashlib", "json", "platform", "pathlib"})
        self.assertLessEqual(imported, set(sys.stdlib_module_names))

    def test_script_parses_as_python_3_10(self):
        ast.parse(SCRIPT.read_text(), feature_version=(3, 10))


class FiveCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = demo.make_run("baseline")
        cls.changed = demo.make_run("ranking-change", ranking="v2")
        cls.confounded = demo.make_run("confounded", ranking="v2", corpus_revision=2)
        cls.rescore = demo.make_run("rescore", evaluator="hit_at_3")
        cls.partial = demo.make_run("partial", timeout=True)

    def assert_summary(self, run, evaluator, cutoff, completed, hits):
        s = demo.summarize(run)
        self.assertEqual(s["evaluator"], evaluator)
        self.assertEqual(s["cutoff"], cutoff)
        self.assertEqual(s["total"], 20)
        self.assertEqual(s["successful"], completed)
        self.assertEqual(s["timeouts"], 20 - completed)
        self.assertEqual(sum(r["score"] or 0 for r in s["rows"]), hits)
        self.assertEqual(s["successful_only_mean"], hits / completed)
        self.assertEqual(s["success_and_hit_fraction"], hits / 20)
        return s

    def test_case_1_baseline_hit_at_1(self):
        s = self.assert_summary(self.base, "hit_at_1", 1, completed=20, hits=10)
        self.assertEqual(f"{s['successful_only_mean']:.6f}", "0.500000")
        self.assertEqual(f"{s['success_and_hit_fraction']:.6f}", "0.500000")

    def test_case_2_ranking_change_hit_at_1(self):
        s = self.assert_summary(self.changed, "hit_at_1", 1, completed=20, hits=15)
        self.assertEqual(f"{s['successful_only_mean']:.6f}", "0.750000")
        self.assertEqual(f"{s['success_and_hit_fraction']:.6f}", "0.750000")
        self.assertEqual(
            demo.compare(self.base, self.changed, {"ranking"}),
            dict(
                comparable=True,
                allowed=["ranking"],
                changed=["ranking"],
                unexpected=[],
                outputs_identical=False,
            ),
        )

    def test_case_2_paired_deltas_are_plus_one_on_q10_to_q14(self):
        before = {r["query_id"]: r["score"] for r in demo.summarize(self.base)["rows"]}
        after = {
            r["query_id"]: r["score"] for r in demo.summarize(self.changed)["rows"]
        }
        deltas = {q: after[q] - before[q] for q in before}
        improved = sorted(q for q, d in deltas.items() if d == 1)
        self.assertEqual(improved, ["q10", "q11", "q12", "q13", "q14"])
        self.assertEqual(sum(1 for d in deltas.values() if d == 0), 15)
        self.assertEqual(sum(1 for d in deltas.values() if d < 0), 0)
        self.assertEqual(sum(deltas.values()) / len(deltas), 0.25)

    def test_case_3_confounded_is_rejected_for_corpus_and_index(self):
        s = self.assert_summary(self.confounded, "hit_at_1", 1, completed=20, hits=15)
        self.assertEqual(f"{s['successful_only_mean']:.6f}", "0.750000")
        self.assertEqual(
            demo.compare(self.base, self.confounded, {"ranking"}),
            dict(
                comparable=False,
                allowed=["ranking"],
                changed=["corpus", "index", "ranking"],
                unexpected=["corpus", "index"],
                outputs_identical=False,
            ),
        )

    def test_case_3_corpus_revision_does_not_change_outputs(self):
        self.assertEqual(self.confounded["rows"], self.changed["rows"])
        self.assertEqual(self.confounded["output_hash"], self.changed["output_hash"])

    def test_case_4_rescore_hit_at_3_is_evaluator_only(self):
        s = self.assert_summary(self.rescore, "hit_at_3", 3, completed=20, hits=20)
        self.assertEqual(f"{s['successful_only_mean']:.6f}", "1.000000")
        self.assertEqual(f"{s['success_and_hit_fraction']:.6f}", "1.000000")
        self.assertEqual(self.rescore["rows"], self.base["rows"])
        self.assertEqual(self.rescore["output_hash"], self.base["output_hash"])
        self.assertEqual(
            demo.compare(self.base, self.rescore, {"evaluator"}),
            dict(
                comparable=True,
                allowed=["evaluator"],
                changed=["evaluator"],
                unexpected=[],
                outputs_identical=True,
            ),
        )

    def test_case_5_partial_timeout_on_q19(self):
        s = self.assert_summary(self.partial, "hit_at_1", 1, completed=19, hits=10)
        self.assertEqual(f"{s['successful_only_mean']:.6f}", "0.526316")
        self.assertEqual(f"{s['success_and_hit_fraction']:.6f}", "0.500000")
        timeouts = [r for r in s["rows"] if r["status"] == "timeout"]
        self.assertEqual(timeouts, [dict(query_id="q19", status="timeout", score=None)])
        self.assertEqual(
            demo.compare(self.base, self.partial, {"ranking"}),
            dict(
                comparable=False,
                allowed=["ranking"],
                changed=["execution"],
                unexpected=["execution"],
                outputs_identical=False,
            ),
        )


class TamperDetectionTest(unittest.TestCase):
    def setUp(self):
        self.run_ = demo.make_run("baseline")
        demo.verify(self.run_)

    def test_every_artifact_is_covered_by_the_manifest(self):
        for key in demo.make_run("baseline")["artifacts"]:
            with self.subTest(artifact=key):
                run = demo.make_run("baseline")
                run["artifacts"][key] = {"tampered": key}
                with self.assertRaises(ValueError):
                    demo.verify(run)

    def test_changed_label_is_reported_by_name(self):
        self.run_["artifacts"]["labels"]["q00"] = ["b99"]
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch: labels"):
            demo.verify(self.run_)

    def test_changed_corpus_entry_is_detected(self):
        self.run_["artifacts"]["corpus"][0]["revision"] = 2
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch: corpus"):
            demo.verify(self.run_)

    def test_swapped_valid_ranking_is_detected(self):
        self.run_["artifacts"]["ranking"] = "v2"
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch: ranking"):
            demo.verify(self.run_)

    def test_changed_manifest_digest_is_detected(self):
        self.run_["manifest"]["labels"] = demo.digest("something else")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch: labels"):
            demo.verify(self.run_)

    def test_missing_manifest_key_is_detected(self):
        del self.run_["manifest"]["rubric"]
        with self.assertRaisesRegex(ValueError, "manifest keys differ"):
            demo.verify(self.run_)

    def test_changed_output_is_detected(self):
        self.run_["rows"][0]["output"] = []
        with self.assertRaisesRegex(ValueError, "output hash mismatch"):
            demo.verify(self.run_)

    def test_changed_status_is_detected(self):
        self.run_["rows"][19]["status"] = "timeout"
        with self.assertRaisesRegex(ValueError, "output hash mismatch"):
            demo.verify(self.run_)

    def test_changed_output_hash_is_detected(self):
        self.run_["output_hash"] = demo.digest([])
        with self.assertRaisesRegex(ValueError, "output hash mismatch"):
            demo.verify(self.run_)

    def test_dropped_row_is_detected_even_when_rehashed(self):
        self.run_["rows"].pop()
        with self.assertRaisesRegex(ValueError, "exactly once"):
            demo.verify(rehash(self.run_))

    def test_duplicate_row_is_detected_even_when_rehashed(self):
        self.run_["rows"][1] = copy.deepcopy(self.run_["rows"][0])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            demo.verify(rehash(self.run_))

    def test_unknown_status_is_detected_even_when_rehashed(self):
        self.run_["rows"][0]["status"] = "skipped"
        with self.assertRaisesRegex(ValueError, "unknown status"):
            demo.verify(rehash(self.run_))

    def test_compare_and_summarize_refuse_a_tampered_run(self):
        base = demo.make_run("baseline")
        self.run_["artifacts"]["labels"]["q00"] = ["b99"]
        with self.assertRaises(ValueError):
            demo.compare(base, self.run_, {"ranking"})
        with self.assertRaises(ValueError):
            demo.compare(self.run_, base, {"ranking"})
        with self.assertRaises(ValueError):
            demo.summarize(self.run_)

    def test_rehashed_label_edit_surfaces_as_an_undeclared_change(self):
        # A hash proves the content matches the manifest, not who wrote it.
        # The manifest comparison still names the artifact that differs.
        base = demo.make_run("baseline")
        self.run_["artifacts"]["labels"]["q00"] = ["b99"]
        demo.verify(rehash(self.run_))
        result = demo.compare(base, self.run_, {"ranking"})
        self.assertFalse(result["comparable"])
        self.assertEqual(result["unexpected"], ["labels"])


class UnknownConfigurationTest(unittest.TestCase):
    def test_make_run_rejects_unknown_ranking(self):
        with self.assertRaisesRegex(ValueError, "unknown ranking"):
            demo.make_run("invalid", ranking="typo")

    def test_make_run_rejects_unknown_evaluator(self):
        with self.assertRaisesRegex(ValueError, "unknown evaluator"):
            demo.make_run("invalid", evaluator="typo")

    def test_verify_rejects_unknown_ranking_even_when_rehashed(self):
        run = demo.make_run("baseline")
        run["artifacts"]["ranking"] = "v3"
        with self.assertRaisesRegex(ValueError, "unknown ranking"):
            demo.verify(rehash(run))

    def test_verify_rejects_unknown_evaluator_even_when_rehashed(self):
        run = demo.make_run("baseline")
        run["artifacts"]["evaluator"] = "hit_at_5"
        with self.assertRaisesRegex(ValueError, "unknown evaluator"):
            demo.verify(rehash(run))

    def test_compare_and_summarize_reject_unknown_identifiers(self):
        base = demo.make_run("baseline")
        run = demo.make_run("baseline")
        run["artifacts"]["evaluator"] = "hit_at_5"
        rehash(run)
        with self.assertRaisesRegex(ValueError, "unknown evaluator"):
            demo.compare(base, run, {"evaluator"})
        with self.assertRaisesRegex(ValueError, "unknown evaluator"):
            demo.summarize(run)


class EvaluatorOnlyComparisonTest(unittest.TestCase):
    def setUp(self):
        self.base = demo.make_run("baseline")

    def test_identical_outputs_are_comparable(self):
        rescore = demo.make_run("rescore", evaluator="hit_at_3")
        result = demo.compare(self.base, rescore, {"evaluator"})
        self.assertTrue(result["comparable"])
        self.assertTrue(result["outputs_identical"])

    def test_changed_outputs_are_rejected_even_when_rehashed(self):
        rescore = demo.make_run("rescore-changed", evaluator="hit_at_3")
        rescore["rows"][0]["output"] = []
        rescore["output_hash"] = demo.digest(rescore["rows"])
        demo.verify(rescore)
        result = demo.compare(self.base, rescore, {"evaluator"})
        self.assertFalse(result["comparable"])
        self.assertEqual(result["changed"], ["evaluator"])
        self.assertEqual(result["unexpected"], ["outputs"])
        self.assertFalse(result["outputs_identical"])

    def test_evaluator_and_ranking_change_together_is_rejected(self):
        both = demo.make_run("both", ranking="v2", evaluator="hit_at_3")
        result = demo.compare(self.base, both, {"evaluator"})
        self.assertFalse(result["comparable"])
        self.assertEqual(result["unexpected"], ["outputs", "ranking"])

    def test_ranking_comparison_does_not_require_identical_outputs(self):
        changed = demo.make_run("ranking-change", ranking="v2")
        result = demo.compare(self.base, changed, {"ranking"})
        self.assertTrue(result["comparable"])
        self.assertFalse(result["outputs_identical"])

    def test_undeclared_evaluator_change_is_rejected(self):
        rescore = demo.make_run("rescore", evaluator="hit_at_3")
        result = demo.compare(self.base, rescore, {"ranking"})
        self.assertFalse(result["comparable"])
        self.assertEqual(result["unexpected"], ["evaluator"])


class DenominatorSeparationTest(unittest.TestCase):
    def setUp(self):
        self.base = demo.summarize(demo.make_run("baseline"))
        self.partial = demo.summarize(demo.make_run("partial", timeout=True))

    def test_timeout_removes_one_query_from_the_completed_denominator_only(self):
        self.assertEqual((self.base["successful"], self.base["total"]), (20, 20))
        self.assertEqual((self.partial["successful"], self.partial["total"]), (19, 20))
        self.assertEqual(self.partial["timeouts"], 1)

    def test_timed_out_query_scored_zero_in_the_baseline(self):
        by_id = {r["query_id"]: r for r in self.base["rows"]}
        self.assertEqual(by_id["q19"], dict(query_id="q19", status="ok", score=0))

    def test_hits_are_unchanged_by_the_timeout(self):
        for summary in (self.base, self.partial):
            self.assertEqual(sum(r["score"] or 0 for r in summary["rows"]), 10)

    def test_completed_query_mean_rises_without_any_new_hit(self):
        self.assertEqual(self.base["successful_only_mean"], 10 / 20)
        self.assertEqual(self.partial["successful_only_mean"], 10 / 19)
        self.assertGreater(
            self.partial["successful_only_mean"], self.base["successful_only_mean"]
        )

    def test_attempted_query_hit_rate_stays_at_10_of_20(self):
        self.assertEqual(self.base["success_and_hit_fraction"], 10 / 20)
        self.assertEqual(self.partial["success_and_hit_fraction"], 10 / 20)

    def test_the_two_rates_differ_only_when_a_query_did_not_complete(self):
        runs = dict(
            baseline=demo.make_run("baseline"),
            changed=demo.make_run("ranking-change", ranking="v2"),
            confounded=demo.make_run("confounded", ranking="v2", corpus_revision=2),
            rescore=demo.make_run("rescore", evaluator="hit_at_3"),
        )
        for name, run in runs.items():
            with self.subTest(run=name):
                s = demo.summarize(run)
                self.assertEqual(
                    s["successful_only_mean"], s["success_and_hit_fraction"]
                )
        self.assertNotEqual(
            self.partial["successful_only_mean"],
            self.partial["success_and_hit_fraction"],
        )

    def test_timeout_with_identical_manifest_passes_compare_but_not_coverage(self):
        # A real timeout can happen with no recorded change. The manifest check
        # then passes, so the report must still show the missing query.
        base = demo.make_run("baseline")
        flaky = demo.make_run("baseline")
        flaky["rows"][19] = dict(query_id="q19", status="timeout", output=[])
        flaky["output_hash"] = demo.digest(flaky["rows"])
        result = demo.compare(base, flaky, {"ranking"})
        self.assertTrue(result["comparable"])
        self.assertEqual(result["changed"], [])
        self.assertFalse(result["outputs_identical"])
        s = demo.summarize(flaky)
        self.assertEqual((s["successful"], s["total"], s["timeouts"]), (19, 20, 1))
        self.assertEqual(s["success_and_hit_fraction"], 0.5)


class ScriptRunTest(unittest.TestCase):
    """Runs the real command twice and inspects what it wrote."""

    @classmethod
    def setUpClass(cls):
        cls.first = run_script()
        cls.first_files = read_outputs() if cls.first.returncode == 0 else {}
        cls.second = run_script()
        cls.second_files = read_outputs() if cls.second.returncode == 0 else {}
        cls.report = json.loads(cls.second_files.get("report.json", b"{}"))

    def test_command_exits_cleanly(self):
        for result in (self.first, self.second):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")

    def test_writes_five_bundles_and_a_report(self):
        expected = {f"{name}.json" for name in BUNDLES} | {"report.json"}
        self.assertEqual(set(self.second_files), expected)

    def test_regeneration_is_idempotent(self):
        self.assertEqual(
            self.first_files["report.json"], self.second_files["report.json"]
        )
        self.assertEqual(self.first_files, self.second_files)
        self.assertEqual(self.first.stdout, self.second.stdout)

    def test_report_has_all_five_cases(self):
        summaries = self.report["summaries"]
        self.assertEqual(tuple(summaries), BUNDLES)
        got = {
            name: (
                s["evaluator"],
                s["cutoff"],
                s["successful"],
                s["total"],
                f"{s['successful_only_mean']:.6f}",
                f"{s['success_and_hit_fraction']:.6f}",
            )
            for name, s in summaries.items()
        }
        self.assertEqual(
            got,
            {
                "baseline": ("hit_at_1", 1, 20, 20, "0.500000", "0.500000"),
                "ranking-change": ("hit_at_1", 1, 20, 20, "0.750000", "0.750000"),
                "confounded": ("hit_at_1", 1, 20, 20, "0.750000", "0.750000"),
                "rescore": ("hit_at_3", 3, 20, 20, "1.000000", "1.000000"),
                "partial": ("hit_at_1", 1, 19, 20, "0.526316", "0.500000"),
            },
        )

    def test_report_comparisons(self):
        comparisons = self.report["comparisons"]
        verdicts = {
            name: (c["comparable"], c["allowed"], c["unexpected"])
            for name, c in comparisons.items()
        }
        self.assertEqual(
            verdicts,
            {
                "ranking": (True, ["ranking"], []),
                "confounded": (False, ["ranking"], ["corpus", "index"]),
                "evaluator": (True, ["evaluator"], []),
                "partial": (False, ["ranking"], ["execution"]),
            },
        )
        self.assertTrue(comparisons["evaluator"]["outputs_identical"])

    def test_report_paired_ranking_deltas(self):
        deltas = self.report["paired_ranking_deltas"]
        self.assertEqual(len(deltas), 20)
        self.assertEqual(
            [d["query_id"] for d in deltas if d["delta"] == 1],
            ["q10", "q11", "q12", "q13", "q14"],
        )
        self.assertEqual(sum(1 for d in deltas if d["delta"] == 0), 15)
        self.assertEqual(sum(d["delta"] for d in deltas) / len(deltas), 0.25)

    def test_report_labels_the_fixture_as_fictional(self):
        self.assertEqual(
            self.report["fixture"],
            dict(description="fictional fixture", queries=20, catalog_entries=30),
        )

    def test_bundles_on_disk_verify_and_match_the_report(self):
        for name in BUNDLES:
            with self.subTest(bundle=name):
                bundle = json.loads(self.second_files[f"{name}.json"])
                summary = bundle.pop("summary")
                demo.verify(bundle)
                self.assertEqual(summary, self.report["summaries"][name])
                self.assertEqual(demo.summarize(bundle), summary)

    def test_bundle_holds_artifacts_manifest_rows_and_summary(self):
        for name in BUNDLES:
            with self.subTest(bundle=name):
                bundle = json.loads(self.second_files[f"{name}.json"])
                self.assertEqual(
                    set(bundle),
                    {"name", "artifacts", "manifest", "rows", "output_hash", "summary"},
                )
                self.assertEqual(bundle["name"], name)

    def test_summary_reports_coverage_fields_and_per_query_status(self):
        for name, summary in self.report["summaries"].items():
            with self.subTest(run=name):
                for key in ("total", "successful", "timeouts", "rows"):
                    self.assertIn(key, summary)
                for row in summary["rows"]:
                    self.assertEqual(set(row), {"query_id", "status", "score"})

    def test_edited_bundle_on_disk_fails_verification(self):
        bundle = json.loads(self.second_files["baseline.json"])
        bundle.pop("summary")
        bundle["artifacts"]["labels"]["q19"] = ["b20"]
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch: labels"):
            demo.verify(bundle)
        bundle = json.loads(self.second_files["baseline.json"])
        bundle["rows"][19]["output"] = ["b19", "b00"]
        with self.assertRaisesRegex(ValueError, "output hash mismatch"):
            demo.verify(bundle)

    def test_stdout_reports_each_case(self):
        blocks = re.split(r"\n\n(?=\[\d/5\] )", self.second.stdout)
        self.assertEqual(len(blocks), 6)
        expected = {
            "[1/5] baseline": [
                "metric and cutoff:        Hit@1 (k=1)",
                "completed / total:        20 / 20; timeouts: none",
                "completed-query mean:     0.500000 (10/20)",
                "attempted-query hit rate: 0.500000 (10/20)",
                "comparison:               reference",
            ],
            "[2/5] ranking-change": [
                "metric and cutoff:        Hit@1 (k=1)",
                "completed / total:        20 / 20; timeouts: none",
                "completed-query mean:     0.750000 (15/20)",
                "attempted-query hit rate: 0.750000 (15/20)",
                "comparison vs baseline:   comparable; declared change: ranking",
                "unexpected changes:       none",
                "paired ranking delta:     mean +0.250000; improved 5; unchanged 15;"
                " regressed 0",
                "improved queries:         q10, q11, q12, q13, q14",
            ],
            "[3/5] confounded": [
                "metric and cutoff:        Hit@1 (k=1)",
                "completed / total:        20 / 20; timeouts: none",
                "completed-query mean:     0.750000 (15/20)",
                "attempted-query hit rate: 0.750000 (15/20)",
                "comparison vs baseline:   rejected; declared change: ranking",
                "changed artifacts:        corpus, index, ranking",
                "unexpected changes:       corpus, index",
                "paired ranking delta:     not reported; comparison rejected",
            ],
            "[4/5] rescore": [
                "metric and cutoff:        Hit@3 (k=3)",
                "completed / total:        20 / 20; timeouts: none",
                "completed-query mean:     1.000000 (20/20)",
                "attempted-query hit rate: 1.000000 (20/20)",
                "comparison vs baseline:   comparable; declared change: evaluator",
                "changed artifacts:        evaluator",
                "outputs vs baseline:      identical",
                "paired ranking delta:     not reported; not a ranking comparison",
            ],
            "[5/5] partial": [
                "metric and cutoff:        Hit@1 (k=1)",
                "completed / total:        19 / 20; timeouts: q19",
                "completed-query mean:     0.526316 (10/19)",
                "attempted-query hit rate: 0.500000 (10/20)",
                "comparison vs baseline:   rejected; declared change: ranking",
                "unexpected changes:       execution",
                "paired ranking delta:     not reported; comparison rejected",
            ],
        }
        for block, (title, lines) in zip(blocks[1:], expected.items()):
            with self.subTest(case=title):
                self.assertTrue(block.startswith(title + ":"), block)
                for line in lines:
                    self.assertIn("\n  " + line, block)

    def test_stdout_is_the_rendered_report(self):
        self.assertTrue(self.second.stdout.startswith(demo.render(self.report) + "\n"))
        self.assertTrue(
            self.second.stdout.endswith(
                "\nSelf-checks passed. Wrote 5 run bundles and report.json"
                " under results/evaluation/\n"
            )
        )

    def test_readme_expected_output_matches_a_real_run(self):
        blocks = re.findall(
            r"```text\n(Evaluation report .*?)```", README.read_text(), re.DOTALL
        )
        self.assertEqual(len(blocks), 1, "README needs one expected-output block")
        self.assertEqual(blocks[0], self.second.stdout)


class OptimizedModeTest(unittest.TestCase):
    def test_dash_O_is_refused_because_it_disables_the_self_checks(self):
        result = run_script("-O")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Run without -O", result.stderr)
        self.assertNotIn("Self-checks passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
