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
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
SCRIPT = EXAMPLES / "evaluation_runs.py"
OUT = ROOT / "results" / "evaluation"
README = ROOT / "README.md"
sys.path.insert(0, str(EXAMPLES))

import evaluation_runs as demo  # noqa: E402
from repro_eval import (  # noqa: E402
    ATTRIBUTES,
    CUT,
    ELAPSED_MS,
    IDS,
    OK,
    RANK,
    REQUEST_ID,
    RETRIEVE,
    SCORES,
    STAGES,
    TIMEOUT,
    RecordError,
    compare,
    digest,
    load,
    save,
    stage_diff,
    summarize,
)

NAMES = ("baseline", "ranking-change", "confounded", "rescore", "partial")
GENERATED = (*(f"{name}.json" for name in NAMES), "report.json")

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

# name: rows that differ as stored, as compared, {query: [first stage, id overlap]}
EXPECTED_STAGE_DIFFS = {
    "ranking-change": (
        20,
        5,
        {q: ["rank", [5, 5]] for q in ("q10", "q11", "q12", "q13", "q14")},
    ),
    "confounded": (
        20,
        8,
        {
            "q02": ["retrieve", [4, 6]],
            "q07": ["retrieve", [4, 6]],
            "q10": ["rank", [5, 5]],
            "q11": ["rank", [5, 5]],
            "q12": ["retrieve", [4, 6]],
            "q13": ["rank", [5, 5]],
            "q14": ["rank", [5, 5]],
            "q17": ["retrieve", [4, 6]],
        },
    ),
    "rescore": (0, 0, {}),
    "partial": (20, 1, {"q19": ["rank", None]}),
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
        "rows that differ:   20 of 20 as stored, 5 of 20 as compared",
        "first divergence:   retrieve 0, rank 5, cut 0 (20 of 20 queries traced)",
        "first at rank:      q10 (5/5), q11 (5/5), q12 (5/5), q13 (5/5), q14 (5/5)",
    ],
    "[3/5] confounded: ranking v2 and corpus revision 2": [
        "verdict:            rejected",
        "declared change:    ranking",
        "changed artifacts:  corpus, index, ranking",
        "undeclared changes: corpus, index",
        "outputs:            changed (allowed: a declared system artifact changed)",
        "coverage:           20 / 20 completed; timeouts: none",
        "per-query delta:    withheld (comparison rejected)",
        "rows that differ:   20 of 20 as stored, 8 of 20 as compared",
        "first divergence:   retrieve 4, rank 4, cut 0 (20 of 20 queries traced)",
        "first at retrieve:  q02 (4/6), q07 (4/6), q12 (4/6), q17 (4/6)",
        "first at rank:      q10 (5/5), q11 (5/5), q13 (5/5), q14 (5/5)",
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
        "rows that differ:   0 of 20 as stored, 0 of 20 as compared",
        "first divergence:   retrieve 0, rank 0, cut 0 (20 of 20 queries traced)",
    ],
    "[5/5] partial: baseline rerun with a timeout on q19": [
        "verdict:            rejected",
        "declared change:    none",
        "changed artifacts:  none",
        "undeclared changes: none",
        "outputs:            changed (not allowed: no declared system artifact changed)",
        "coverage:           19 / 20 completed; timeouts: q19 at rank",
        "per-query delta:    withheld (comparison rejected)",
        "rows that differ:   20 of 20 as stored, 1 of 20 as compared",
        "first divergence:   retrieve 0, rank 1, cut 0 (20 of 20 queries traced)",
        "first at rank:      q19 (unknown)",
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


def remove_generated_files():
    """Delete what an earlier run wrote, so that no old file passes for a new one."""
    for name in GENERATED:
        (OUT / name).unlink(missing_ok=True)
    for folder in (OUT, OUT.parent):
        if folder.exists() and not any(folder.iterdir()):
            folder.rmdir()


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

    def test_fixture_artifacts_hold_the_authored_values(self):
        system = self.run_.system
        self.assertEqual(system["queries"]["q00"], "find catalog entry 0")
        self.assertEqual(system["queries"]["q19"], "find catalog entry 19")
        self.assertEqual(system["corpus"][0], {"id": "b00", "revision": 1})
        self.assertEqual(system["corpus"][29], {"id": "b29", "revision": 1})
        self.assertEqual(
            system["index"], {"built_from": digest(system["corpus"]), "entries": 30}
        )
        self.assertEqual(system["ranking"], {"version": "v1", "relevant_first": 10})
        self.assertEqual(system["execution"], {"timeout_ms": 500})
        self.assertEqual(self.run_.scoring["labels"]["q12"], ["b12"])
        self.assertEqual(self.run_.scoring["evaluator"], {"metric": "hit", "k": 1})
        revised = demo.fixture_run(
            "revised", ranking=demo.RANKING_V2, corpus_revision=2
        )
        self.assertEqual(revised.system["corpus"][0], {"id": "b00", "revision": 2})
        self.assertEqual(
            revised.system["ranking"], {"version": "v2", "relevant_first": 15}
        )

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
        self.assertEqual(self.run_.system["retrieval"], {"candidates": 5, "kept": 3})
        for output in self.run_.outputs:
            relevant = self.run_.scoring["labels"][output.query_id][0]
            self.assertEqual(len(set(output.results)), 3)
            self.assertLessEqual(set(output.results), catalog)
            self.assertIn(relevant, output.results[:2])

    def test_every_trace_records_five_candidates_their_ranking_and_the_cut_to_three(
        self,
    ):
        catalog = {entry["id"] for entry in self.run_.system["corpus"]}
        for output in self.run_.outputs:
            with self.subTest(query=output.query_id):
                relevant = self.run_.scoring["labels"][output.query_id][0]
                retrieved, ranked, cut = (stage.attributes for stage in output.trace)
                self.assertEqual([stage.name for stage in output.trace], list(STAGES))
                self.assertEqual({stage.status for stage in output.trace}, {OK})
                self.assertEqual(len(set(retrieved[IDS])), 5)
                self.assertLessEqual(set(retrieved[IDS]), catalog)
                self.assertEqual(retrieved[IDS][1], relevant)
                self.assertEqual(sorted(ranked[IDS]), sorted(retrieved[IDS]))
                self.assertEqual(cut[IDS], ranked[IDS][:3])
                self.assertEqual(cut[SCORES], ranked[SCORES][:3])
                self.assertEqual(tuple(cut[IDS]), output.results)
                for attributes in (retrieved, ranked, cut):
                    self.assertEqual(len(attributes[SCORES]), len(attributes[IDS]))
                    self.assertEqual(
                        attributes[SCORES], sorted(attributes[SCORES], reverse=True)
                    )

    def test_the_ranker_moves_the_relevant_entry_to_the_top_for_the_first_queries(
        self,
    ):
        for ranking, promoted in ((demo.RANKING_V1, 10), (demo.RANKING_V2, 15)):
            run = demo.fixture_run("ranked", ranking=ranking)
            for i, output in enumerate(run.outputs):
                with self.subTest(ranking=ranking["version"], query=output.query_id):
                    retrieved, ranked, _ = (stage.attributes for stage in output.trace)
                    relevant = run.scoring["labels"][output.query_id][0]
                    if i < promoted:
                        self.assertEqual(ranked[IDS][0], relevant)
                        self.assertEqual(ranked[SCORES][0], 0.95)
                    else:
                        self.assertEqual(ranked[IDS], retrieved[IDS])
                        self.assertEqual(ranked[SCORES], retrieved[SCORES])

    def test_q12_retrieves_b13_b12_b14_b15_and_then_b16_or_b17_by_corpus_revision(
        self,
    ):
        revised = demo.fixture_run("revised", corpus_revision=2)
        first, second = (
            run.outputs[12].trace[0].attributes for run in (self.run_, revised)
        )
        self.assertEqual(first[IDS], ["b13", "b12", "b14", "b15", "b16"])
        self.assertEqual(second[IDS], ["b13", "b12", "b14", "b15", "b17"])
        self.assertEqual(first[SCORES], [0.9, 0.8, 0.7, 0.6, 0.5])
        self.assertEqual(second[SCORES], first[SCORES])

    def test_corpus_revision_2_changes_the_fifth_candidate_of_four_queries(self):
        revised = demo.fixture_run("revised", corpus_revision=2)
        changed = []
        for before, after in zip(self.run_.outputs, revised.outputs):
            old, new = before.trace[0].attributes, after.trace[0].attributes
            self.assertEqual(new[IDS][:4], old[IDS][:4])
            self.assertEqual(new[SCORES], old[SCORES])
            self.assertEqual(after.results, before.results)
            if new[IDS] != old[IDS]:
                changed.append(before.query_id)
        self.assertEqual(changed, ["q02", "q07", "q12", "q17"])

    def test_every_stage_records_its_request_and_an_authored_timing(self):
        for output in self.run_.outputs:
            for stage, elapsed in zip(output.trace, (12, 30, 1)):
                self.assertEqual(
                    stage.attributes[REQUEST_ID], f"baseline-{output.query_id}"
                )
                self.assertEqual(stage.attributes[ELAPSED_MS], elapsed)
        delayed = demo.fixture_run("delayed", delay_ms=2)
        timings = [s.attributes[ELAPSED_MS] for s in delayed.outputs[0].trace]
        self.assertEqual(timings, [14, 32, 3])

    def test_a_query_that_times_out_fails_at_rank_after_the_full_timeout(self):
        run = demo.fixture_run("slow", timeouts=["q03", "q19"])
        failed = {o.query_id: o for o in run.outputs if o.status == TIMEOUT}
        self.assertEqual(list(failed), ["q03", "q19"])
        for output in failed.values():
            retrieved, ranked = output.trace
            self.assertEqual((retrieved.name, retrieved.status), (RETRIEVE, OK))
            self.assertEqual((ranked.name, ranked.status), (RANK, TIMEOUT))
            self.assertEqual(
                ranked.attributes[ELAPSED_MS], run.system["execution"]["timeout_ms"]
            )
            self.assertEqual(set(ranked.attributes), {ELAPSED_MS, REQUEST_ID})
            self.assertEqual(output.results, ())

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

    def stage_diff(self, name):
        return stage_diff(self.runs["baseline"], self.runs[name])

    def results(self, name):
        return {output.query_id: output.results for output in self.runs[name].outputs}

    def test_each_comparison_has_the_documented_stage_diff(self):
        for name, (as_stored, as_compared, diverged) in EXPECTED_STAGE_DIFFS.items():
            with self.subTest(run=name):
                stages = demo.describe_stages(self.runs["baseline"], self.runs[name])
                self.assertEqual(
                    stages["rows_that_differ"],
                    {"as_stored": as_stored, "as_compared": as_compared},
                )
                got = {
                    query_id: [found["stage"], found["id_overlap"]]
                    for query_id, found in json.loads(
                        json.dumps(stages["diverged"])
                    ).items()
                }
                self.assertEqual(got, diverged)
                self.assertEqual(list(got), list(diverged))
                self.assertEqual(len(stages["identical"]), 20 - len(diverged))
                self.assertEqual((stages["untraced"], stages["unpaired"]), ((), ()))

    def test_rows_as_stored_are_compared_as_the_json_text_that_the_digests_hash(self):
        # 1 and 1.0 are equal in Python and different as JSON text. A row that
        # differs as compared must also differ as stored.
        def with_top_score(run, score):
            first = run.outputs[0]
            retrieved = first.trace[0]
            scores = [score, *retrieved.attributes[SCORES][1:]]
            changed = replace(
                retrieved, attributes={**retrieved.attributes, SCORES: scores}
            )
            outputs = (
                replace(first, trace=(changed, *first.trace[1:])),
                *run.outputs[1:],
            )
            return replace(run, outputs=outputs)

        baseline = self.runs["baseline"]
        stages = demo.describe_stages(
            with_top_score(baseline, 1), with_top_score(baseline, 1.0)
        )
        self.assertEqual(stages["rows_that_differ"], {"as_stored": 1, "as_compared": 1})
        self.assertEqual(list(stages["diverged"]), ["q00"])

    def test_the_outputs_are_identical_exactly_when_no_query_diverges(self):
        for name in EXPECTED_STAGE_DIFFS:
            with self.subTest(run=name):
                self.assertEqual(
                    self.verdict(name).outputs_identical,
                    not self.stage_diff(name).diverged,
                )

    def test_the_attributes_that_differ_in_every_execution_are_the_ones_not_compared(
        self,
    ):
        # Find the attributes that differ in every stage of every query between
        # every two executions. The rescore run executes nothing.
        executions = [self.runs[name] for name in NAMES if name != "rescore"]
        always_differ = set(ATTRIBUTES)
        for first in executions:
            for second in executions:
                if first is second:
                    continue
                for before, after in zip(first.outputs, second.outputs):
                    for old, new in zip(before.trace, after.trace):
                        always_differ &= {
                            name
                            for name in old.attributes.keys() & new.attributes.keys()
                            if old.attributes[name] != new.attributes[name]
                        }
        self.assertEqual(always_differ, {ELAPSED_MS, REQUEST_ID})
        self.assertEqual(
            always_differ,
            {name for name, entry in ATTRIBUTES.items() if not entry.compared},
        )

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

    def test_case_3_corpus_revision_does_not_change_results_but_is_still_rejected(
        self,
    ):
        self.assertEqual(
            [output.results for output in self.runs["confounded"].outputs],
            [output.results for output in self.runs["ranking-change"].outputs],
        )
        self.assertFalse(self.verdict("confounded").comparable)

    def test_case_3_q12_moved_up_and_its_candidates_changed_before_ranking(self):
        diff = self.stage_diff("confounded")
        self.assertEqual(self.summaries["baseline"].scores["q12"], 0)
        self.assertEqual(self.summaries["confounded"].scores["q12"], 1)
        self.assertEqual(diff.diverged["q12"].stage, RETRIEVE)
        same_results = [
            query_id
            for query_id, divergence in diff.diverged.items()
            if divergence.stage == RETRIEVE
            and self.results("confounded")[query_id]
            == self.results("baseline")[query_id]
        ]
        self.assertEqual(same_results, ["q02", "q07", "q17"])

    def test_a_change_that_no_digest_records_still_shows_in_the_stage_diff(self):
        # The corpus changed, and the run recorded the old corpus. Every digest
        # agrees with a ranking change. The retrieve stage does not.
        unrecorded = replace(
            self.runs["confounded"], system=self.runs["ranking-change"].system
        )
        verdict = compare(self.runs["baseline"], unrecorded, ["ranking"])
        self.assertTrue(verdict.comparable)
        self.assertEqual(verdict.changed, ("ranking",))
        diverged = stage_diff(self.runs["baseline"], unrecorded).diverged
        self.assertEqual(
            [q for q, divergence in diverged.items() if divergence.stage == RETRIEVE],
            ["q02", "q07", "q12", "q17"],
        )

    def test_case_3_declaring_the_corpus_and_index_makes_it_comparable(self):
        verdict = compare(
            self.runs["baseline"],
            self.runs["confounded"],
            ["ranking", "corpus", "index"],
        )
        self.assertTrue(verdict.comparable)

    def test_case_2_the_ranking_change_reorders_five_candidates_and_retrieves_the_same(
        self,
    ):
        diff = self.stage_diff("ranking-change")
        self.assertEqual(list(diff.diverged), ["q10", "q11", "q12", "q13", "q14"])
        self.assertEqual(
            {(found.stage, found.id_overlap) for found in diff.diverged.values()},
            {(RANK, (5, 5))},
        )
        for before, after in zip(
            self.runs["baseline"].outputs, self.runs["ranking-change"].outputs
        ):
            self.assertEqual(
                before.trace[0].attributes[IDS], after.trace[0].attributes[IDS]
            )

    def test_case_2_the_rank_stage_of_q12_is_recorded_as_documented(self):
        expected = {
            "baseline": {
                IDS: ["b13", "b12", "b14", "b15", "b16"],
                SCORES: [0.9, 0.8, 0.7, 0.6, 0.5],
                ELAPSED_MS: 30,
                REQUEST_ID: "baseline-q12",
            },
            "ranking-change": {
                IDS: ["b12", "b13", "b14", "b15", "b16"],
                SCORES: [0.95, 0.9, 0.7, 0.6, 0.5],
                ELAPSED_MS: 31,
                REQUEST_ID: "ranking-change-q12",
            },
        }
        for name, attributes in expected.items():
            with self.subTest(run=name):
                ranked = self.runs[name].outputs[12].trace[1]
                self.assertEqual((ranked.name, ranked.status), (RANK, OK))
                self.assertEqual(ranked.attributes, attributes)

    def test_case_4_rescore_reuses_the_baseline_outputs(self):
        self.assertEqual(self.runs["rescore"].outputs, self.runs["baseline"].outputs)
        self.assertEqual(len(self.stage_diff("rescore").identical), 20)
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

    def test_case_5_q19_fails_at_rank_and_every_other_query_reproduces_each_stage(
        self,
    ):
        diff = self.stage_diff("partial")
        self.assertEqual(list(diff.diverged), ["q19"])
        self.assertEqual(diff.diverged["q19"].stage, RANK)
        self.assertIsNone(diff.diverged["q19"].id_overlap)
        self.assertEqual(len(diff.identical), 19)
        failed = self.runs["partial"].outputs[19]
        self.assertEqual([stage.name for stage in failed.trace], [RETRIEVE, RANK])
        self.assertEqual([stage.status for stage in failed.trace], [OK, TIMEOUT])
        self.assertNotIn(CUT, [stage.name for stage in failed.trace])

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
    """Runs the real command twice and checks what it printed and wrote.

    The first run starts without the generated files. The second run writes
    over them.
    """

    @classmethod
    def setUpClass(cls):
        remove_generated_files()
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
        self.assertEqual(set(self.first_files), set(GENERATED))
        self.assertEqual(set(self.second_files), set(GENERATED))

    def test_a_second_run_writes_the_same_bytes_and_prints_the_same_text(self):
        self.assertEqual(self.first_files, self.second_files)
        self.assertEqual(self.first.stdout, self.second.stdout)

    def test_output_is_the_same_with_assert_disabled(self):
        remove_generated_files()
        optimized = run_script("-O")
        self.assertEqual(optimized.returncode, 0, optimized.stderr)
        self.assertEqual(optimized.stdout, self.stdout)
        self.assertEqual(read_outputs(), self.second_files)

    def test_output_is_the_same_from_another_working_directory(self):
        remove_generated_files()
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

    def test_report_has_the_stage_diff_of_each_comparison(self):
        for name, (as_stored, as_compared, diverged) in EXPECTED_STAGE_DIFFS.items():
            with self.subTest(run=name):
                stages = self.report["comparisons"][name]["stage_diff"]
                self.assertEqual(
                    set(stages),
                    {
                        "rows_that_differ",
                        "identical",
                        "diverged",
                        "untraced",
                        "unpaired",
                    },
                )
                self.assertEqual(
                    stages["rows_that_differ"],
                    {"as_stored": as_stored, "as_compared": as_compared},
                )
                got = {
                    query_id: [found["stage"], found["id_overlap"]]
                    for query_id, found in stages["diverged"].items()
                }
                self.assertEqual(got, diverged)
                self.assertEqual(list(got), list(diverged))
                self.assertEqual(
                    sorted([*stages["identical"], *stages["diverged"]]),
                    sorted(self.report["runs"][name]["scores"]),
                )
                self.assertEqual((stages["untraced"], stages["unpaired"]), ([], []))

    def test_report_names_the_stage_where_each_timeout_happened(self):
        timeouts = {name: run["timeouts"] for name, run in self.report["runs"].items()}
        self.assertEqual(
            timeouts,
            {
                "baseline": {},
                "ranking-change": {},
                "confounded": {},
                "rescore": {},
                "partial": {"q19": "rank"},
            },
        )

    def test_the_tamper_check_fails_loudly_if_an_edited_bundle_loads(self):
        # This copy already has the label that the check writes, so the edit
        # changes nothing and the copy loads.
        baseline = load(OUT / "baseline.json")
        labels = {**baseline.scoring["labels"], "q19": ["b00"]}
        relabeled = replace(baseline, scoring={**baseline.scoring, "labels": labels})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            save(relabeled, path)
            with self.assertRaisesRegex(RuntimeError, "loaded without an error"):
                demo.tamper_check(path)

    def test_importing_the_demo_runs_nothing(self):
        result = subprocess.run(
            [sys.executable, "-c", "import evaluation_runs"],
            capture_output=True,
            text=True,
            cwd=EXAMPLES,
            check=False,
        )
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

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
        def attributes(bundle, position):
            return bundle["outputs"][19]["trace"][position]["attributes"]

        edits = {
            "a label": (
                lambda b: b["scoring"]["labels"].update(q19=["b20"]),
                "manifest: labels$",
            ),
            "the corpus": (
                lambda b: b["system"]["corpus"][0].update(revision=2),
                "manifest: corpus$",
            ),
            "the ranking": (
                lambda b: b["system"]["ranking"].update(relevant_first=20),
                "manifest: ranking$",
            ),
            "a candidate": (
                lambda b: attributes(b, 0)["ids"].reverse(),
                "manifest: outputs$",
            ),
            "a score": (
                lambda b: attributes(b, 1)["scores"].reverse(),
                "manifest: outputs$",
            ),
            "a timing": (
                lambda b: attributes(b, 2).update(elapsed_ms=0),
                "manifest: outputs$",
            ),
            "a request id": (
                lambda b: attributes(b, 0).update(request_id="rerun-q19"),
                "manifest: outputs$",
            ),
            "the results": (
                lambda b: b["outputs"][19].update(results=["b19", "b20", "b21"]),
                "^q19: the ids of the cut stage are not the results$",
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, (change, refusal) in edits.items():
                with self.subTest(edit=name):
                    bundle = json.loads(self.second_files["baseline.json"])
                    change(bundle)
                    path = Path(directory) / "edited.json"
                    path.write_text(json.dumps(bundle))
                    with self.assertRaisesRegex(RecordError, refusal):
                        load(path)

    def test_bundles_keep_a_trace_for_every_query(self):
        names = set(ATTRIBUTES)
        for name in NAMES:
            bundle = json.loads(self.second_files[f"{name}.json"])
            self.assertEqual(
                set(bundle["manifest"]),
                {"name", "system", "scoring", "outputs", "rows", "seal"},
            )
            self.assertEqual(bundle["manifest"]["name"], digest(name))
            for row in bundle["outputs"]:
                with self.subTest(bundle=name, query=row["query_id"]):
                    stages = [stage["name"] for stage in row["trace"]]
                    if row["status"] == "ok":
                        self.assertEqual(stages, ["retrieve", "rank", "cut"])
                        self.assertEqual(
                            row["trace"][-1]["attributes"]["ids"], row["results"]
                        )
                        for stage in row["trace"]:
                            self.assertEqual(set(stage["attributes"]), names)
                    else:
                        self.assertEqual((name, row["query_id"]), ("partial", "q19"))
                        self.assertEqual(stages, ["retrieve", "rank"])
                        self.assertEqual(row["trace"][-1]["status"], "timeout")

    def test_the_rescore_bundle_stores_the_baseline_rows(self):
        baseline = json.loads(self.second_files["baseline.json"])
        rescore = json.loads(self.second_files["rescore.json"])
        self.assertEqual(rescore["outputs"], baseline["outputs"])
        self.assertEqual(rescore["manifest"]["rows"], baseline["manifest"]["rows"])
        self.assertEqual(
            rescore["manifest"]["outputs"], baseline["manifest"]["outputs"]
        )

    def test_a_rerun_has_new_rows_and_the_same_outputs_digest_until_a_query_fails(self):
        baseline = json.loads(self.second_files["baseline.json"])
        partial = json.loads(self.second_files["partial.json"])
        self.assertNotEqual(partial["manifest"]["rows"], baseline["manifest"]["rows"])
        self.assertNotEqual(
            partial["manifest"]["outputs"], baseline["manifest"]["outputs"]
        )
        rerun = demo.fixture_run("rerun", delay_ms=4)
        self.assertEqual(rerun.manifest.outputs, baseline["manifest"]["outputs"])
        self.assertNotEqual(rerun.manifest.rows, baseline["manifest"]["rows"])

    def test_stdout_is_the_report_rendered_plus_one_closing_line(self):
        closing = "\n\nWrote 5 run bundles and report.json to results/evaluation/\n"
        self.assertEqual(self.stdout, demo.render(self.report) + closing)

    def test_stdout_table_labels_metric_cutoff_and_both_rates_for_each_run(self):
        self.assertIn("\n\n" + EXPECTED_TABLE + "\n", self.stdout)

    def test_stdout_defines_both_rates_and_the_two_terms_of_the_stage_lines(self):
        self.assertIn(
            "\n\ncompleted-query mean     = hits / completed queries\n"
            "attempted-query hit rate = hits / attempted queries (success-and-hit)\n"
            "rows as compared         = per-query output rows without elapsed_ms and"
            " request_id\n"
            "id overlap (n/m)         = n ids in both runs, of m ids in either run,"
            " at that stage\n\n",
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

    def test_each_readme_example_prints_what_the_readme_shows(self):
        blocks = re.findall(
            r"```python\n(.*?)```\n\n"
            r"(The example prints these lines:\n\n```text\n(.*?)```)?",
            README.read_text(),
            re.DOTALL,
        )
        examples = [(code, shown) for code, output, shown in blocks if output]
        self.assertEqual(len(examples), 2)
        # The third python block is the contract edit, which has its own test.
        self.assertEqual(len(blocks), len(examples) + 1)
        for code, shown in examples:
            with self.subTest(example=shown.splitlines()[0]):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    cwd=EXAMPLES,
                    check=False,
                )
                self.assertEqual((result.stdout, result.stderr), (shown, ""))

    def test_readme_contract_edit_makes_the_module_work_on_another_pipeline(self):
        edits = re.findall(
            r"the contract can read:\n\n```python\n(.*?)```",
            README.read_text(),
            re.DOTALL,
        )
        self.assertEqual(len(edits), 1)
        program = f"""\
import repro_eval

exec({edits[0]!r}, vars(repro_eval))

from repro_eval import OK, TIMEOUT, Output, RecordError, Run, Stage
from repro_eval import compare, stage_diff


def run(name, prompt, cited):
    trace = (
        Stage("parse", OK, {{"text": "how does a digest work", "elapsed_ms": 2}}),
        Stage("retrieve", OK, {{"ids": ["p1", "p2", "p3"]}}),
        Stage("answer", OK, {{"ids": cited, "text": "It hashes the content."}}),
    )
    return Run(
        name=name,
        system={{"prompt": prompt}},
        scoring={{"labels": {{"q1": ["p2"]}}, "evaluator": {{"metric": "hit", "k": 1}}}},
        outputs=(Output("q1", OK, tuple(cited), trace),),
    )


before, after = run("before", "v1", ["p1"]), run("after", "v2", ["p2", "p1"])
print(compare(before, after, ["prompt"]).comparable)
print(stage_diff(before, after).diverged)
failed = Output("q1", TIMEOUT, (), (Stage("parse", TIMEOUT, {{"elapsed_ms": 500}}),))
print(failed.trace[-1].name)
for wrong in (
    lambda: Stage("rank", OK, {{}}),
    lambda: Stage("answer", OK, {{"scores": [0.5]}}),
    lambda: Output("q1", OK, ("p1",), (Stage("retrieve", OK, {{"ids": ["p1"]}}),)),
):
    try:
        wrong()
    except RecordError as error:
        print(error)
"""
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            cwd=EXAMPLES,
            check=False,
        )
        expected = (
            "True\n"
            "{'q1': Divergence(stage='answer', id_overlap=(1, 2))}\n"
            "parse\n"
            "stage 'rank' is not in the trace contract."
            " STAGES has: parse, retrieve, answer\n"
            "answer: attribute is not in the trace contract: scores."
            " ATTRIBUTES has: ids, text, elapsed_ms\n"
            "q1: a trace must follow the stage order parse, retrieve, answer\n"
        )
        self.assertEqual((result.stdout, result.stderr), (expected, ""))

    def test_readme_contract_table_matches_the_code(self):
        text = README.read_text()
        rows = "".join(
            f"| `{name}` | {entry.holds} | {'Yes' if entry.compared else 'No'} |\n"
            for name, entry in ATTRIBUTES.items()
        )
        table = "| Attribute | Holds | Compared |\n| :---- | :---- | :---- |\n" + rows
        self.assertIn(table + "\n", text)
        stages = ", ".join(f"`{name}`" for name in STAGES)
        self.assertIn(f"\nA trace has three stages, in this order: {stages}.\n", text)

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
        self.assertEqual(
            listed,
            sources | {".gitignore", "LICENSE", "README.md", "results/evaluation/"},
        )
        for entry in listed:
            self.assertTrue((ROOT / entry).exists(), entry)

    def test_readme_gives_the_run_command_and_the_test_command(self):
        text = README.read_text()
        self.assertEqual(
            re.findall(r"```bash\n(.*?)```", text, re.DOTALL),
            [
                "python3 examples/evaluation_runs.py\n",
                "python3 -m unittest discover -s tests\n",
            ],
        )
        self.assertEqual(
            SCRIPT.relative_to(ROOT).as_posix(), "examples/evaluation_runs.py"
        )


if __name__ == "__main__":
    unittest.main()
