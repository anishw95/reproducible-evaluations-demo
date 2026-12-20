"""Tests for examples/repro_eval.py, on a three-query run built here.

Nothing in this file uses the article's fixture, so these tests show that
the module works on its own.

    python3 -m unittest discover -s tests
"""

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from repro_eval import (  # noqa: E402
    OK,
    TIMEOUT,
    Output,
    RecordError,
    Run,
    compare,
    digest,
    load,
    paired_deltas,
    parse,
    save,
    summarize,
)

LABELS = {"q1": ["d1"], "q2": ["d2"], "q3": ["d3"]}
OUTPUTS = (
    Output("q1", OK, ("d1", "d8", "d9")),
    Output("q2", OK, ("d8", "d2", "d9")),
    Output("q3", OK, ("d8", "d9", "d3")),
)


def tiny_run(name="tiny", ranking="r1", k=1, outputs=OUTPUTS, labels=None, **system):
    return Run(
        name=name,
        system={"corpus": ["d1", "d2", "d3", "d8", "d9"], "ranking": ranking, **system},
        scoring={
            "labels": LABELS if labels is None else labels,
            "evaluator": {"metric": "hit", "k": k},
        },
        outputs=tuple(outputs),
    )


def with_output(run, index, **changes):
    outputs = list(run.outputs)
    outputs[index] = replace(outputs[index], **changes)
    return replace(run, outputs=tuple(outputs))


class DigestTest(unittest.TestCase):
    def test_digest_is_sha256_of_compact_sorted_json(self):
        expected = hashlib.sha256(b'{"a":1,"b":[1,2]}').hexdigest()
        self.assertEqual(digest({"b": [1, 2], "a": 1}), expected)

    def test_key_order_does_not_change_the_digest(self):
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))

    def test_list_order_changes_the_digest(self):
        self.assertNotEqual(digest(["d1", "d2"]), digest(["d2", "d1"]))

    def test_any_content_change_changes_the_digest(self):
        self.assertNotEqual(digest({"revision": 1}), digest({"revision": 2}))

    def test_values_without_a_stable_json_form_are_refused(self):
        with self.assertRaises(ValueError):
            digest(float("nan"))
        with self.assertRaises(TypeError):
            digest({1, 2})

    def test_non_ascii_text_is_hashed_in_its_escaped_form(self):
        expected = hashlib.sha256(b'"caf\\u00e9"').hexdigest()
        self.assertEqual(digest("caf\u00e9"), expected)


class OutputChecksTest(unittest.TestCase):
    def test_a_malformed_output_is_refused(self):
        for arguments in (
            (1, OK, ("d1",)),
            ("q1", "skipped", ("d1",)),
            ("q1", OK, ["d1"]),
            ("q1", OK, "d1"),
            ("q1", OK, (1,)),
            ("q1", TIMEOUT, ("d1",)),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(RecordError):
                Output(*arguments)

    def test_a_completed_query_may_return_nothing(self):
        self.assertEqual(Output("q1", OK, ()).results, ())


class RunChecksTest(unittest.TestCase):
    def test_a_valid_run_is_accepted(self):
        self.assertEqual(tiny_run().name, "tiny")

    def test_record_error_is_a_value_error(self):
        self.assertTrue(issubclass(RecordError, ValueError))

    def test_scoring_needs_labels_and_evaluator(self):
        for scoring in (
            {},
            {"labels": LABELS},
            {"evaluator": {"metric": "hit", "k": 1}},
            {"labels": LABELS, "evaluator": {"metric": "hit"}},
            {"labels": LABELS, "evaluator": "hit_at_1"},
        ):
            with self.subTest(scoring=scoring), self.assertRaises(RecordError):
                Run("bad", {"ranking": "r1"}, scoring, OUTPUTS)

    def test_unknown_evaluators_are_refused(self):
        for evaluator in (
            {"metric": "ndcg", "k": 1},
            {"metric": "hit", "k": 0},
            {"metric": "hit", "k": -1},
            {"metric": "hit", "k": "1"},
            {"metric": "hit", "k": 1.0},
            {"metric": "hit", "k": True},
            {"metric": "hit", "k": 1, "mode": "ndcg"},
        ):
            scoring = {"labels": LABELS, "evaluator": evaluator}
            with self.subTest(evaluator=evaluator), self.assertRaises(RecordError):
                Run("bad", {"ranking": "r1"}, scoring, OUTPUTS)

    def test_an_artifact_cannot_be_both_system_and_scoring(self):
        scoring = {"labels": LABELS, "evaluator": {"metric": "hit", "k": 1}}
        with self.assertRaisesRegex(RecordError, "both system and scoring: labels"):
            Run("bad", {"labels": LABELS}, scoring, OUTPUTS)

    def test_a_run_needs_at_least_one_labeled_query(self):
        with self.assertRaises(RecordError):
            tiny_run(labels={}, outputs=())

    def test_a_labeled_query_without_an_output_is_refused_by_name(self):
        with self.assertRaisesRegex(RecordError, "q3"):
            tiny_run(outputs=OUTPUTS[:2])

    def test_a_duplicated_output_is_refused_by_name(self):
        with self.assertRaisesRegex(RecordError, "q1"):
            tiny_run(outputs=(*OUTPUTS, OUTPUTS[0]))

    def test_an_output_for_an_unlabeled_query_is_refused_by_name(self):
        with self.assertRaisesRegex(RecordError, "q9"):
            tiny_run(outputs=(*OUTPUTS, Output("q9", OK, ("d1",))))

    def test_relevant_ids_must_be_a_list_of_strings(self):
        # "d1" in "d10" is true for strings, so a bare string would score a hit.
        for relevant in ("d10", [1], 5, None, {"d1": 1}):
            with self.subTest(relevant=relevant):
                with self.assertRaisesRegex(RecordError, "q1"):
                    tiny_run(labels={**LABELS, "q1": relevant})

    def test_labels_must_be_an_object(self):
        with self.assertRaises(RecordError):
            tiny_run(labels=["q1", "q2", "q3"])

    def test_artifacts_that_json_would_change_are_refused(self):
        for value in ({1, 2}, float("nan"), float("inf"), {1: "a"}, ("d1",), object()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RecordError, "not plain JSON data: index"):
                    tiny_run(index=value)

    def test_a_scoring_artifact_that_json_would_change_is_refused(self):
        scoring = {**tiny_run().scoring, "judge": {1, 2}}
        with self.assertRaisesRegex(RecordError, "not plain JSON data: judge"):
            Run("bad", {"ranking": "r1"}, scoring, OUTPUTS)

    def test_artifact_names_must_be_strings(self):
        with self.assertRaisesRegex(RecordError, "not plain JSON data: 7"):
            Run("bad", {7: "r1"}, tiny_run().scoring, OUTPUTS)

    def test_system_and_scoring_must_be_objects(self):
        scoring = {"labels": LABELS, "evaluator": {"metric": "hit", "k": 1}}
        for system, scoring_ in (
            ([], scoring),
            ({"ranking": "r1"}, []),
            (None, scoring),
        ):
            with self.subTest(system=system), self.assertRaises(RecordError):
                Run("bad", system, scoring_, OUTPUTS)

    def test_errors_name_the_run(self):
        with self.assertRaisesRegex(RecordError, "^nightly: "):
            tiny_run(name="nightly", outputs=OUTPUTS[:2])

    def test_outputs_are_a_tuple_of_output(self):
        # A generator would be empty after the checks read it once.
        for outputs in (list(OUTPUTS), (output for output in OUTPUTS), OUTPUTS[0]):
            with (
                self.subTest(outputs=type(outputs).__name__),
                self.assertRaisesRegex(RecordError, "tuple of Output"),
            ):
                Run("bad", tiny_run().system, tiny_run().scoring, outputs)
        rows = tuple({"query_id": o.query_id, "results": o.results} for o in OUTPUTS)
        with self.assertRaisesRegex(RecordError, "tuple of Output"):
            Run("bad", tiny_run().system, tiny_run().scoring, rows)

    def test_the_name_of_a_run_is_a_string(self):
        for name in (None, 7, ("a", "b"), {"a"}, ["a"]):
            with self.subTest(name=name), self.assertRaises(RecordError):
                tiny_run(name=name)


class ManifestTest(unittest.TestCase):
    def test_manifest_has_one_digest_per_artifact_and_one_for_outputs(self):
        manifest = tiny_run().manifest
        self.assertEqual(set(manifest.system), {"corpus", "ranking"})
        self.assertEqual(set(manifest.scoring), {"labels", "evaluator"})
        self.assertEqual(manifest.system["ranking"], digest("r1"))
        self.assertEqual(manifest.scoring["labels"], digest(LABELS))
        self.assertRegex(manifest.outputs, "^[0-9a-f]{64}$")

    def test_equal_runs_have_equal_manifests(self):
        self.assertEqual(tiny_run().manifest, tiny_run().manifest)

    def test_a_manifest_names_its_run_and_the_name_changes_no_digest(self):
        first, second = tiny_run("a").manifest, tiny_run("b").manifest
        self.assertEqual((first.name, second.name), ("a", "b"))
        self.assertEqual(replace(second, name="a"), first)
        self.assertEqual(first.changed(second), set())

    def test_changing_one_artifact_changes_only_its_digest(self):
        base = tiny_run().manifest
        variants = {
            "ranking": tiny_run(ranking="r2"),
            "evaluator": tiny_run(k=3),
            "labels": tiny_run(labels={**LABELS, "q3": ["d9"]}),
            "corpus": replace(tiny_run(), system={"corpus": ["d1"], "ranking": "r1"}),
        }
        for name, run in variants.items():
            with self.subTest(artifact=name):
                self.assertEqual(base.changed(run.manifest), {name})
                self.assertEqual(base.outputs, run.manifest.outputs)

    def test_changing_an_output_changes_only_the_outputs_digest(self):
        base = tiny_run()
        for changes in ({"results": ("d1",)}, {"status": TIMEOUT, "results": ()}):
            with self.subTest(changes=changes):
                other = with_output(base, 0, **changes).manifest
                self.assertEqual(base.manifest.changed(other), set())
                self.assertNotEqual(base.manifest.outputs, other.outputs)

    def test_an_empty_result_and_a_timeout_have_different_output_digests(self):
        empty = with_output(tiny_run(), 0, results=())
        timed_out = with_output(tiny_run(), 0, status=TIMEOUT, results=())
        self.assertNotEqual(empty.manifest.outputs, timed_out.manifest.outputs)

    def test_an_artifact_on_one_side_only_counts_as_changed(self):
        base, extra = tiny_run().manifest, tiny_run(index="i1").manifest
        self.assertEqual(base.changed(extra), {"index"})
        self.assertEqual(extra.changed(base), {"index"})

    def test_an_artifact_that_moves_between_groups_counts_as_changed(self):
        base = tiny_run(judge="j1")
        moved = replace(
            tiny_run(), scoring={**base.scoring, "judge": base.system["judge"]}
        )
        self.assertEqual(base.manifest.changed(moved.manifest), {"judge"})


class BundleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tiny.json"
        self.run_ = tiny_run()
        save(self.run_, self.path)

    def edit(self, change):
        bundle = json.loads(self.path.read_text())
        change(bundle)
        self.path.write_text(json.dumps(bundle))
        return bundle

    def assert_refused(self, name):
        with self.assertRaises(RecordError) as caught:
            load(self.path)
        self.assertIn(f"does not match its manifest: {name}", str(caught.exception))

    def test_load_returns_the_run_that_was_saved(self):
        self.assertEqual(load(self.path), self.run_)

    def test_equal_runs_are_saved_as_the_same_bytes(self):
        first = self.path.read_bytes()
        reordered = replace(
            self.run_,
            system=dict(reversed(self.run_.system.items())),
            scoring=dict(reversed(self.run_.scoring.items())),
        )
        self.assertEqual(reordered, self.run_)
        save(reordered, self.path)
        self.assertEqual(self.path.read_bytes(), first)

    def test_bundle_holds_the_run_and_its_manifest(self):
        bundle = json.loads(self.path.read_text())
        self.assertEqual(
            set(bundle), {"name", "system", "scoring", "outputs", "manifest"}
        )
        self.assertEqual(
            set(bundle["manifest"]), {"name", "system", "scoring", "outputs"}
        )
        self.assertEqual(bundle["manifest"]["name"], bundle["name"])

    def test_an_edit_to_any_artifact_is_refused_by_name(self):
        edits = {
            "corpus": lambda b: b["system"].update(corpus=["d1"]),
            "ranking": lambda b: b["system"].update(ranking="r2"),
            "labels": lambda b: b["scoring"]["labels"].update(q3=["d9"]),
            "evaluator": lambda b: b["scoring"]["evaluator"].update(k=3),
        }
        for name, change in edits.items():
            with self.subTest(artifact=name):
                save(self.run_, self.path)
                self.edit(change)
                self.assert_refused(name)

    def test_edited_results_are_refused(self):
        self.edit(lambda b: b["outputs"][2].update(results=["d3", "d8", "d9"]))
        self.assert_refused("outputs")

    def test_an_edited_status_is_refused(self):
        self.edit(lambda b: b["outputs"][0].update(status="timeout", results=[]))
        self.assert_refused("outputs")

    def test_an_edited_manifest_digest_is_refused(self):
        self.edit(lambda b: b["manifest"]["system"].update(ranking=digest("r2")))
        self.assert_refused("ranking")
        save(self.run_, self.path)
        self.edit(lambda b: b["manifest"].update(outputs=digest([])))
        self.assert_refused("outputs")

    def test_an_edited_name_is_refused(self):
        self.edit(lambda b: b.update(name="other"))
        self.assert_refused("name")
        save(self.run_, self.path)
        self.edit(lambda b: b["manifest"].update(name="other"))
        self.assert_refused("name")

    def test_a_field_that_the_module_does_not_write_is_refused(self):
        for change in (
            lambda b: b.update(reviewed_by="nobody"),
            lambda b: b["outputs"][0].update(note="edited"),
            lambda b: b["manifest"].update(note="edited"),
        ):
            with self.subTest(change=change):
                save(self.run_, self.path)
                self.edit(change)
                with self.assertRaisesRegex(RecordError, "not a run bundle"):
                    load(self.path)

    def test_a_list_that_became_an_object_is_refused(self):
        # tuple() of an object gives its keys, so {"d1": 0, ...} would pass
        # for the results ["d1", ...] if the type were not checked.
        for change in (
            lambda b: b["outputs"][0].update(results=dict.fromkeys(OUTPUTS[0].results)),
            lambda b: b.update(outputs={"q1": b["outputs"][0]}),
            lambda b: b["outputs"].__setitem__(0, list(b["outputs"][0])),
        ):
            with self.subTest(change=change):
                save(self.run_, self.path)
                self.edit(change)
                with self.assertRaisesRegex(RecordError, "not a run bundle"):
                    load(self.path)

    def test_a_file_that_is_not_json_is_refused(self):
        for content in (self.path.read_bytes()[:100], b"", b"\xff\xfe"):
            with self.subTest(content=content[:20]):
                self.path.write_bytes(content)
                with self.assertRaisesRegex(RecordError, "not a run bundle"):
                    load(self.path)
        for bundle in ([], "run", None, 7):
            with (
                self.subTest(bundle=bundle),
                self.assertRaisesRegex(RecordError, "not a run bundle"),
            ):
                parse(bundle)

    def test_a_removed_manifest_entry_is_refused(self):
        self.edit(lambda b: b["manifest"]["system"].pop("corpus"))
        self.assert_refused("corpus")

    def test_an_artifact_added_after_the_run_is_refused(self):
        self.edit(lambda b: b["system"].update(index="i1"))
        self.assert_refused("index")

    def test_an_artifact_moved_between_groups_is_refused(self):
        # The fixed-output rule depends on the group, so the manifest covers it.
        self.edit(lambda b: b["scoring"].update(ranking=b["system"].pop("ranking")))
        self.assert_refused("ranking")

    def test_every_mismatch_is_listed(self):
        def change(bundle):
            bundle["system"]["ranking"] = "r2"
            bundle["scoring"]["labels"]["q3"] = ["d9"]
            bundle["outputs"][0]["results"] = []

        self.edit(change)
        self.assert_refused("labels, outputs, ranking")

    def test_a_dropped_row_is_refused_even_when_the_manifest_is_rewritten(self):
        def change(bundle):
            bundle["outputs"].pop()
            bundle["manifest"]["outputs"] = digest(bundle["outputs"])

        self.edit(change)
        with self.assertRaisesRegex(RecordError, "q3"):
            load(self.path)

    def test_a_malformed_bundle_is_refused(self):
        for change in (
            lambda b: b.pop("manifest"),
            lambda b: b.pop("outputs"),
            lambda b: b["outputs"][0].pop("status"),
            lambda b: b.update(outputs="q1"),
            lambda b: b.update(manifest=["system"]),
            lambda b: b["manifest"].update(extra="field"),
            lambda b: b["manifest"].update(system=["ranking"]),
            lambda b: b["manifest"].update(scoring="labels"),
        ):
            with self.subTest(change=change):
                save(self.run_, self.path)
                self.edit(change)
                with self.assertRaisesRegex(RecordError, "not a run bundle"):
                    load(self.path)

    def test_a_bundle_with_malformed_content_is_refused(self):
        for change in (
            lambda b: b.update(system=["ranking"]),
            lambda b: b["outputs"][0].update(results="d1"),
            lambda b: b["outputs"][0].update(status="skipped"),
            lambda b: b["scoring"]["labels"].update(q1="d1"),
        ):
            with self.subTest(change=change):
                save(self.run_, self.path)
                self.edit(change)
                with self.assertRaises(RecordError):
                    load(self.path)

    def test_parse_checks_bundle_json_without_a_file(self):
        bundle = json.loads(self.path.read_text())
        self.assertEqual(parse(bundle), self.run_)
        bundle["scoring"]["labels"]["q3"] = ["d9"]
        with self.assertRaisesRegex(RecordError, "labels"):
            parse(bundle)

    def test_a_hash_shows_consistency_not_authorship(self):
        # Someone who rewrites an artifact and its manifest entry passes load.
        # The comparison with an untouched baseline still names the artifact.
        def change(bundle):
            bundle["scoring"]["labels"]["q3"] = ["d9"]
            bundle["manifest"]["scoring"]["labels"] = digest(
                bundle["scoring"]["labels"]
            )

        self.edit(change)
        rewritten = load(self.path)
        verdict = compare(self.run_, rewritten, ["ranking"])
        self.assertFalse(verdict.comparable)
        self.assertEqual(verdict.undeclared, ("labels",))


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.base = tiny_run("base")
        self.reranked = tiny_run(
            "reranked",
            ranking="r2",
            outputs=(OUTPUTS[0], Output("q2", OK, ("d2", "d8", "d9")), OUTPUTS[2]),
        )

    def test_a_declared_system_change_is_comparable(self):
        verdict = compare(self.base, self.reranked, ["ranking"])
        self.assertTrue(verdict.comparable)
        self.assertEqual(verdict.declared, ("ranking",))
        self.assertEqual(verdict.changed, ("ranking",))
        self.assertEqual(verdict.undeclared, ())
        self.assertFalse(verdict.outputs_must_match)
        self.assertFalse(verdict.outputs_identical)

    def test_an_undeclared_change_is_rejected_by_name(self):
        confounded = replace(
            self.reranked, system={**self.reranked.system, "corpus": ["d1", "d2"]}
        )
        verdict = compare(self.base, confounded, ["ranking"])
        self.assertFalse(verdict.comparable)
        self.assertEqual(verdict.changed, ("corpus", "ranking"))
        self.assertEqual(verdict.undeclared, ("corpus",))

    def test_an_undeclared_change_is_rejected_even_with_identical_outputs(self):
        relabeled = tiny_run(labels={**LABELS, "q3": ["d9"]})
        verdict = compare(self.base, relabeled, ["ranking"])
        self.assertTrue(verdict.outputs_identical)
        self.assertFalse(verdict.comparable)
        self.assertEqual(verdict.undeclared, ("labels",))

    def test_an_artifact_that_only_one_run_has_is_an_undeclared_change(self):
        verdict = compare(self.base, tiny_run(index="i1"), ["ranking"])
        self.assertFalse(verdict.comparable)
        self.assertEqual(verdict.undeclared, ("index",))

    def test_a_declared_name_that_is_no_artifact_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "rankng"):
            compare(self.base, self.reranked, ["rankng"])

    def test_declared_names_must_be_a_list_not_one_string(self):
        for declared in ("ranking", b"ranking", [1], [("ranking",)], [None]):
            with (
                self.subTest(declared=declared),
                self.assertRaisesRegex(TypeError, "list of artifact names"),
            ):
                compare(self.base, self.reranked, declared)

    def test_a_declared_change_that_did_not_happen_is_still_comparable(self):
        verdict = compare(self.base, tiny_run("again"), ["ranking"])
        self.assertTrue(verdict.comparable)
        self.assertEqual(verdict.changed, ())

    def test_a_declared_change_that_did_not_happen_does_not_free_the_outputs(self):
        flaky = tiny_run("flaky", outputs=self.reranked.outputs)
        verdict = compare(self.base, flaky, ["ranking"])
        self.assertEqual(verdict.changed, ())
        self.assertTrue(verdict.outputs_must_match)
        self.assertFalse(verdict.comparable)

    def test_a_declared_system_artifact_may_exist_in_one_run_only(self):
        with_index = tiny_run("with-index", index="i1")
        added = replace(self.reranked, system=with_index.system)
        removed = replace(with_index, outputs=self.reranked.outputs)
        for baseline, candidate in ((self.base, added), (removed, self.base)):
            with self.subTest(baseline=baseline.name):
                verdict = compare(baseline, candidate, ["index"])
                self.assertEqual(verdict.changed, ("index",))
                self.assertFalse(verdict.outputs_must_match)
                self.assertTrue(verdict.comparable)

    def test_a_rescore_with_identical_outputs_is_comparable(self):
        verdict = compare(self.base, tiny_run("rescore", k=3), ["evaluator"])
        self.assertTrue(verdict.comparable)
        self.assertEqual(verdict.changed, ("evaluator",))
        self.assertTrue(verdict.outputs_must_match)
        self.assertTrue(verdict.outputs_identical)

    def test_a_rescore_with_changed_outputs_is_rejected(self):
        rescore = tiny_run("rescore", k=3, outputs=self.reranked.outputs)
        verdict = compare(self.base, rescore, ["evaluator"])
        self.assertEqual(verdict.undeclared, ())
        self.assertTrue(verdict.outputs_must_match)
        self.assertFalse(verdict.outputs_identical)
        self.assertFalse(verdict.comparable)

    def test_the_fixed_output_rule_covers_every_scoring_artifact(self):
        relabeled = tiny_run(
            labels={**LABELS, "q3": ["d9"]}, outputs=self.reranked.outputs
        )
        for declared in (["labels"], ["labels", "evaluator"]):
            with self.subTest(declared=declared):
                verdict = compare(self.base, relabeled, declared)
                self.assertTrue(verdict.outputs_must_match)
                self.assertFalse(verdict.comparable)

    def test_declaring_a_system_artifact_lets_outputs_change(self):
        both = tiny_run("both", ranking="r2", k=3, outputs=self.reranked.outputs)
        verdict = compare(self.base, both, ["evaluator", "ranking"])
        self.assertFalse(verdict.outputs_must_match)
        self.assertTrue(verdict.comparable)
        self.assertFalse(compare(self.base, both, ["evaluator"]).comparable)
        self.assertEqual(
            compare(self.base, both, ["evaluator"]).undeclared, ("ranking",)
        )

    def test_a_declared_scoring_artifact_may_exist_in_one_run_only(self):
        judged = replace(self.base, scoring={**self.base.scoring, "judge": "j1"})
        for baseline, candidate in ((self.base, judged), (judged, self.base)):
            verdict = compare(baseline, candidate, ["judge"])
            self.assertEqual(verdict.changed, ("judge",))
            self.assertTrue(verdict.outputs_must_match)
            self.assertTrue(verdict.comparable)

    def test_an_undeclared_evaluator_change_is_rejected(self):
        verdict = compare(self.base, tiny_run(k=3), ["ranking"])
        self.assertFalse(verdict.comparable)
        self.assertEqual(verdict.undeclared, ("evaluator",))

    def test_a_rerun_declares_nothing_and_must_reproduce_the_outputs(self):
        same = compare(self.base, tiny_run("rerun"), [])
        self.assertTrue(same.comparable)
        self.assertEqual((same.declared, same.changed), ((), ()))
        flaky = with_output(tiny_run("flaky"), 2, status=TIMEOUT, results=())
        verdict = compare(self.base, flaky, [])
        self.assertEqual(verdict.changed, ())
        self.assertFalse(verdict.outputs_identical)
        self.assertFalse(verdict.comparable)

    def test_a_manifest_check_does_not_replace_a_coverage_check(self):
        # A timeout can happen with no recorded change. Under a declared system
        # change the manifests then pass, so the summary must show the gap.
        flaky = with_output(self.reranked, 2, status=TIMEOUT, results=())
        self.assertTrue(compare(self.base, flaky, ["ranking"]).comparable)
        summary = summarize(flaky)
        self.assertEqual((summary.completed, summary.attempted), (2, 3))

    def test_names_are_reported_in_sorted_order(self):
        other = tiny_run(ranking="r2", k=3, labels={**LABELS, "q3": ["d9"]})
        verdict = compare(self.base, other, ["ranking", "evaluator"])
        self.assertEqual(verdict.declared, ("evaluator", "ranking"))
        self.assertEqual(verdict.changed, ("evaluator", "labels", "ranking"))
        # Eight names, so that an unsorted set is not in order by chance.
        names = [f"s{n}" for n in range(8)]
        before = tiny_run(**dict.fromkeys(names, 1))
        after = tiny_run(**dict.fromkeys(names, 2))
        verdict = compare(before, after, reversed(names[:4]))
        self.assertEqual(verdict.declared, tuple(names[:4]))
        self.assertEqual(verdict.changed, tuple(names))
        self.assertEqual(verdict.undeclared, tuple(names[4:]))


class SummarizeTest(unittest.TestCase):
    def test_hit_at_k_counts_a_relevant_id_within_the_first_k_results(self):
        expected = {1: [1, 0, 0], 2: [1, 1, 0], 3: [1, 1, 1], 4: [1, 1, 1]}
        for k, scores in expected.items():
            with self.subTest(k=k):
                summary = summarize(tiny_run(k=k))
                self.assertEqual(list(summary.scores.values()), scores)
                self.assertEqual((summary.metric, summary.cutoff), (f"Hit@{k}", k))
                self.assertEqual(summary.hits, sum(scores))

    def test_a_query_with_no_relevant_result_scores_zero_at_any_cutoff(self):
        run = with_output(tiny_run(k=3), 2, results=("d7", "d8", "d9"))
        self.assertEqual(summarize(run).scores["q3"], 0)

    def test_any_one_of_several_relevant_ids_is_a_hit(self):
        run = tiny_run(labels={**LABELS, "q3": ["d3", "d8"]})
        self.assertEqual(summarize(run).scores["q3"], 1)

    def test_both_rates_are_equal_when_every_query_completes(self):
        summary = summarize(tiny_run(k=2))
        self.assertEqual((summary.attempted, summary.completed), (3, 3))
        self.assertEqual(summary.completed_mean, 2 / 3)
        self.assertEqual(summary.attempted_hit_rate, 2 / 3)

    def test_a_timeout_leaves_one_denominator_and_stays_in_the_other(self):
        run = with_output(tiny_run(k=2), 2, status=TIMEOUT, results=())
        summary = summarize(run)
        self.assertIsNone(summary.scores["q3"])
        self.assertEqual((summary.attempted, summary.completed), (3, 2))
        self.assertEqual(summary.hits, 2)
        self.assertEqual(summary.completed_mean, 2 / 2)
        self.assertEqual(summary.attempted_hit_rate, 2 / 3)

    def test_a_timed_out_hit_lowers_only_the_attempted_rate(self):
        run = with_output(tiny_run(k=2), 0, status=TIMEOUT, results=())
        summary = summarize(run)
        self.assertEqual(summary.completed_mean, 1 / 2)
        self.assertEqual(summary.attempted_hit_rate, 1 / 3)

    def test_a_completed_query_with_no_results_stays_in_both_denominators(self):
        summary = summarize(with_output(tiny_run(), 0, results=()))
        self.assertEqual(summary.scores["q1"], 0)
        self.assertEqual((summary.attempted, summary.completed), (3, 3))
        self.assertEqual(summary.completed_mean, 0.0)

    def test_a_run_where_nothing_completed_has_no_completed_mean(self):
        outputs = tuple(Output(q, TIMEOUT, ()) for q in LABELS)
        summary = summarize(tiny_run(outputs=outputs))
        self.assertIsNone(summary.completed_mean)
        self.assertEqual(summary.attempted_hit_rate, 0.0)
        self.assertEqual((summary.attempted, summary.completed), (3, 0))


class PairedDeltasTest(unittest.TestCase):
    def test_delta_is_candidate_minus_baseline_per_query(self):
        better = tiny_run(
            outputs=(
                Output("q1", OK, ("d8", "d1", "d9")),
                Output("q2", OK, ("d2", "d8", "d9")),
                OUTPUTS[2],
            )
        )
        deltas = paired_deltas(summarize(tiny_run()), summarize(better))
        self.assertEqual(deltas, {"q1": -1, "q2": 1, "q3": 0})

    def test_a_query_that_did_not_complete_in_both_runs_is_left_out(self):
        base = summarize(with_output(tiny_run(), 0, status=TIMEOUT, results=()))
        candidate = summarize(with_output(tiny_run(), 2, status=TIMEOUT, results=()))
        self.assertEqual(paired_deltas(base, candidate), {"q2": 0})

    def test_scores_from_different_metrics_are_not_paired(self):
        with self.assertRaises(ValueError):
            paired_deltas(summarize(tiny_run(k=1)), summarize(tiny_run(k=3)))


class ModuleBoundaryTest(unittest.TestCase):
    SOURCE = (ROOT / "examples" / "repro_eval.py").read_text()

    def test_module_imports_only_the_standard_library(self):
        imported = set()
        for node in ast.walk(ast.parse(self.SOURCE)):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
        self.assertLessEqual(imported, set(sys.stdlib_module_names))

    def test_module_parses_as_python_3_10(self):
        ast.parse(self.SOURCE, feature_version=(3, 10))

    def test_checks_still_run_when_python_disables_assert(self):
        code = (
            "import repro_eval\n"
            "try:\n"
            "    repro_eval.Run('bad', {}, {}, ())\n"
            "except repro_eval.RecordError:\n"
            "    print('refused')\n"
        )
        result = subprocess.run(
            [sys.executable, "-O", "-c", code],
            capture_output=True,
            text=True,
            cwd=ROOT / "examples",
            check=False,
        )
        self.assertEqual((result.stdout, result.stderr), ("refused\n", ""))


if __name__ == "__main__":
    unittest.main()
