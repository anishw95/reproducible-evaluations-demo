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
from collections import OrderedDict, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from repro_eval import (  # noqa: E402
    ATTRIBUTES,
    CUT,
    ELAPSED_MS,
    IDS,
    MAX_DEPTH,
    OK,
    RANK,
    REQUEST_ID,
    RETRIEVE,
    SCORES,
    STAGES,
    TIMEOUT,
    Divergence,
    Output,
    RecordError,
    Run,
    Stage,
    cap,
    compare,
    digest,
    load,
    normalize,
    paired_deltas,
    parse,
    save,
    stage_diff,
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


def stage(name, ids, scores=None, status=OK, request="run-a", elapsed=5):
    """Build one stage record. Pass ids=None for a stage that returned nothing."""
    attributes = {REQUEST_ID: request, ELAPSED_MS: elapsed}
    if ids is not None:
        attributes[IDS] = list(ids)
        attributes[SCORES] = [0.9, 0.8, 0.7, 0.6, 0.5][: len(ids)]
    if scores is not None:
        attributes[SCORES] = list(scores)
    return Stage(name, status, attributes)


def traced(output, request="run-a", elapsed=5):
    """Give a completed output a trace of every stage that ends in its results."""
    pool = (*output.results, "d6", "d7")
    trace = (
        stage(RETRIEVE, sorted(pool), request=request, elapsed=elapsed),
        stage(RANK, pool, request=request, elapsed=elapsed),
        stage(CUT, output.results, request=request, elapsed=elapsed),
    )
    return replace(output, trace=trace)


def traced_run(name="traced", request="run-a", elapsed=5, **changes):
    outputs = tuple(traced(output, request, elapsed) for output in OUTPUTS)
    return tiny_run(name, outputs=outputs, **changes)


def with_stage(run, query, position, **changes):
    """Change one stage of one query, and keep the rest of the trace."""
    trace = list(run.outputs[query].trace)
    trace[position] = replace(trace[position], **changes)
    return with_output(run, query, trace=tuple(trace))


def with_attribute(run, query, position, name, value):
    attributes = {**run.outputs[query].trace[position].attributes, name: value}
    return with_stage(run, query, position, attributes=attributes)


def timed_out_at(run, query, position, request="run-a"):
    """Make one query time out at the stage in the given position."""
    trace = run.outputs[query].trace[:position] + (
        stage(STAGES[position], None, status=TIMEOUT, request=request, elapsed=500),
    )
    return with_output(run, query, status=TIMEOUT, results=(), trace=trace)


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
    def test_a_malformed_output_is_refused_with_the_rule_that_it_breaks(self):
        stage = Stage(RETRIEVE, OK, {})
        for arguments, rule in (
            ((1, OK, ("d1",)), "query_id must be a plain str"),
            (("q1", "skipped", ("d1",)), "status must be one of ok, timeout"),
            (("q1", OK, ["d1"]), "results must be a tuple of plain str"),
            (("q1", OK, "d1"), "results must be a tuple of plain str"),
            (("q1", OK, (1,)), "results must be a tuple of plain str"),
            (("q1", TIMEOUT, ("d1",)), "a query that timed out has no results"),
            (("q1", OK, ("d1",), [stage]), "trace must be a tuple of Stage"),
            (("q1", OK, ("d1",), ("retrieve",)), "trace must be a tuple of Stage"),
        ):
            with (
                self.subTest(arguments=arguments),
                self.assertRaisesRegex(RecordError, f"^malformed output: {rule}: "),
            ):
                Output(*arguments)

    def test_a_completed_query_may_return_nothing(self):
        self.assertEqual(Output("q1", OK, ()).results, ())

    def test_an_id_that_json_would_read_back_as_another_string_is_refused(self):
        # JSON writes these two code points as one escaped pair and reads the
        # pair back as one character, so a saved run would not load back equal.
        pair = "\ud800\udc00"
        rule = "JSON would not read back the query id and the results unchanged"
        for arguments in ((pair, OK, ()), ("q1", OK, ("d1", pair))):
            with (
                self.subTest(arguments=ascii(arguments)),
                self.assertRaisesRegex(RecordError, f"^malformed output: {rule}: "),
            ):
                Output(*arguments)
        with self.assertRaisesRegex(
            RecordError, "the name of a run must be a plain str"
        ):
            Run(pair, tiny_run().system, tiny_run().scoring, OUTPUTS)
        # One such code point alone reads back unchanged.
        self.assertEqual(Output("q1", OK, ("\ud800",)).results, ("\ud800",))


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

    def test_an_artifact_that_json_reads_back_as_another_type_is_refused(self):
        # Each value equals what JSON reads back. JSON still returns a plain
        # dict, list, or string in its place, and save() cannot write the
        # first one on Python 3.10.
        class Name(str):
            pass

        for value in (
            defaultdict(list, {"rev": [1]}),
            OrderedDict(rev=1),
            {"rev": [Name("r1")]},
            [{"nested": OrderedDict(rev=1)}],
            {"rev": 1, "map": defaultdict(list)},
            {"map": defaultdict(list), "rev": 1},
            {"map": {1: "a", "1": "b"}},
            {Name("rev"): 1},
            # JSON writes these two names the same way and keeps one of them.
            {"\ud800\udc00": 1, "\U00010000": 2},
            # JSON reads this name back as another string.
            {"\ud800\udc00": 1},
        ):
            with (
                self.subTest(value=ascii(value)),
                self.assertRaisesRegex(RecordError, "not plain JSON data: index"),
            ):
                tiny_run(index=value)
        for value in ({"rev": [1, 1.0, True, None, "r1"]}, {"rev": {}, "ids": []}):
            self.assertEqual(tiny_run(index=value).system["index"], value)

    def test_an_artifact_may_nest_lists_and_dicts_up_to_a_fixed_depth(self):
        def nested(depth, wrap, innermost=0):
            value = innermost
            for _ in range(depth):
                value = wrap(value)
            return value

        def called_from(frames, call):
            return call() if frames == 0 else called_from(frames - 1, call)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "deep.json"
        self.assertEqual(MAX_DEPTH, 64)
        for wrap in (lambda value: [value], lambda value: {"k": value}):
            with self.subTest(kind=type(wrap(0)).__name__):
                # An empty list or dict is a level of its own.
                deepest = (
                    nested(MAX_DEPTH, wrap),
                    nested(MAX_DEPTH - 1, wrap, []),
                    nested(MAX_DEPTH - 1, wrap, {}),
                )
                for value in deepest:
                    run = tiny_run(index=value)
                    save(run, path)
                    self.assertEqual(load(path), run)
                # The rule does not depend on how deep the caller already is.
                self.assertEqual(called_from(200, lambda: load(path)), run)
                for depth in (MAX_DEPTH + 1, 500, 100_000):
                    with self.assertRaisesRegex(
                        RecordError,
                        "^tiny: artifact nests .* more than 64 deep: index$",
                    ):
                        tiny_run(index=nested(depth, wrap))

    def test_the_depth_of_an_artifact_is_the_depth_of_its_deepest_part(self):
        def nested(depth):
            value = 0
            for level in range(depth):
                value = [value] if level % 2 else {"k": value}
            return value

        def empty_inside(depth, innermost):
            value = innermost
            for _ in range(depth - 1):
                value = [value]
            return value

        itself = []
        itself.append(itself)
        too_deep = {
            "a branch that is not the first": [0, {"a": 1, "b": nested(MAX_DEPTH)}],
            "a list that contains itself": itself,
            "an empty list is a level": empty_inside(MAX_DEPTH + 1, []),
            "an empty dict is a level": empty_inside(MAX_DEPTH + 1, {}),
        }
        tiny_run(index=[0, {"a": 1, "b": nested(MAX_DEPTH - 2)}])
        for innermost in ([], {}):
            value = empty_inside(MAX_DEPTH, innermost)
            self.assertEqual(tiny_run(index=value).system["index"], value)
        for case, value in too_deep.items():
            with (
                self.subTest(case=case),
                self.assertRaisesRegex(RecordError, "more than 64 deep: index$"),
            ):
                tiny_run(index=value)
        scoring = {**tiny_run().scoring, "judge": nested(MAX_DEPTH + 1)}
        with self.assertRaisesRegex(RecordError, "more than 64 deep: judge$"):
            Run("tiny", tiny_run().system, scoring, OUTPUTS)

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

    def test_a_subclass_of_stage_or_of_output_is_refused(self):
        # A bundle reads back as a plain Stage and a plain Output. Neither
        # equals an instance of a subclass, so the run would not load back equal.
        class OtherStage(Stage):
            pass

        class OtherOutput(Output):
            pass

        with self.assertRaisesRegex(RecordError, "trace must be a tuple of Stage"):
            Output("q1", OK, ("d1",), (OtherStage(RETRIEVE, OK, {}),))
        outputs = (OtherOutput("q1", OK, ("d1", "d8", "d9")), *OUTPUTS[1:])
        with self.assertRaisesRegex(RecordError, "tuple of Output"):
            Run("bad", tiny_run().system, tiny_run().scoring, outputs)

    def test_outputs_are_a_tuple_of_output(self):
        # A generator would be empty after the checks read it once.
        for outputs in (list(OUTPUTS), (output for output in OUTPUTS), OUTPUTS[0]):
            with (
                self.subTest(outputs=type(outputs).__name__),
                self.assertRaisesRegex(RecordError, "tuple of Output"),
            ):
                Run("bad", tiny_run().system, tiny_run().scoring, outputs)
        rows = tuple({"query_id": o.query_id, "results": o.results} for o in OUTPUTS)
        for outputs in (rows, (*OUTPUTS[:2], rows[2]), (*OUTPUTS, None)):
            with self.assertRaisesRegex(RecordError, "tuple of Output"):
                Run("bad", tiny_run().system, tiny_run().scoring, outputs)

    def test_the_name_of_a_run_is_a_string(self):
        for name in (None, 7, ("a", "b"), {"a"}, ["a"]):
            with self.subTest(name=name), self.assertRaises(RecordError):
                tiny_run(name=name)


class ManifestTest(unittest.TestCase):
    def test_manifest_has_one_digest_per_artifact_and_two_for_the_outputs(self):
        manifest = tiny_run().manifest
        self.assertEqual(set(manifest.system), {"corpus", "ranking"})
        self.assertEqual(set(manifest.scoring), {"labels", "evaluator"})
        self.assertEqual(manifest.system["ranking"], digest("r1"))
        self.assertEqual(manifest.scoring["labels"], digest(LABELS))
        self.assertRegex(manifest.outputs, "^[0-9a-f]{64}$")
        self.assertRegex(manifest.rows, "^[0-9a-f]{64}$")
        self.assertRegex(manifest.seal, "^[0-9a-f]{64}$")
        self.assertEqual(len({manifest.outputs, manifest.rows, manifest.seal}), 3)

    def test_equal_runs_have_equal_manifests(self):
        self.assertEqual(tiny_run().manifest, tiny_run().manifest)

    def test_a_manifest_has_a_digest_of_the_name_and_no_other_digest_depends_on_it(
        self,
    ):
        first, second = tiny_run("a").manifest, tiny_run("b").manifest
        self.assertEqual((first.name, second.name), (digest("a"), digest("b")))
        self.assertNotEqual(first.seal, second.seal)
        self.assertEqual(replace(second, name=digest("a"), seal=first.seal), first)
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
            set(bundle["manifest"]),
            {"name", "system", "scoring", "outputs", "rows", "seal"},
        )
        self.assertEqual(bundle["manifest"]["name"], digest(bundle["name"]))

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
        for name in ("outputs", "rows"):
            with self.subTest(digest=name):
                save(self.run_, self.path)
                bundle = json.loads(self.path.read_text())
                bundle["manifest"][name] = digest([])
                self.path.write_text(json.dumps(bundle))
                self.assert_refused("outputs")

    def test_an_edited_name_is_refused(self):
        self.edit(lambda b: b.update(name="other"))
        with self.assertRaisesRegex(RecordError, "^other: .* its manifest: name$"):
            load(self.path)
        save(self.run_, self.path)
        self.edit(lambda b: b["manifest"].update(name="other"))
        with self.assertRaisesRegex(RecordError, "^tiny: .* its manifest: name$"):
            load(self.path)

    def test_a_field_that_the_module_does_not_write_is_refused(self):
        for change in (
            lambda b: b.update(reviewed_by="nobody"),
            lambda b: b["outputs"][0].update(note="edited"),
            lambda b: b["manifest"].update(note="edited"),
        ):
            with self.subTest(change=change):
                save(traced_run(), self.path)
                self.edit(change)
                with self.assertRaisesRegex(RecordError, "not a run bundle"):
                    load(self.path)

    def test_a_stage_that_is_not_a_stage_record_is_refused_by_query(self):
        # Python words the cause in another way on each version, so the test
        # checks the part that the module writes.
        for change in (
            lambda stages: stages[0].update(note="edited"),
            lambda stages: stages[0].pop("attributes"),
            lambda stages: stages.__setitem__(0, "retrieve"),
            lambda stages: stages.__setitem__(0, ["retrieve", "ok", {}]),
        ):
            with self.subTest(change=change):
                save(traced_run(), self.path)
                bundle = json.loads(self.path.read_text())
                change(bundle["outputs"][1]["trace"])
                self.path.write_text(json.dumps(bundle))
                with self.assertRaisesRegex(RecordError, "^q2: not a stage: "):
                    load(self.path)

    def test_a_list_that_became_an_object_is_refused(self):
        # tuple() of an object gives its keys, so {"d1": 0, ...} would pass
        # for the results ["d1", ...] if the type were not checked.
        for change in (
            lambda b: b["outputs"][0].update(results=dict.fromkeys(OUTPUTS[0].results)),
            lambda b: b["outputs"][0].update(trace={}),
            lambda b: b.update(outputs={"q1": b["outputs"][0]}),
            lambda b: b["outputs"].__setitem__(0, list(b["outputs"][0])),
        ):
            with self.subTest(change=change):
                save(self.run_, self.path)
                self.edit(change)
                with self.assertRaisesRegex(RecordError, "not a run bundle"):
                    load(self.path)

    def test_a_file_that_is_not_json_is_refused(self):
        for content in (self.path.read_bytes()[:100], b"", b"\xff\xfe", b"[" * 200_000):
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

    def test_a_bundle_that_nests_deeper_than_any_run_is_refused(self):
        # An error message shows the value that it refuses. On Python 3.10
        # and 3.11, the repr of a value that nests about 990 deep raises a
        # RecursionError. load() refuses such a bundle before any message
        # shows the value.
        def nested(depth):
            value = "q1"
            for _ in range(depth):
                value = [value]
            return value

        changes = {
            "query id": lambda b, deep: b["outputs"][0].update(query_id=deep),
            "status": lambda b, deep: b["outputs"][0].update(status=deep),
            "result": lambda b, deep: b["outputs"][0].update(results=[deep]),
            "stage name": lambda b, deep: b["outputs"][0].update(
                trace=[{"name": deep}]
            ),
            "manifest": lambda b, deep: b["manifest"].update(rows=deep),
            "run name": lambda b, deep: b.update(name=deep),
        }
        for part, change in changes.items():
            for depth in (1, MAX_DEPTH, 500):
                with self.subTest(part=part, depth=depth):
                    bundle = json.loads(self.path.read_text())
                    change(bundle, nested(depth))
                    self.path.write_text(json.dumps(bundle))
                    with self.assertRaises(RecordError) as refused:
                        load(self.path)
                    if depth == 500:
                        self.assertEqual(
                            str(refused.exception),
                            "not a run bundle: it nests lists or objects more than"
                            " 66 deep",
                        )
                    save(self.run_, self.path)
        # A query id sits three levels inside a bundle, so 63 more levels
        # reach the limit of 66, and 64 more levels pass it.
        for depth, problem in (
            (MAX_DEPTH - 1, "^malformed output: query_id must be a plain str"),
            (MAX_DEPTH, "^not a run bundle: it nests lists or objects more than 66"),
        ):
            bundle = json.loads(self.path.read_text())
            bundle["outputs"][0]["query_id"] = nested(depth)
            self.path.write_text(json.dumps(bundle))
            with (
                self.subTest(depth=depth),
                self.assertRaisesRegex(RecordError, problem),
            ):
                load(self.path)
            save(self.run_, self.path)

    def test_parse_refuses_a_value_that_python_cannot_print(self):
        # load() reads only what JSON can hold. parse() takes any dict.
        deep = ()
        for _ in range(5_000):
            deep = (deep,)
        values = [deep]
        if getattr(sys, "get_int_max_str_digits", lambda: 0)():
            values.append(10**5000)
        changes = {
            "run name": lambda b, value: b.update(name=value),
            "query id": lambda b, value: b["outputs"][0].update(query_id=value),
            "status": lambda b, value: b["outputs"][0].update(status=value),
            "result": lambda b, value: b["outputs"][0].update(results=[value]),
            "artifact name": lambda b, value: b["system"].update({value: 1}),
            "manifest entry": lambda b, value: b["manifest"]["system"].update(
                {value: "0" * 64}
            ),
        }
        for value in values:
            for part, change in changes.items():
                bundle = json.loads(self.path.read_text())
                change(bundle, value)
                with (
                    self.subTest(part=part, kind=type(value).__name__),
                    self.assertRaises(RecordError),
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

    def test_a_traced_run_reads_back_equal(self):
        run = timed_out_at(traced_run(), 2, 1)
        save(run, self.path)
        self.assertEqual(load(self.path), run)
        row = json.loads(self.path.read_text())["outputs"][0]
        self.assertEqual(set(row), {"query_id", "status", "results", "trace"})
        self.assertEqual(
            [stage_["name"] for stage_ in row["trace"]], ["retrieve", "rank", "cut"]
        )
        self.assertEqual(set(row["trace"][0]), {"name", "status", "attributes"})

    def test_an_edit_to_any_part_of_a_trace_is_refused(self):
        def attributes(bundle, position):
            return bundle["outputs"][0]["trace"][position]["attributes"]

        edits = {
            "a compared value": lambda b: attributes(b, 0).update(scores=[0.9]),
            "a timing": lambda b: attributes(b, 1).update(elapsed_ms=1),
            "a request id": lambda b: attributes(b, 2).update(request_id="run-z"),
            "a removed value": lambda b: attributes(b, 0).pop("scores"),
            "a removed timing": lambda b: attributes(b, 0).pop("elapsed_ms"),
            "a removed trace": lambda b: b["outputs"][0].update(trace=[]),
        }
        for label, change in edits.items():
            with self.subTest(edit=label):
                save(traced_run(), self.path)
                self.edit(change)
                self.assert_refused("outputs")

    def test_a_trace_that_contradicts_its_results_is_refused_even_when_the_manifest_is_rewritten(
        self,
    ):
        def change(bundle):
            cut = bundle["outputs"][0]["trace"][2]
            cut["attributes"]["ids"] = ["d9", "d8", "d1"]
            bundle["manifest"].update(outputs=digest("any"), rows=digest("any"))

        save(traced_run(), self.path)
        self.edit(change)
        with self.assertRaisesRegex(RecordError, "^q1: .* not the results$"):
            load(self.path)

    def test_a_malformed_bundle_is_refused(self):
        for change in (
            lambda b: b.pop("manifest"),
            lambda b: b.pop("outputs"),
            lambda b: b["outputs"][0].pop("status"),
            lambda b: b["outputs"][0].pop("trace"),
            lambda b: b.update(outputs="q1"),
            lambda b: b.update(outputs={}),
            lambda b: b.update(manifest=["system"]),
            lambda b: b["manifest"].update(extra="field"),
            lambda b: b["manifest"].pop("rows"),
            lambda b: b["manifest"].pop("seal"),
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
            lambda b: b["outputs"][0].update(
                trace=[{"name": "rerank", "status": "ok", "attributes": {}}]
            ),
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

    def test_a_stage_that_breaks_the_contract_in_a_bundle_is_refused_by_query(self):
        stage = {"name": "retrieve", "status": "ok", "attributes": {"scores": ["0.9"]}}
        bundle = self.edit(lambda b: b["outputs"][1].update(trace=[stage]))
        query = bundle["outputs"][1]["query_id"]
        problem = f"^{query}: retrieve: the value of scores does not fit"
        with self.assertRaisesRegex(RecordError, problem):
            load(self.path)

    def test_a_bundle_with_a_new_name_in_every_place_is_refused(self):
        # The manifest holds a digest of the name, so a new name needs a new
        # digest, like any other edit.
        text = self.path.read_text()
        self.assertEqual(text.count('"tiny"'), 1)
        self.path.write_text(text.replace('"tiny"', '"other"'))
        with self.assertRaisesRegex(RecordError, "^other: .* its manifest: name$"):
            load(self.path)

    def test_a_file_with_a_name_twice_in_one_object_is_refused(self):
        # json.loads() keeps the last of two equal names. An edited value in
        # front of the real one would load without a trace of the edit.
        text = self.path.read_text()
        real = '"ranking": "r1"'
        self.assertEqual(text.count(real), 1)
        self.path.write_text(text.replace(real, f'"ranking": "r9",\n    {real}'))
        with self.assertRaisesRegex(RecordError, "not a run bundle: .*twice.*ranking"):
            load(self.path)

    def test_parse_names_a_manifest_entry_that_is_not_a_string(self):
        bundle = json.loads(self.path.read_text())
        bundle["manifest"]["system"][7] = "0" * 64
        with self.assertRaisesRegex(RecordError, "its manifest: 7$"):
            parse(bundle)

    def test_an_edit_to_the_entries_of_the_manifest_needs_a_new_seal(self):
        # Each edit changes the content and the manifest together, and every
        # digest of an artifact stays valid. Only the seal no longer matches.
        other = tiny_run(ranking="r2", labels={**LABELS, "q1": ["d9"]})
        judged = replace(self.run_, scoring={**self.run_.scoring, "judge": "j1"})

        def remove(bundle):
            del bundle["system"]["corpus"]
            del bundle["manifest"]["system"]["corpus"]

        def move(bundle):
            bundle["scoring"]["corpus"] = bundle["system"].pop("corpus")
            entry = bundle["manifest"]["system"].pop("corpus")
            bundle["manifest"]["scoring"]["corpus"] = entry

        def rename(bundle):
            bundle["system"]["corpus2"] = bundle["system"].pop("corpus")
            entry = bundle["manifest"]["system"].pop("corpus")
            bundle["manifest"]["system"]["corpus2"] = entry

        def transplant(bundle):
            bundle["system"]["ranking"] = other.system["ranking"]
            bundle["manifest"]["system"]["ranking"] = other.manifest.system["ranking"]

        def transplant_labels(bundle):
            bundle["scoring"]["labels"] = other.scoring["labels"]
            bundle["manifest"]["scoring"]["labels"] = other.manifest.scoring["labels"]

        def remove_from_scoring(bundle):
            del bundle["scoring"]["judge"]
            del bundle["manifest"]["scoring"]["judge"]

        def reseal(bundle):
            bundle["manifest"]["seal"] = "0" * 64

        def seal_of_another_type(bundle):
            bundle["manifest"]["seal"] = 5

        changes = (
            remove,
            move,
            rename,
            transplant,
            transplant_labels,
            remove_from_scoring,
            reseal,
            seal_of_another_type,
        )
        for change in changes:
            with self.subTest(change=change.__name__):
                save(judged, self.path)
                self.edit(change)
                with self.assertRaisesRegex(
                    RecordError, "^tiny: .* its manifest: seal$"
                ):
                    load(self.path)

    def test_a_hash_shows_consistency_not_authorship(self):
        # Someone who rewrites an artifact and every digest that covers it
        # passes load. The comparison with an untouched baseline still names
        # the artifact.
        def change(bundle):
            manifest = bundle["manifest"]
            bundle["scoring"]["labels"]["q3"] = ["d9"]
            manifest["scoring"]["labels"] = digest(bundle["scoring"]["labels"])
            del manifest["seal"]
            manifest["seal"] = digest(manifest)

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

    def test_an_error_lists_names_in_sorted_order(self):
        # Eight names, so that an unsorted set is not in order by chance.
        typos = [f"typo{n}" for n in range(8)]
        with self.assertRaisesRegex(ValueError, ": " + ", ".join(typos) + "$"):
            compare(self.base, self.reranked, reversed(typos))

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
        verdict = compare(before, after, reversed(names))
        self.assertEqual(verdict.declared, tuple(names))
        self.assertEqual(verdict.changed, tuple(names))
        self.assertEqual(compare(before, after, []).undeclared, tuple(names))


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


class TraceContractTest(unittest.TestCase):
    def test_contract_names_the_stages_in_pipeline_order(self):
        self.assertEqual(STAGES, ("retrieve", "rank", "cut"))
        self.assertEqual((RETRIEVE, RANK, CUT), STAGES)

    def test_contract_says_for_each_attribute_whether_runs_are_compared_on_it(self):
        # An attribute that is not compared can change without notice, so this
        # list changes only together with this test.
        self.assertEqual(
            [(name, attribute.compared) for name, attribute in ATTRIBUTES.items()],
            [
                ("ids", True),
                ("scores", True),
                ("elapsed_ms", False),
                ("request_id", False),
            ],
        )
        self.assertEqual((IDS, SCORES, ELAPSED_MS, REQUEST_ID), tuple(ATTRIBUTES))

    def test_a_stage_may_record_any_subset_of_the_attributes(self):
        self.assertEqual(Stage(RETRIEVE, OK, {}).attributes, {})
        self.assertEqual(Stage(RANK, TIMEOUT, {ELAPSED_MS: 500}).status, TIMEOUT)
        self.assertEqual(Stage(CUT, OK, {SCORES: [1, 0.5]}).name, CUT)

    def test_a_stage_name_or_status_outside_the_contract_is_refused(self):
        for arguments in (
            ("rerank", OK, {}),
            (RETRIEVE, "skipped", {}),
            (RETRIEVE, OK, [IDS]),
            (RETRIEVE, OK, None),
            (["retrieve"], OK, {}),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(RecordError):
                Stage(*arguments)

    def test_a_malformed_stage_is_refused_with_the_rule_that_it_breaks(self):
        with self.assertRaisesRegex(
            RecordError, "^retrieve: status must be one of ok, timeout, not 'skipped'$"
        ):
            Stage(RETRIEVE, "skipped", {})
        with self.assertRaisesRegex(
            RecordError, "^retrieve: attributes must be a dict, not \\['ids'\\]$"
        ):
            Stage(RETRIEVE, OK, [IDS])
        # save() cannot write a defaultdict on Python 3.10.
        with self.assertRaisesRegex(
            RecordError, "^retrieve: attributes must be a dict"
        ):
            Stage(RETRIEVE, OK, defaultdict(list, {IDS: ["d1"]}))

    def test_a_stage_name_or_a_status_that_is_not_a_plain_string_is_refused(self):
        # Each value equals a name in the contract. JSON would read it back
        # as a plain string, so the run would not load back equal.
        class Name(str):
            pass

        for arguments, problem in (
            ((Name(RETRIEVE), OK, {}), "^the name of a stage must be a plain str"),
            ((RETRIEVE, Name(OK), {}), "^retrieve: status must be a plain str"),
            ((7, OK, {}), "^the name of a stage must be a plain str, not int: 7$"),
            (
                (RETRIEVE, None, {}),
                "^retrieve: status must be a plain str, not NoneType",
            ),
        ):
            with (
                self.subTest(arguments=arguments),
                self.assertRaisesRegex(
                    RecordError, f"{problem}, not Name: '|{problem}"
                ),
            ):
                Stage(*arguments)
        with self.assertRaisesRegex(
            RecordError, "^malformed output: status must be a plain"
        ):
            Output("q1", Name(OK), ("d1",))

    def test_an_attribute_name_that_is_not_a_plain_string_is_refused(self):
        # This name equals "ids", and it is still not the name in the contract.
        class Name(str):
            pass

        problem = (
            "^retrieve: the name of an attribute must be a plain str, not Name: 'ids'$"
        )
        for value in (["d1"], {1, 2}, float("nan")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(RecordError, problem),
            ):
                Stage(RETRIEVE, OK, {Name("ids"): value})

    def test_a_stage_outside_the_contract_is_refused_with_the_stages_it_has(self):
        with self.assertRaisesRegex(
            RecordError, "^stage 'rerank' is .* STAGES has: retrieve, rank, cut$"
        ):
            Stage("rerank", OK, {})

    def test_an_attribute_outside_the_contract_is_refused_with_the_names_it_has(self):
        has = "ATTRIBUTES has: ids, scores, elapsed_ms, request_id$"
        with self.assertRaisesRegex(RecordError, f"^retrieve: .*: candidates\\. {has}"):
            Stage(RETRIEVE, OK, {IDS: ["d1"], "candidates": ["d1"]})
        with self.assertRaisesRegex(
            RecordError, "^retrieve: the name of .*, not int: 7$"
        ):
            Stage(RETRIEVE, OK, {7: ["d1"]})

    def test_a_value_of_the_wrong_shape_is_refused_by_name(self):
        # Each value is plain JSON data and has the wrong shape.
        wrong = {
            IDS: ("d1", [1], None, {"d1": 1}),
            SCORES: (0.9, ["0.9"], [True]),
            ELAPSED_MS: ("5", True, None, [5]),
            REQUEST_ID: (7, None, ["run-a"]),
        }
        shapes = {
            IDS: "A list of strings.",
            SCORES: "A list of numbers.",
            ELAPSED_MS: "A number.",
            REQUEST_ID: "A string.",
        }
        for name, values in wrong.items():
            for value in values:
                problem = (
                    f"^rank: the value of {name} does not fit the trace contract\\."
                    f" {name} holds: {shapes[name]} "
                )
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaisesRegex(RecordError, problem),
                ):
                    Stage(RANK, OK, {name: value})

    def test_a_deep_value_that_json_reads_back_unchanged_has_the_wrong_shape(self):
        # JSON writes a list that nests 600 deep and reads it back unchanged.
        # The value is plain JSON data on every Python version, and no
        # attribute holds such a list.
        deep = ["d1"]
        for _ in range(600):
            deep = [deep]
        text = json.dumps(deep)
        self.assertEqual(json.dumps(json.loads(text)), text)
        with self.assertRaisesRegex(
            RecordError, "^rank: the value of ids does not fit the trace contract"
        ):
            Stage(RANK, OK, {IDS: deep})

    def test_a_value_that_json_cannot_write_is_refused_as_not_plain_json(self):
        # JSON cannot write each value, or reads it back as another value or
        # another type. Some values have the shape that their attribute holds,
        # and some do not. All of them get the same message.
        class Score(float):
            """Stands for the number type of a numeric library."""

        class Text(str):
            pass

        unwritable = {
            SCORES: (
                [0.9, float("nan")],
                [float("inf")],
                [Score(0.9), Score(0.8)],
                (0.9, 0.8),
                (0.9, float("nan")),
                {0.9},
            ),
            ELAPSED_MS: (float("nan"), float("-inf"), Score(5.0), {5}, object()),
            IDS: (["\ud800\udc00"], ("d1",), [Text("d1")], {"d1"}, {1: "d1"}),
            REQUEST_ID: ("\ud800\udc00", Text("run-a"), {"run-a"}, b"run-a"),
        }
        for name, values in unwritable.items():
            for value in values:
                with (
                    self.subTest(name=name, value=ascii(value)),
                    self.assertRaisesRegex(
                        RecordError,
                        f"^rank: the value of {name} is not plain JSON data$",
                    ),
                ):
                    Stage(RANK, OK, {name: value})

    def test_a_value_that_python_cannot_print_still_raises_a_record_error(self):
        # An error message shows the value that it refuses. The repr of a
        # value that nests 100,000 deep runs out of stack, and Python cannot
        # write a number of more than 4,300 digits.
        deep = []
        for _ in range(100_000):
            deep = [deep]
        for part, build in {
            "stage name": lambda: Stage(deep, OK, {}),
            "query id": lambda: Output(deep, OK, ("d1",)),
            "run name": lambda: tiny_run(name=deep),
        }.items():
            with self.subTest(part=part), self.assertRaises(RecordError):
                build()
        if not getattr(sys, "get_int_max_str_digits", lambda: 0)():
            self.skipTest("this Python writes a number of any length")
        huge = 10**5000
        for part, build in {
            "stage name": lambda: Stage(huge, OK, {}),
            "stage status": lambda: Stage(RETRIEVE, huge, {}),
            "stage attributes": lambda: Stage(RETRIEVE, OK, huge),
            "attribute name": lambda: Stage(RETRIEVE, OK, {huge: 1}),
            "query id": lambda: Output(huge, OK, ("d1",)),
            "output status": lambda: Output("q1", huge, ("d1",)),
            "result": lambda: Output("q1", OK, (huge,)),
            "run name": lambda: tiny_run(name=huge),
            "artifact": lambda: tiny_run(index=huge),
            "name inside an artifact": lambda: tiny_run(ranking={huge: 1}),
        }.items():
            with self.subTest(part=part), self.assertRaises(RecordError):
                build()

    def test_a_number_that_python_cannot_write_raises_a_record_error(self):
        # Python refuses to write a number of more than 4,300 digits, and it
        # raises a plain ValueError. Stage raises a RecordError in its place.
        if not getattr(sys, "get_int_max_str_digits", lambda: 0)():
            self.skipTest("this Python writes a number of any length")
        marker = {
            "truncated": True,
            "size_bytes": 10**5000,
            "max_bytes": 0,
            "sha256": "0" * 64,
        }
        for attributes in ({IDS: marker}, {ELAPSED_MS: 10**5000}):
            with (
                self.subTest(attributes=list(attributes)),
                self.assertRaisesRegex(RecordError, "^retrieve: the value of "),
            ):
                Stage(RETRIEVE, OK, attributes)

    def test_an_error_for_two_wrong_values_names_the_first_that_the_stage_gives(self):
        with self.assertRaisesRegex(RecordError, "^rank: the value of scores does not"):
            Stage(RANK, OK, {SCORES: "high", IDS: "d1", REQUEST_ID: 7})
        with self.assertRaisesRegex(RecordError, "^rank: the value of ids does not"):
            Stage(RANK, OK, {IDS: "d1", SCORES: "high", REQUEST_ID: 7})
        with self.assertRaisesRegex(RecordError, "^rank: the value of request_id"):
            Stage(RANK, OK, {REQUEST_ID: 7, IDS: "d1", SCORES: "high"})


class TraceChecksTest(unittest.TestCase):
    def setUp(self):
        self.output = traced(OUTPUTS[0])
        self.retrieve, self.rank, self.cut = self.output.trace

    def refused(self, problem, **changes):
        with self.assertRaisesRegex(RecordError, problem):
            replace(self.output, **changes)

    def test_an_output_needs_no_trace(self):
        self.assertEqual(OUTPUTS[0].trace, ())
        self.assertEqual(Output("q1", TIMEOUT, ()).trace, ())

    def test_a_trace_of_every_stage_that_ends_in_the_results_is_accepted(self):
        trace = (
            Stage(RETRIEVE, OK, {IDS: ["d8", "d1", "d9", "d6"]}),
            Stage(RANK, OK, {IDS: ["d1", "d8", "d9", "d6"], SCORES: [4, 3, 2, 1]}),
            Stage(CUT, OK, {IDS: ["d1", "d8"], ELAPSED_MS: 0.5}),
        )
        output = Output("q1", OK, ("d1", "d8"), trace)
        self.assertEqual(output.trace, trace)

    def test_stages_follow_the_contract_order_from_the_first_stage(self):
        for trace in (
            (self.rank, self.retrieve, self.cut),
            (self.retrieve, self.retrieve, self.rank, self.cut),
            (self.rank, self.cut),
            (self.retrieve, self.cut),
            (self.retrieve, self.rank, self.cut, self.cut),
        ):
            with self.subTest(names=[s.name for s in trace]):
                self.refused("stage order retrieve, rank, cut", trace=trace)

    def test_only_the_last_stage_may_fail(self):
        failed = replace(self.retrieve, status=TIMEOUT)
        self.refused("only the last stage", trace=(failed, self.rank, self.cut))
        self.refused(
            "only the last stage",
            status=TIMEOUT,
            results=(),
            trace=(failed, replace(self.rank, status=TIMEOUT)),
        )

    def test_a_trace_ends_with_the_status_of_the_output(self):
        failed = replace(self.cut, status=TIMEOUT)
        self.refused("ends with timeout", trace=(self.retrieve, self.rank, failed))
        self.refused("ends with ok", status=TIMEOUT, results=())
        self.refused("ends with ok", status=TIMEOUT, results=(), trace=(self.retrieve,))

    def test_a_completed_query_has_every_stage(self):
        self.refused("every stage", trace=(self.retrieve, self.rank))
        self.refused("every stage", trace=(self.retrieve,))

    def test_the_last_stage_returns_the_results(self):
        for ids in (["d1", "d8"], ["d8", "d1", "d9"], ["d1", "d8", "d9", "d6"], []):
            with self.subTest(ids=ids):
                cut = replace(self.cut, attributes={**self.cut.attributes, IDS: ids})
                self.refused(
                    "ids of the cut stage are not the results",
                    trace=(self.retrieve, self.rank, cut),
                )
        without_ids = replace(self.cut, attributes={ELAPSED_MS: 5})
        self.refused("not the results", trace=(self.retrieve, self.rank, without_ids))

    def test_a_trace_recorded_for_another_query_is_refused(self):
        self.refused("not the results", trace=traced(OUTPUTS[1]).trace)

    def test_a_query_may_time_out_at_any_stage(self):
        ok = {name: Stage(name, OK, {IDS: ["d1"]}) for name in STAGES}
        failed = {name: Stage(name, TIMEOUT, {ELAPSED_MS: 500}) for name in STAGES}
        for trace in (
            (failed[RETRIEVE],),
            (ok[RETRIEVE], failed[RANK]),
            (ok[RETRIEVE], ok[RANK], failed[CUT]),
        ):
            with self.subTest(stage=trace[-1].name):
                self.assertEqual(Output("q1", TIMEOUT, (), trace).trace, trace)

    def test_a_trace_problem_names_the_query(self):
        with self.assertRaisesRegex(RecordError, "^q1: "):
            replace(self.output, trace=(self.retrieve, self.rank))

    def test_a_trace_is_a_tuple_of_stages(self):
        for trace in (list(self.output.trace), ({"name": RETRIEVE},), "retrieve", None):
            with self.subTest(trace=trace), self.assertRaises(RecordError):
                replace(self.output, trace=trace)


class NormalizeTest(unittest.TestCase):
    def setUp(self):
        self.run_ = traced_run()

    def test_a_rerun_with_new_request_ids_and_timings_has_the_same_outputs_digest(
        self,
    ):
        rerun = traced_run(request="run-b", elapsed=9)
        self.assertNotEqual(rerun.outputs, self.run_.outputs)
        self.assertEqual(rerun.manifest.outputs, self.run_.manifest.outputs)
        self.assertNotEqual(rerun.manifest.rows, self.run_.manifest.rows)
        self.assertTrue(compare(self.run_, rerun, []).comparable)

    def test_normalize_keeps_status_results_and_the_compared_attributes(self):
        normal = normalize(self.run_.outputs[0])
        self.assertEqual(set(normal), {"status", "results", "trace"})
        self.assertEqual(
            (normal["status"], normal["results"]), (OK, ["d1", "d8", "d9"])
        )
        self.assertEqual([s["name"] for s in normal["trace"]], list(STAGES))
        for normal_stage in normal["trace"]:
            self.assertEqual(set(normal_stage), {"name", "status", "attributes"})
            self.assertEqual(normal_stage["status"], OK)
            self.assertEqual(set(normal_stage["attributes"]), {IDS, SCORES})

    def test_normalize_gives_each_compared_value_as_its_digest(self):
        cut = normalize(self.run_.outputs[0])["trace"][2]
        self.assertEqual(
            cut["attributes"],
            {IDS: digest(["d1", "d8", "d9"]), SCORES: digest([0.9, 0.8, 0.7])},
        )

    def test_an_output_without_a_trace_normalizes_to_an_empty_trace(self):
        self.assertEqual(
            normalize(Output("q1", TIMEOUT, ())),
            {"status": TIMEOUT, "results": [], "trace": []},
        )

    def test_a_change_to_any_compared_value_changes_the_outputs_digest(self):
        changes = {
            "retrieve ids": (0, IDS, ["d1", "d5", "d7", "d8", "d9"]),
            "retrieve scores": (0, SCORES, [0.9, 0.8, 0.7, 0.6, 0.4]),
            "rank ids": (1, IDS, ["d8", "d1", "d9", "d6", "d7"]),
            "rank scores": (1, SCORES, [0.9, 0.8, 0.7, 0.6, 0.4]),
            "cut scores": (2, SCORES, [0.9, 0.8, 0.6]),
        }
        for label, (position, name, value) in changes.items():
            with self.subTest(change=label):
                changed = with_attribute(self.run_, 0, position, name, value)
                self.assertNotEqual(
                    changed.manifest.outputs, self.run_.manifest.outputs
                )
                self.assertFalse(compare(self.run_, changed, []).comparable)

    def test_a_compared_value_that_is_missing_changes_the_outputs_digest(self):
        attributes = {ELAPSED_MS: 5, REQUEST_ID: "run-a"}
        changed = with_stage(self.run_, 0, 0, attributes=attributes)
        self.assertNotEqual(changed.manifest.outputs, self.run_.manifest.outputs)

    def test_a_change_to_an_attribute_that_is_not_compared_changes_only_the_rows_digest(
        self,
    ):
        for name, value in ((ELAPSED_MS, 6), (REQUEST_ID, "run-b")):
            with self.subTest(attribute=name):
                changed = with_attribute(self.run_, 0, 1, name, value)
                self.assertEqual(changed.manifest.outputs, self.run_.manifest.outputs)
                self.assertNotEqual(changed.manifest.rows, self.run_.manifest.rows)
                self.assertTrue(compare(self.run_, changed, []).comparable)

    def test_a_change_in_scores_that_keeps_the_order_of_the_ids_is_detected(self):
        # Scores look noisy, so they are the attribute that someone would
        # want to leave out. This change is visible in no other attribute.
        regressed = with_attribute(self.run_, 0, 1, SCORES, [0.9, 0.8, 0.7, 0.6, 0.1])
        self.assertEqual(
            regressed.outputs[0].trace[1].attributes[IDS],
            self.run_.outputs[0].trace[1].attributes[IDS],
        )
        self.assertEqual(regressed.outputs[0].results, self.run_.outputs[0].results)
        self.assertFalse(compare(self.run_, regressed, []).comparable)
        self.assertEqual(
            stage_diff(self.run_, regressed).diverged, {"q1": Divergence(RANK, (5, 5))}
        )

    def test_row_order_does_not_change_the_outputs_digest(self):
        reordered = replace(self.run_, outputs=self.run_.outputs[::-1])
        self.assertEqual(reordered.manifest.outputs, self.run_.manifest.outputs)
        self.assertNotEqual(reordered.manifest.rows, self.run_.manifest.rows)
        self.assertTrue(compare(self.run_, reordered, []).comparable)

    def test_a_trace_is_part_of_the_output(self):
        # The results are the same. One run recorded how it got them and the
        # other did not, so a rerun check cannot call the outputs identical.
        untraced = tiny_run()
        self.assertEqual(
            [output.results for output in untraced.outputs],
            [output.results for output in self.run_.outputs],
        )
        self.assertNotEqual(untraced.manifest.outputs, self.run_.manifest.outputs)
        self.assertFalse(compare(untraced, self.run_, []).comparable)


class StageDiffTest(unittest.TestCase):
    def setUp(self):
        self.base = traced_run("base")
        self.rerun = traced_run("rerun", request="run-b", elapsed=9)

    def stage_(self, name, ids, scores=None):
        return stage(name, ids, scores, request="run-b", elapsed=9)

    def test_a_rerun_that_reproduces_every_stage_has_no_divergence(self):
        diff = stage_diff(self.base, self.rerun)
        self.assertEqual(diff.identical, ("q1", "q2", "q3"))
        self.assertEqual((diff.diverged, diff.untraced, diff.unpaired), ({}, (), ()))
        self.assertTrue(compare(self.base, self.rerun, []).outputs_identical)

    def test_the_first_stage_that_differs_is_named_for_each_query(self):
        # q1 gets another candidate at retrieve, and its rank stage differs too.
        # q2 is reordered at rank. q3 has the same ranking and another cut.
        q1, q2, q3 = self.rerun.outputs
        candidate = replace(
            self.rerun,
            outputs=(
                replace(
                    q1,
                    trace=(
                        self.stage_(RETRIEVE, ["d1", "d5", "d7", "d8", "d9"]),
                        self.stage_(RANK, ["d1", "d8", "d9", "d5", "d7"]),
                        q1.trace[2],
                    ),
                ),
                replace(
                    q2,
                    results=("d2", "d8", "d9"),
                    trace=(
                        q2.trace[0],
                        self.stage_(RANK, ["d2", "d8", "d9", "d6", "d7"]),
                        self.stage_(CUT, ["d2", "d8", "d9"]),
                    ),
                ),
                replace(
                    q3,
                    results=("d8", "d9", "d6"),
                    trace=(*q3.trace[:2], self.stage_(CUT, ["d8", "d9", "d6"])),
                ),
            ),
        )
        diff = stage_diff(self.base, candidate)
        self.assertEqual(
            diff.diverged,
            {
                "q1": Divergence(RETRIEVE, (4, 6)),
                "q2": Divergence(RANK, (5, 5)),
                "q3": Divergence(CUT, (2, 4)),
            },
        )
        self.assertEqual(diff.identical, ())
        self.assertFalse(compare(self.base, candidate, []).outputs_identical)

    def test_a_change_in_scores_alone_is_a_divergence(self):
        candidate = with_attribute(self.rerun, 1, 1, SCORES, [0.9, 0.8, 0.7, 0.6, 0.4])
        diff = stage_diff(self.base, candidate)
        self.assertEqual(diff.diverged, {"q2": Divergence(RANK, (5, 5))})
        self.assertEqual(diff.identical, ("q1", "q3"))

    def test_a_timeout_diverges_at_the_stage_that_failed_with_an_unknown_overlap(self):
        for position, name in enumerate(STAGES):
            with self.subTest(stage=name):
                candidate = timed_out_at(self.rerun, 2, position, request="run-b")
                diff = stage_diff(self.base, candidate)
                self.assertEqual(diff.diverged, {"q3": Divergence(name, None)})
                self.assertEqual(diff.identical, ("q1", "q2"))
                reverse = stage_diff(candidate, self.base)
                self.assertEqual(reverse.diverged, {"q3": Divergence(name, None)})

    def test_two_runs_that_fail_at_the_same_stage_do_not_diverge(self):
        baseline = timed_out_at(self.base, 2, 1)
        candidate = timed_out_at(self.rerun, 2, 1, request="run-b")
        self.assertEqual(stage_diff(baseline, candidate).identical, ("q1", "q2", "q3"))

    def test_two_runs_that_fail_at_different_stages_diverge_at_the_earlier_one(self):
        baseline = timed_out_at(self.base, 2, 2)
        candidate = timed_out_at(self.rerun, 2, 1, request="run-b")
        for before, after in ((baseline, candidate), (candidate, baseline)):
            diff = stage_diff(before, after)
            self.assertEqual(diff.diverged, {"q3": Divergence(RANK, None)})

    def test_a_query_without_a_trace_is_untraced_not_identical(self):
        # The results are equal in all three cases. Without a trace in both
        # runs the diff has nothing to compare, and it says so.
        untraced = tiny_run()
        for baseline, candidate in (
            (self.base, untraced),
            (untraced, self.base),
            (untraced, untraced),
        ):
            diff = stage_diff(baseline, candidate)
            self.assertEqual(diff.untraced, ("q1", "q2", "q3"))
            self.assertEqual((diff.identical, diff.diverged), ((), {}))
        partly = with_output(self.rerun, 1, trace=())
        diff = stage_diff(self.base, partly)
        self.assertEqual((diff.identical, diff.untraced), (("q1", "q3"), ("q2",)))

    def test_queries_are_matched_by_id_not_by_position(self):
        reordered = replace(self.rerun, outputs=self.rerun.outputs[::-1])
        diff = stage_diff(self.base, reordered)
        self.assertEqual(diff.identical, ("q1", "q2", "q3"))
        self.assertEqual(diff.diverged, {})

    def test_a_query_that_only_one_run_has_is_unpaired(self):
        q1, q2, q3 = self.rerun.outputs
        other = tiny_run(
            labels={"q1": ["d1"], "q2": ["d2"], "q4": ["d3"], "q0": ["d3"]},
            outputs=(replace(q3, query_id="q4"), q2, q1, replace(q3, query_id="q0")),
        )
        diff = stage_diff(self.base, other)
        self.assertEqual(diff.identical, ("q1", "q2"))
        self.assertEqual(diff.unpaired, ("q3", "q4", "q0"))
        self.assertEqual((diff.diverged, diff.untraced), ({}, ()))

    def test_a_stage_that_failed_has_an_unknown_overlap_whatever_it_recorded(self):
        # Both runs record the same ids at rank, and one of them times out.
        q3 = self.rerun.outputs[2]
        ranked = q3.trace[1].attributes
        for recorded in (ranked, {**ranked, IDS: []}, {ELAPSED_MS: 500}):
            with self.subTest(recorded=sorted(recorded)):
                failed = Stage(RANK, TIMEOUT, recorded)
                candidate = with_output(
                    self.rerun,
                    2,
                    status=TIMEOUT,
                    results=(),
                    trace=(q3.trace[0], failed),
                )
                for before, after in ((self.base, candidate), (candidate, self.base)):
                    diff = stage_diff(before, after)
                    self.assertEqual(diff.diverged, {"q3": Divergence(RANK, None)})

    def test_two_stages_that_returned_no_ids_share_zero_of_zero(self):
        baseline = with_stage(self.base, 0, 0, attributes={IDS: [], SCORES: []})
        candidate = with_stage(self.rerun, 0, 0, attributes={IDS: [], SCORES: [0.5]})
        diff = stage_diff(baseline, candidate)
        self.assertEqual(diff.diverged, {"q1": Divergence(RETRIEVE, (0, 0))})

    def test_an_overlap_needs_the_ids_of_both_runs(self):
        without_ids = with_stage(self.rerun, 0, 0, attributes={SCORES: [0.1]})
        for baseline, candidate in ((self.base, without_ids), (without_ids, self.base)):
            diff = stage_diff(baseline, candidate)
            self.assertEqual(diff.diverged, {"q1": Divergence(RETRIEVE, None)})

    def test_an_overlap_counts_each_id_once(self):
        q1 = self.rerun.outputs[0]
        for ids, overlap in (
            (["x1", "x2"], (0, 7)),
            (["d1", "d1", "x1"], (1, 6)),
            (["d9", "d8", "d7", "d6", "d1"], (5, 5)),
        ):
            with self.subTest(ids=ids):
                trace = (self.stage_(RETRIEVE, ids), *q1.trace[1:])
                candidate = with_output(self.rerun, 0, trace=trace)
                diff = stage_diff(self.base, candidate)
                self.assertEqual(diff.diverged, {"q1": Divergence(RETRIEVE, overlap)})
                # The counts are the same with the repeated id in the baseline.
                reverse = stage_diff(candidate, self.base)
                self.assertEqual(
                    reverse.diverged, {"q1": Divergence(RETRIEVE, overlap)}
                )


WIDE = tuple(f"doc-{n:03}" for n in range(40))


def wide_run(name="wide", ids=WIDE, request="run-a"):
    """One query whose stages each return the same ids. The default 40 ids
    take 401 bytes as JSON text, and their 40 scores take 201 bytes."""
    scores = [0.25] * len(ids)
    trace = tuple(
        stage(stage_name, ids, scores, request=request) for stage_name in STAGES
    )
    return Run(
        name=name,
        system={"ranking": "r1"},
        scoring={"labels": {"q1": [WIDE[0]]}, "evaluator": {"metric": "hit", "k": 1}},
        outputs=(Output("q1", OK, tuple(ids), trace),),
    )


class CapTest(unittest.TestCase):
    def setUp(self):
        self.run_ = wide_run()
        self.capped = cap(self.run_, 256)

    def value(self, run, name=IDS, position=0):
        return run.outputs[0].trace[position].attributes[name]

    def test_a_value_over_the_limit_is_replaced_by_a_marker_with_its_size_and_digest(
        self,
    ):
        marker = {
            "truncated": True,
            "size_bytes": 401,
            "max_bytes": 256,
            "sha256": digest(list(WIDE)),
        }
        for position in range(len(STAGES)):
            self.assertEqual(self.value(self.capped, IDS, position), marker)

    def test_a_value_within_the_limit_is_kept(self):
        self.assertEqual(self.value(self.capped, SCORES), [0.25] * 40)
        self.assertEqual(self.value(self.capped, ELAPSED_MS), 5)
        self.assertEqual(self.value(self.capped, REQUEST_ID), "run-a")

    def test_only_trace_values_are_capped(self):
        self.assertEqual(self.capped.outputs[0].results, WIDE)
        self.assertEqual(self.capped.system, self.run_.system)
        self.assertEqual(self.capped.scoring, self.run_.scoring)

    def test_a_value_exactly_at_the_limit_is_kept_and_one_byte_over_is_replaced(self):
        self.assertEqual(self.value(cap(self.run_, 401)), list(WIDE))
        self.assertEqual(self.value(cap(self.run_, 400))["size_bytes"], 401)
        self.assertEqual(self.value(cap(self.run_, 201), SCORES), [0.25] * 40)
        self.assertEqual(self.value(cap(self.run_, 200), SCORES)["size_bytes"], 201)

    def test_size_is_the_length_of_the_json_text_that_the_digest_hashes(self):
        # Each text has 30 characters. JSON escapes every one of them, so the
        # value takes 184 bytes. The second text cannot be encoded as UTF-8.
        for text in ("\u00e9" * 30, "\ud800" * 30):
            with self.subTest(text=ascii(text)):
                run = wide_run(ids=(text,))
                self.assertEqual(self.value(cap(run, 184)), [text])
                marker = self.value(cap(run, 183))
                self.assertEqual(
                    (marker["size_bytes"], marker["sha256"]), (184, digest([text]))
                )

    def test_a_value_no_larger_than_its_marker_is_kept_under_any_limit(self):
        small = traced_run()
        self.assertIs(cap(small, 0), small)
        # One id of 122 characters takes 126 bytes as JSON text, and its
        # marker takes 125. One character less, and the marker saves nothing.
        larger = wide_run(ids=("x" * 122,))
        marker = self.value(cap(larger, 0))
        self.assertEqual(marker["size_bytes"], 126)
        self.assertEqual(len(json.dumps(marker, separators=(",", ":"))), 125)
        exact = wide_run(ids=("x" * 121,))
        self.assertIs(cap(exact, 0), exact)

    def test_a_run_with_nothing_to_replace_is_returned_as_it_is(self):
        self.assertIs(cap(self.run_, 401), self.run_)
        untraced = tiny_run()
        self.assertIs(cap(untraced, 0), untraced)

    def test_capping_returns_a_copy_and_leaves_the_run_unchanged(self):
        self.assertIsNot(self.capped, self.run_)
        self.assertEqual(self.value(self.run_), list(WIDE))
        self.assertEqual(self.run_, wide_run())

    def test_capping_keeps_the_outputs_digest_and_changes_the_rows_digest(self):
        self.assertEqual(self.capped.manifest.outputs, self.run_.manifest.outputs)
        self.assertNotEqual(self.capped.manifest.rows, self.run_.manifest.rows)
        self.assertEqual(
            normalize(self.capped.outputs[0]), normalize(self.run_.outputs[0])
        )
        self.assertTrue(compare(self.run_, self.capped, []).comparable)

    def test_a_capped_run_is_saved_and_loaded_like_any_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capped.json"
            save(self.capped, path)
            self.assertEqual(load(path), self.capped)
            bundle = json.loads(path.read_text())
            bundle["outputs"][0]["trace"][0]["attributes"][IDS]["size_bytes"] = 402
            with self.assertRaisesRegex(RecordError, "manifest: outputs$"):
                parse(bundle)

    def test_capping_again_leaves_a_marker_as_it_is(self):
        self.assertIs(cap(self.capped, 256), self.capped)
        again = cap(self.capped, 0)
        self.assertEqual(self.value(again), self.value(self.capped))
        self.assertEqual(self.value(again, SCORES)["max_bytes"], 0)

    def test_a_capped_last_stage_must_still_return_the_results(self):
        output = self.capped.outputs[0]
        self.assertEqual(output.trace[2].attributes[IDS]["size_bytes"], 401)
        with self.assertRaisesRegex(RecordError, "not the results"):
            replace(output, results=WIDE[::-1])

    def test_a_capped_stage_still_shows_whether_two_runs_differ(self):
        same = wide_run("same", request="run-b")
        other = wide_run("other", ids=WIDE[::-1], request="run-b")
        for capped in (self.capped, cap(self.run_, 0)):
            for candidate in (same, cap(same, 256)):
                self.assertEqual(stage_diff(capped, candidate).identical, ("q1",))
            for candidate in (other, cap(other, 256)):
                diff = stage_diff(capped, candidate)
                self.assertEqual(diff.diverged, {"q1": Divergence(RETRIEVE, None)})
                self.assertFalse(compare(capped, candidate, []).comparable)

    def test_a_marker_is_read_as_unknown_not_as_an_empty_list(self):
        # Both runs return the same 40 ids, in opposite orders. Read as an
        # empty list, a marker would turn 40 shared ids of 40 into 0 of 40.
        other = wide_run("other", ids=WIDE[::-1], request="run-b")
        full = stage_diff(self.run_, other).diverged["q1"]
        self.assertEqual(full, Divergence(RETRIEVE, (40, 40)))
        for baseline, candidate in ((self.run_, cap(other, 256)), (self.capped, other)):
            divergence = stage_diff(baseline, candidate).diverged["q1"]
            self.assertEqual(divergence.stage, RETRIEVE)
            self.assertIsNone(divergence.id_overlap)

    def test_a_malformed_marker_is_refused(self):
        marker = self.value(self.capped)
        for change in (
            {"truncated": False},
            {"truncated": 1},
            {"size_bytes": 256},
            {"size_bytes": "401"},
            {"size_bytes": True},
            {"max_bytes": False},
            {"max_bytes": True},
            {"max_bytes": -1},
            {"max_bytes": 1.5},
            {"sha256": "abc"},
            {"sha256": marker["sha256"].upper()},
            {"sha256": marker["sha256"] + "0"},
            {"sha256": "g" * 64},
            {"size_bytes": 1, "max_bytes": 0},
            {"size_bytes": 125, "max_bytes": 0},
            {"sha256": None},
            {"extra": 1},
        ):
            with self.subTest(change=change), self.assertRaises(RecordError):
                Stage(RETRIEVE, OK, {IDS: {**marker, **change}})
        for name in marker:
            with self.subTest(missing=name), self.assertRaises(RecordError):
                Stage(
                    RETRIEVE, OK, {IDS: {k: v for k, v in marker.items() if k != name}}
                )

    def test_the_limit_is_a_whole_number_of_bytes_zero_or_more(self):
        for max_bytes in (-1, 1.5, "256", None, True):
            with self.subTest(max_bytes=max_bytes):
                with self.assertRaises(ValueError) as refused:
                    cap(self.run_, max_bytes)
                # The limit is wrong, not the run.
                self.assertNotIsInstance(refused.exception, RecordError)
        self.assertEqual(self.value(cap(self.run_, 0))["max_bytes"], 0)


class ModuleBoundaryTest(unittest.TestCase):
    SOURCE = (ROOT / "examples" / "repro_eval.py").read_text()

    def test_a_record_cannot_be_reassigned_after_it_passes_its_checks(self):
        run = timed_out_at(traced_run(), 2, 1)
        records = {
            "Stage": (run.outputs[0].trace[0], "name", CUT),
            "Output": (run.outputs[0], "results", ("d9",)),
            "Run": (run, "outputs", ()),
            "Manifest": (run.manifest, "outputs", digest("other")),
            "Verdict": (compare(run, run, []), "comparable", False),
            "Summary": (summarize(run), "hits", 3),
            "StageDiff": (stage_diff(run, run), "diverged", {}),
            "Divergence": (Divergence(RANK, None), "stage", CUT),
            "Attribute": (ATTRIBUTES[SCORES], "compared", False),
        }
        for name, (record, field, value) in records.items():
            with self.subTest(record=name), self.assertRaises(AttributeError):
                setattr(record, field, value)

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

    def test_an_artifact_that_holds_itself_twice_is_refused_at_once(self):
        # Without a bound, each level of such a value is twice as large as
        # the level before it. The check runs in another process with a
        # memory limit, so that a regression fails this test and nothing else.
        code = (
            "import repro_eval\n"
            "try:\n"
            "    import resource\n"
            "    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))\n"
            "except (ImportError, OSError, ValueError):\n"
            "    pass\n"
            "a_list, a_dict, config = [], {}, {'stages': []}\n"
            "a_list.extend([a_list, a_list])\n"
            "a_dict.update(x=a_dict, y=a_dict)\n"
            "config['stages'].extend({'parent': config} for _ in range(8))\n"
            "scoring = {'labels': {'q1': ['d1']}, 'evaluator': {'metric': 'hit', 'k': 1}}\n"
            "outputs = (repro_eval.Output('q1', repro_eval.OK, ('d1',)),)\n"
            "for value in (a_list, a_dict, config):\n"
            "    try:\n"
            "        repro_eval.Run('twice', {'index': value}, scoring, outputs)\n"
            "    except repro_eval.RecordError as error:\n"
            "        print(error)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=ROOT / "examples",
            check=False,
            timeout=60,
        )
        refused = "twice: artifact nests lists or dicts more than 64 deep: index\n"
        self.assertEqual((result.stdout, result.stderr), (refused * 3, ""))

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
