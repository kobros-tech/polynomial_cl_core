# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Schema 2.0 and the core-side bundle validator, on synthetic bundles only.

Group names (T1 to T21, P1 to P6) follow the C6a contract. Every negative test builds a valid
bundle, changes one thing and asserts that the validator names that defect; no test runs an
experiment.
"""

import ast
import copy
import importlib
import json
import os
from pathlib import Path

import pytest
from bundle_support import (
    CORE_SHA,
    HEX64,
    MATRIX,
    dump,
    edit_manifest,
    make_bundle,
    valid_manifest,
    write_checksums,
    write_raw,
)

from polynomial_cl import artifacts
from polynomial_cl.artifacts import BundleError, check_bundle, schema, validate_bundle
from polynomial_cl.continual import degree_rates

ARTIFACTS = Path(artifacts.__file__).parent


@pytest.fixture
def bundle(tmp_path):
    return make_bundle(tmp_path)


def assert_problem(problems, *needles):
    """Some problem mentions every needle."""
    assert any(all(n in p for n in needles) for p in problems), (needles, problems)


def assert_valid(root, **options):
    assert validate_bundle(root, **options) == []


def defect(root, change, *needles, runs_too=False):
    """Apply ``change`` to the manifest and expect a problem naming ``needles``."""
    edit_manifest(root, change, runs_too=runs_too)
    problems = validate_bundle(root)
    assert problems, "the defect was not detected"
    assert_problem(problems, *needles)


# ------------------------------------------------------------------ P1 to P6: valid bundles


@pytest.mark.parametrize("method", ["ordinary", "relaxed"])
def test_p1_p2_valid_bundles_pass(tmp_path, method):
    root = make_bundle(tmp_path, method=method, run_id=0)
    assert_valid(root)
    check_bundle(root)  # does not raise


@pytest.mark.parametrize("beta", [0, 0.5, 1])
def test_p2_relaxed_with_boundary_beta_and_zero_tolerance(tmp_path, beta):
    manifest = valid_manifest("relaxed")
    manifest["method"].update(beta=beta, tol=0)
    assert_valid(make_bundle(tmp_path, manifest))


def test_p3_all_ones_control_is_accepted_and_processed_normally(tmp_path):
    for method in schema.METHODS:
        root = make_bundle(tmp_path / method, method=method, control=(1, 1, 1, 1))
        assert_valid(root)


def test_p3_all_ones_control_is_not_exempt_from_any_rule(tmp_path):
    """The same defect gives the same problems with an all-ones and with another control."""

    def break_matrix(manifest):
        manifest["runs"][0]["accuracy_matrix"][2][0] = 1.5

    found = []
    for name, control in (("ones", (1, 1, 1, 1)), ("other", (1, 0.5, 1, 0.25))):
        root = make_bundle(tmp_path / name, control=control)
        edit_manifest(root, break_matrix, runs_too=True)
        found.append(validate_bundle(root))
    assert found[0] == found[1] != []


def test_p4_all_zeros_control_is_accepted(tmp_path):
    assert_valid(make_bundle(tmp_path, control=(0, 0, 0, 0)))


@pytest.mark.parametrize("logs", [None, {}, {"a.log": "x\n", "sub/b.log": "y\n"}])
def test_p5_logs_absent_empty_or_present(tmp_path, logs):
    root = make_bundle(tmp_path, logs=logs)
    if logs == {}:
        (root / schema.LOGS_DIR).mkdir()
    assert_valid(root)


def test_p6_key_sets_are_exactly_the_recovered_example():
    assert schema.MANIFEST_KEYS == (
        "schema_version",
        "api_generation",
        "core_sha",
        "stable_sha",
        "workflow",
        "dataset",
        "protocol",
        "seeds",
        "method",
        "replay",
        "training",
        "environment",
        "runs",
    )
    assert schema.WORKFLOW_KEYS == ("run_id", "run_attempt", "url", "workflow_path")
    assert schema.DATASET_KEYS == ("id", "sha256", "projection_seed")
    assert schema.PROTOCOL_KEYS == ("id", "version", "fingerprint")
    assert schema.SEEDS_KEYS == ("selection", "test")
    assert schema.METHOD_KEYS == (
        "name",
        "beta",
        "tol",
        "n_ref_per_class",
        "base_rates",
        "degree_control",
    )
    assert schema.REPLAY_KEYS == ("memory_per_class", "sampling")
    assert schema.TRAINING_KEYS == ("epochs", "batch_size")
    assert schema.ENVIRONMENT_KEYS == ("python", "numpy", "platform", "blas_threads")
    assert schema.RUN_KEYS == (
        "seed",
        "role",
        "accuracy_matrix",
        "spectral_bound",
        "time_s",
    )
    manifest = valid_manifest()
    assert tuple(manifest) == schema.MANIFEST_KEYS
    assert tuple(manifest["runs"][0]) == schema.RUN_KEYS


# ------------------------------------------------------------------ T1: missing files


@pytest.mark.parametrize("name", [schema.MANIFEST_FILE, schema.CHECKSUM_FILE])
def test_t1_missing_required_file(bundle, name):
    (bundle / name).unlink()
    assert_problem(validate_bundle(bundle), name, "missing")


def test_t1_missing_runs_directory(bundle):
    for file in (bundle / schema.RUNS_DIR).iterdir():
        file.unlink()
    (bundle / schema.RUNS_DIR).rmdir()
    write_checksums(bundle)
    assert_problem(validate_bundle(bundle), "runs/", "missing")


def test_t1_listed_run_has_no_file(bundle):
    (bundle / schema.RUNS_DIR / "test-3.json").unlink()
    write_checksums(bundle)
    assert_problem(validate_bundle(bundle), "runs/test-3.json", "missing")


def test_t1_path_is_not_a_directory(tmp_path):
    (tmp_path / "file").write_text("x")
    assert_problem(validate_bundle(tmp_path / "file"), "not a bundle directory")
    assert_problem(validate_bundle(tmp_path / "absent"), "not a bundle directory")


# ------------------------------------------------------------------ T2: layout, directory name


def test_t2_unexpected_top_level_entry(bundle):
    (bundle / "notes.txt").write_text("x")
    write_checksums(bundle)
    assert_problem(validate_bundle(bundle), "notes.txt", "unexpected entry")


def test_t2_unexpected_entry_inside_runs(bundle):
    (bundle / schema.RUNS_DIR / "notes.txt").write_text("x")
    write_checksums(bundle)
    assert_problem(validate_bundle(bundle), "runs/notes.txt")


def test_t2_symlinks_are_rejected(tmp_path):
    root = make_bundle(tmp_path, logs={"a.log": "x"})
    os.symlink(root / schema.MANIFEST_FILE, root / schema.LOGS_DIR / "link.log")
    assert_problem(validate_bundle(root), "logs/link.log", "not a regular file")
    link = tmp_path / "linked"
    os.symlink(root, link)
    assert_problem(validate_bundle(link), "not a bundle directory")


def test_t2_directory_name_is_checked_only_on_request(tmp_path):
    root = make_bundle(tmp_path, name="renamed-by-extraction")
    assert_valid(root)  # default: off
    assert_valid(root, check_directory_name=False)
    problems = validate_bundle(root, check_directory_name=True)
    assert_problem(problems, "directory name", schema.directory_name(CORE_SHA, 12345))


def test_t2_correct_directory_name_passes_when_checked(bundle):
    assert bundle.name == f"core-results-{CORE_SHA[:12]}-12345"
    assert_valid(bundle, check_directory_name=True)
    assert_valid(str(bundle) + os.sep, check_directory_name=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update(core_sha="f" * 40),
        lambda m: m["workflow"].update(run_id=99),
    ],
)
def test_t2_directory_name_must_match_core_sha_and_run_id(bundle, change):
    edit_manifest(bundle, change)
    assert_problem(validate_bundle(bundle, check_directory_name=True), "directory name")


# ------------------------------------------------------------------ T3: malformed JSON


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "",
        "[1, 2]",
        '{"schema_version": NaN}',
        '{"schema_version": Infinity}',
        '{"schema_version": -Infinity}',
        '{"schema_version": 1e999}',
        '{"schema_version": "2.0", "schema_version": "2.0"}',
    ],
)
def test_t3_manifest_is_not_strict_json(bundle, text):
    write_raw(bundle, schema.MANIFEST_FILE, text)
    problems = validate_bundle(bundle)
    assert problems
    assert_problem(problems, "manifest")


def test_t3_duplicate_key_in_an_otherwise_valid_manifest(bundle):
    text = (bundle / schema.MANIFEST_FILE).read_text()
    assert '"api_generation": "v2",' in text
    write_raw(
        bundle,
        schema.MANIFEST_FILE,
        text.replace(
            '"api_generation": "v2",',
            '"api_generation": "v2",\n  "api_generation": "v2",',
            1,
        ),
    )
    assert_problem(validate_bundle(bundle), "manifest.json", "duplicate key")


def test_t3_duplicate_key_in_a_nested_object_and_in_a_run_file(bundle):
    text = (bundle / schema.MANIFEST_FILE).read_text()
    nested = text.replace('"epochs": 1,', '"epochs": 1,\n    "epochs": 1,', 1)
    write_raw(bundle, schema.MANIFEST_FILE, nested)
    assert_problem(validate_bundle(bundle), "manifest.json", "duplicate key")
    write_raw(bundle, schema.MANIFEST_FILE, text)
    assert_valid(bundle)
    run = (bundle / "runs/test-2.json").read_text()
    write_raw(
        bundle,
        "runs/test-2.json",
        run.replace('"time_s": 1.5', '"time_s": 1.5, "time_s": 1.5'),
    )
    assert_problem(validate_bundle(bundle), "runs/test-2.json", "duplicate key")


def test_t3_invalid_utf8_manifest(bundle):
    (bundle / schema.MANIFEST_FILE).write_bytes(b'{"a": "\xff"}')
    write_checksums(bundle)
    assert_problem(validate_bundle(bundle), "manifest.json", "not valid JSON")


def test_t3_run_file_is_not_json(bundle):
    write_raw(bundle, "runs/selection-0.json", "{broken")
    assert_problem(validate_bundle(bundle), "runs/selection-0.json", "not valid JSON")


def test_t3_non_finite_literal_in_a_run_file(bundle):
    text = (bundle / "runs/selection-0.json").read_text().replace("1.5", "NaN")
    write_raw(bundle, "runs/selection-0.json", text)
    assert_problem(validate_bundle(bundle), "runs/selection-0.json", "not valid JSON")


# ------------------------------------------------------------------ T4 to T7: schema, generation, keys


@pytest.mark.parametrize("value", ["1.0", "3.0", 2.0, 2, None, "2.0 ", ["2.0"]])
def test_t4_unsupported_schema_version(bundle, value):
    defect(bundle, lambda m: m.update(schema_version=value), "schema_version")


def test_t4_missing_schema_version(bundle):
    defect(bundle, lambda m: m.pop("schema_version"), "schema_version", "missing")


def test_t5_missing_api_generation_is_never_defaulted(bundle):
    defect(bundle, lambda m: m.pop("api_generation"), "api_generation", "missing")


def test_t5_legacy_generation_is_rejected_with_its_own_message(bundle):
    defect(
        bundle,
        lambda m: m.update(api_generation="legacy"),
        "api_generation",
        "legacy-generation",
    )


@pytest.mark.parametrize("value", [None, "v1", "V2", "v2 ", 2, ["v2"], ""])
def test_t5_other_generations_are_rejected(bundle, value):
    defect(bundle, lambda m: m.update(api_generation=value), "api_generation", "'v2'")


@pytest.mark.parametrize("level", ["manifest", "method", "run"])
@pytest.mark.parametrize("key", ["strategy", "strategy_b", "api_generation_legacy"])
def test_t6_obsolete_keys_are_invalid(bundle, level, key):
    def add(manifest):
        target = {
            "manifest": manifest,
            "method": manifest["method"],
            "run": manifest["runs"][0],
        }[level]
        target[key] = "strategy_b"

    defect(bundle, add, f"unexpected key '{key}'", runs_too=True)


GROUPS = [
    "workflow",
    "dataset",
    "protocol",
    "seeds",
    "method",
    "replay",
    "training",
    "environment",
]


@pytest.mark.parametrize("group", [None, *GROUPS])
def test_t7_extra_key_at_every_level(bundle, group):
    def add(manifest):
        (manifest[group] if group else manifest)["extra"] = 1

    defect(bundle, add, "unexpected key 'extra'")


def test_t7_extra_key_in_a_run_entry(bundle):
    defect(
        bundle,
        lambda m: m["runs"][1].update(extra=1),
        "unexpected key 'extra'",
        runs_too=True,
    )


@pytest.mark.parametrize("key", schema.MANIFEST_KEYS)
def test_t7_each_top_level_key_is_required(bundle, key):
    defect(bundle, lambda m: m.pop(key), f"missing key '{key}'")


@pytest.mark.parametrize(
    ("group", "keys"),
    [
        ("workflow", schema.WORKFLOW_KEYS),
        ("dataset", schema.DATASET_KEYS),
        ("protocol", schema.PROTOCOL_KEYS),
        ("seeds", schema.SEEDS_KEYS),
        ("method", schema.METHOD_KEYS),
        ("replay", schema.REPLAY_KEYS),
        ("training", schema.TRAINING_KEYS),
        ("environment", schema.ENVIRONMENT_KEYS),
    ],
)
def test_t7_each_nested_key_is_required(tmp_path, group, keys):
    for key in keys:
        root = make_bundle(tmp_path / f"{group}-{key}")
        defect(
            root,
            lambda m, key=key: m[group].pop(key),
            f"manifest.{group}",
            f"missing key '{key}'",
        )


@pytest.mark.parametrize("key", schema.RUN_KEYS)
def test_t7_each_run_key_is_required(tmp_path, key):
    root = make_bundle(tmp_path)
    defect(root, lambda m: m["runs"][0].pop(key), f"missing key '{key}'", runs_too=True)


@pytest.mark.parametrize("group", [*GROUPS, "runs"])
def test_t7_groups_must_be_objects(bundle, group):
    defect(bundle, lambda m: m.update({group: 5}), f"manifest.{group}")


# ------------------------------------------------------------------ T8 to T10: provenance


@pytest.mark.parametrize("name", ["core_sha", "stable_sha"])
@pytest.mark.parametrize(
    "value",
    [
        "abc123",
        "A" * 40,
        "a" * 41,
        "g" * 40,
        "a" * 39,
        "",
        None,
        12345,
        "a" * 40 + "\n",
    ],
)
def test_t8_sha_format(bundle, name, value):
    defect(
        bundle,
        lambda m: m.update({name: value}),
        f"manifest.{name}",
        "40 lowercase hex",
    )


@pytest.mark.parametrize("run_id", [-1, True, False, 1.0, "7", None, [1]])
def test_t9_run_id_must_be_a_non_boolean_integer_at_least_zero(bundle, run_id):
    defect(bundle, lambda m: m["workflow"].update(run_id=run_id), "workflow.run_id")


@pytest.mark.parametrize("attempt", [0, -1, True, False, 1.0, "1", None])
def test_t9_run_attempt_must_be_a_non_boolean_integer_at_least_one(bundle, attempt):
    defect(
        bundle,
        lambda m: m["workflow"].update(run_attempt=attempt),
        "workflow.run_attempt",
    )


@pytest.mark.parametrize("name", ["url", "workflow_path"])
@pytest.mark.parametrize("value", ["", None, 5, ["x"]])
def test_t9_url_and_path_must_be_non_empty_strings(bundle, name, value):
    defect(bundle, lambda m: m["workflow"].update({name: value}), f"workflow.{name}")


def test_t9_run_id_zero_and_any_non_empty_url_or_path_are_accepted(tmp_path):
    manifest = valid_manifest(run_id=0)
    manifest["workflow"].update(url="x", workflow_path="y")
    assert_valid(make_bundle(tmp_path, manifest), check_directory_name=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(id=""),
        lambda d: d.update(id=None),
        lambda d: d.update(sha256={}),
        lambda d: d.update(sha256=None),
        lambda d: d.update(sha256="ab" * 32),
        lambda d: d.update(sha256={"a": "ab" * 31}),
        lambda d: d.update(sha256={"a": "AB" * 32}),
        lambda d: d.update(sha256={"a": 5}),
        lambda d: d.update(sha256={"": "ab" * 32}),
        lambda d: d.update(projection_seed=-1),
        lambda d: d.update(projection_seed=True),
        lambda d: d.update(projection_seed=1.0),
    ],
)
def test_t10_dataset_group(bundle, change):
    defect(bundle, lambda m: change(m["dataset"]), "manifest.dataset")


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(id=""),
        lambda p: p.update(version=""),
        lambda p: p.update(version=1),
        lambda p: p.update(fingerprint="ab" * 31),
        lambda p: p.update(fingerprint="AB" * 32),
        lambda p: p.update(fingerprint=None),
    ],
)
def test_t10_protocol_group(bundle, change):
    defect(bundle, lambda m: change(m["protocol"]), "manifest.protocol")


# ------------------------------------------------------------------ T11, T12: seeds and runs


@pytest.mark.parametrize(
    ("role", "seeds", "needle"),
    [
        ("selection", [0, 0], "duplicate"),
        ("selection", [], "non-empty list"),
        ("selection", None, "non-empty list"),
        ("selection", [1.0], "integers >= 0"),
        ("selection", [True], "integers >= 0"),
        ("selection", [-1], "integers >= 0"),
        ("selection", ["1"], "integers >= 0"),
        ("test", [2, 2], "duplicate"),
        ("test", [], "non-empty list"),
    ],
)
def test_t11_seed_lists(bundle, role, seeds, needle):
    defect(bundle, lambda m: m["seeds"].update({role: seeds}), f"seeds.{role}", needle)


def test_t11_seed_lists_must_be_disjoint(bundle):
    defect(bundle, lambda m: m["seeds"].update(test=[1, 2]), "seeds", "both lists")


def test_t12_run_seed_outside_its_role_list(bundle):
    defect(
        bundle,
        lambda m: m["runs"][0].update(seed=2),
        "seed 2 is not in seeds.selection",
        runs_too=True,
    )


def test_t12_unknown_role(bundle):
    defect(
        bundle,
        lambda m: m["runs"][0].update(role="holdout"),
        "runs[0].role",
        runs_too=True,
    )


def test_t12_listed_seed_without_a_run(bundle):
    def drop(manifest):
        manifest["runs"].pop()

    defect(bundle, drop, "no run for seeds.test seed 3")


def test_t12_run_for_an_unlisted_seed(bundle):
    def add(manifest):
        manifest["runs"].append({**manifest["runs"][0], "seed": 9})

    defect(bundle, add, "seed 9 is not in seeds.selection", runs_too=True)


def test_t12_duplicate_role_seed_pair(bundle):
    defect(
        bundle, lambda m: m["runs"].append(copy.deepcopy(m["runs"][0])), "duplicate run"
    )


@pytest.mark.parametrize("value", [[], None, "runs", {}])
def test_t12_runs_must_be_a_non_empty_list(bundle, value):
    defect(bundle, lambda m: m.update(runs=value), "manifest.runs")


@pytest.mark.parametrize("seed", [-1, True, 1.0, "0", None])
def test_t12_run_seed_type(bundle, seed):
    defect(
        bundle, lambda m: m["runs"][0].update(seed=seed), "runs[0].seed", runs_too=True
    )


# ------------------------------------------------------------------ T13 to T15: method


@pytest.mark.parametrize("name", ["strategy_b", "Ordinary", "", None, 1, "relaxed "])
def test_t13_unknown_method(bundle, name):
    defect(bundle, lambda m: m["method"].update(name=name), "method.name")


@pytest.mark.parametrize("beta", [-0.1, 1.1, True, False, "0.5", None, [0.5]])
def test_t13_beta(bundle, beta):
    defect(bundle, lambda m: m["method"].update(beta=beta), "method.beta", "[0, 1]")


@pytest.mark.parametrize("tol", [1, 1.0, 1.5, -1e-12, True, "1e-10", None])
def test_t14_tol(bundle, tol):
    defect(bundle, lambda m: m["method"].update(tol=tol), "method.tol", "[0, 1)")


@pytest.mark.parametrize("refs", [0, -1, 1.0, 3.5, True, "3", None])
def test_t14_n_ref_per_class(bundle, refs):
    defect(
        bundle, lambda m: m["method"].update(n_ref_per_class=refs), "n_ref_per_class"
    )


@pytest.mark.parametrize(
    "rates",
    [
        [0.1] * 3,
        [0.1] * 5,
        [0.1, 0.1, 0.1, -0.1],
        [0.1, 0.1, 0.1, float("nan")],
        [0, 0, 0, 0],
        [0.1, 0.1, 0.1, True],
        [0.1, 0.1, 0.1, "0.1"],
        0.1,
        None,
    ],
)
def test_t14_base_rates(tmp_path, rates):
    root = make_bundle(tmp_path)
    # NaN cannot be written as strict JSON; write the text a careless producer would.
    if isinstance(rates, list) and any(isinstance(r, float) and r != r for r in rates):
        text = (root / schema.MANIFEST_FILE).read_text()
        text = text.replace("0.1\n    ]", "NaN\n    ]", 1)
        write_raw(root, schema.MANIFEST_FILE, text)
        assert_problem(validate_bundle(root), "manifest.json", "not valid JSON")
        return
    defect(root, lambda m: m["method"].update(base_rates=rates), "method.base_rates")


@pytest.mark.parametrize(
    "control",
    [
        [1] * 3,
        [1] * 5,
        [1, 1, 1, 1.5],
        [1, 1, 1, -0.5],
        [1, 1, 1, True],
        [1, 1, 1, None],
        [1, 1, 1, "1"],
        1,
        None,
    ],
)
def test_t14_degree_control(bundle, control):
    defect(
        bundle, lambda m: m["method"].update(degree_control=control), "degree_control"
    )


@pytest.mark.parametrize("beta", [0, 0.25, 1])
@pytest.mark.parametrize("tol", [0, 1e-8, 0.5])
@pytest.mark.parametrize("refs", [1, 3, 50])
def test_t15_ordinary_has_numeric_inert_parameters_with_any_valid_value(
    tmp_path, beta, tol, refs
):
    manifest = valid_manifest("ordinary")
    manifest["method"].update(beta=beta, tol=tol, n_ref_per_class=refs)
    assert_valid(make_bundle(tmp_path, manifest))


@pytest.mark.parametrize("method", ["ordinary", "relaxed"])
@pytest.mark.parametrize("name", ["beta", "tol", "n_ref_per_class"])
def test_t15_null_parameters_are_rejected_for_both_methods(tmp_path, method, name):
    root = make_bundle(tmp_path, method=method)
    defect(root, lambda m: m["method"].update({name: None}), f"method.{name}")


@pytest.mark.parametrize(
    ("group", "key", "value"),
    [
        ("replay", "memory_per_class", 0),
        ("replay", "memory_per_class", True),
        ("replay", "memory_per_class", 1.5),
        ("replay", "sampling", ""),
        ("replay", "sampling", 1),
        ("training", "epochs", 0),
        ("training", "epochs", True),
        ("training", "batch_size", -1),
        ("training", "batch_size", "32"),
        ("environment", "python", ""),
        ("environment", "numpy", None),
        ("environment", "platform", 3),
        ("environment", "blas_threads", 0),
        ("environment", "blas_threads", True),
        ("environment", "blas_threads", 1.0),
    ],
)
def test_t15_replay_training_and_environment_values(bundle, group, key, value):
    defect(bundle, lambda m: m[group].update({key: value}), f"manifest.{group}.{key}")


# ------------------------------------------------------------------ T16, T17: accuracy matrix


def broken(matrix_change):
    def change(manifest):
        matrix_change(manifest["runs"][0]["accuracy_matrix"])

    return change


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        None,
        [[0.5]] * 2,
        [[0.9, None], [0.8, 0.9], [0.7, 0.8]],
        [[0.9, None, None], [0.8, 0.85, None], [0.7, 0.75]],
        [[0.9, None, None], [0.8, 0.85], [0.7, 0.75, 0.8]],
        [0.9, 0.8],
        "matrix",
    ],
)
def test_t16_matrix_shape(bundle, matrix):
    defect(
        bundle,
        lambda m: m["runs"][0].update(accuracy_matrix=matrix),
        "accuracy_matrix",
        runs_too=True,
    )


def test_t16_runs_must_agree_on_the_number_of_experiences(bundle):
    def shrink(manifest):
        manifest["runs"][1]["accuracy_matrix"] = [[0.9, None], [0.8, 0.9]]

    defect(bundle, shrink, "disagree on the number of experiences", runs_too=True)


def test_t16_a_single_experience_is_a_valid_matrix(tmp_path):
    manifest = valid_manifest()
    for entry in manifest["runs"]:
        entry["accuracy_matrix"] = [[0.5]]
        entry["spectral_bound"] = [0.0]
    assert_valid(make_bundle(tmp_path, manifest))


@pytest.mark.parametrize(
    ("cell", "value"),
    [
        ((0, 1), 0.5),
        ((0, 1), 0),
        ((1, 2), False),
        ((2, 0), None),
        ((0, 0), None),
        ((2, 2), 1.0001),
        ((2, 2), -0.0001),
        ((1, 0), "0.8"),
        ((1, 1), True),
        ((1, 1), [0.8]),
    ],
)
def test_t17_matrix_values(bundle, cell, value):
    i, j = cell

    def put(matrix):
        matrix[i][j] = value

    defect(bundle, broken(put), f"accuracy_matrix[{i}][{j}]", runs_too=True)


def test_t17_boundaries_zero_and_one_are_valid(tmp_path):
    manifest = valid_manifest()
    manifest["runs"][0]["accuracy_matrix"] = [
        [1, None, None],
        [0, 1.0, None],
        [0.0, 1, 0],
    ]
    assert_valid(make_bundle(tmp_path, manifest))
    assert MATRIX[0][1] is None  # the shared fixture is not modified


# ------------------------------------------------------------------ T18, T19: spectral bound, runtime


@pytest.mark.parametrize("value", [[], [0.0], [0.5, 0.25, 0.0, 1.0, 2.0], [3]])
def test_t18_relaxed_accepts_any_list_of_valid_elements(tmp_path, value):
    manifest = valid_manifest("relaxed")
    for entry in manifest["runs"]:
        entry["spectral_bound"] = value
    assert_valid(make_bundle(tmp_path, manifest))


@pytest.mark.parametrize("value", [[], [0.0, 0.1], 0, "x", {}])
def test_t18_ordinary_must_be_null(tmp_path, value):
    root = make_bundle(tmp_path, method="ordinary")
    defect(
        root,
        lambda m: m["runs"][0].update(spectral_bound=value),
        "spectral_bound",
        "null",
        runs_too=True,
    )


@pytest.mark.parametrize(
    "value",
    [None, 0.5, "x", {}, [None, 0.1], [0.0, True], [0.0, -0.1], [0.0, "1"], [[0.1]]],
)
def test_t18_relaxed_rejects_invalid_values(bundle, value):
    defect(
        bundle,
        lambda m: m["runs"][0].update(spectral_bound=value),
        "spectral_bound",
        runs_too=True,
    )


@pytest.mark.parametrize("value", [-0.001, True, False, "1.5", None, [1.5]])
@pytest.mark.parametrize("method", ["ordinary", "relaxed"])
def test_t19_runtime(tmp_path, method, value):
    root = make_bundle(tmp_path, method=method)
    defect(root, lambda m: m["runs"][0].update(time_s=value), "time_s", runs_too=True)


def test_t19_missing_runtime(bundle):
    defect(
        bundle,
        lambda m: m["runs"][0].pop("time_s"),
        "missing key 'time_s'",
        runs_too=True,
    )


@pytest.mark.parametrize("value", [0, 0.0, 12, 1e-9])
def test_t19_zero_and_positive_runtimes_are_valid(tmp_path, value):
    manifest = valid_manifest()
    manifest["runs"][0]["time_s"] = value
    assert_valid(make_bundle(tmp_path, manifest))


# ------------------------------------------------------------------ T20: run-file consistency


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 99),
        ("role", "test"),
        ("accuracy_matrix", [[0.1, None, None], [0.8, 0.85, None], [0.7, 0.75, 0.8]]),
        ("spectral_bound", [0.0, 0.01, 0.03]),
        ("time_s", 2.5),
        ("time_s", True),
    ],
)
def test_t20_run_file_must_equal_its_manifest_entry(bundle, field, value):
    file = bundle / "runs/selection-0.json"
    record = load_run(file)
    record[field] = value
    write_raw(bundle, "runs/selection-0.json", dump(record))
    assert_problem(validate_bundle(bundle), "runs/selection-0.json")


def load_run(file):
    return json.loads(file.read_text(encoding="utf-8"))


def test_t20_integer_and_float_copies_are_not_the_same_value(bundle):
    edit_manifest(bundle, lambda m: m["runs"][0].update(time_s=2.0), runs_too=True)
    assert_valid(bundle)
    file = bundle / "runs/selection-0.json"
    record = load_run(file)
    record["time_s"] = 2  # same number, different JSON type
    write_raw(bundle, "runs/selection-0.json", dump(record))
    assert_problem(validate_bundle(bundle), "differs from its manifest")


def test_t20_extra_or_missing_key_in_a_run_file(bundle):
    file = bundle / "runs/test-2.json"
    record = load_run(file)
    record["extra"] = 1
    write_raw(bundle, "runs/test-2.json", dump(record))
    assert_problem(
        validate_bundle(bundle), "runs/test-2.json", "unexpected key 'extra'"
    )
    del record["extra"], record["time_s"]
    write_raw(bundle, "runs/test-2.json", dump(record))
    assert_problem(validate_bundle(bundle), "runs/test-2.json", "missing key 'time_s'")


def test_t20_unreferenced_run_file(bundle):
    write_raw(bundle, "runs/test-9.json", dump(load_run(bundle / "runs/test-2.json")))
    assert_problem(validate_bundle(bundle), "runs/test-9.json", "not referenced")


def test_t20_misnamed_run_file_is_both_missing_and_unreferenced(bundle):
    (bundle / "runs/test-3.json").rename(bundle / "runs/run-3.json")
    write_checksums(bundle)
    problems = validate_bundle(bundle)
    assert_problem(problems, "runs/test-3.json", "missing")
    assert_problem(problems, "runs/run-3.json", "not referenced")


# ------------------------------------------------------------------ T21: checksums


def sums_text(root):
    return (root / schema.CHECKSUM_FILE).read_text(encoding="utf-8")


def set_sums(root, text):
    (root / schema.CHECKSUM_FILE).write_text(text, encoding="utf-8")


@pytest.mark.parametrize("rel", ["manifest.json", "runs/test-2.json", "logs/a.log"])
def test_t21_altered_file(tmp_path, rel):
    root = make_bundle(tmp_path, logs={"a.log": "line\n"})
    with open(root / rel, "ab") as handle:
        handle.write(b" ")
    assert_problem(validate_bundle(root), "hash mismatch", rel)


def test_t21_missing_entry(bundle):
    lines = sums_text(bundle).splitlines()
    set_sums(bundle, "\n".join(line for line in lines if "test-2" not in line) + "\n")
    assert_problem(validate_bundle(bundle), "no entry for runs/test-2.json")


def test_t21_empty_checksum_file_lists_nothing(bundle):
    set_sums(bundle, "")
    assert_problem(validate_bundle(bundle), "no entry for manifest.json")


def test_t21_entry_for_an_absent_file(bundle):
    set_sums(bundle, sums_text(bundle) + f"{HEX64}  logs/absent.log\n")
    assert_problem(
        validate_bundle(bundle), "logs/absent.log", "not a file of the bundle"
    )


def test_t21_duplicate_entry_even_with_the_same_hash(bundle):
    first = sums_text(bundle).splitlines()[0]
    set_sums(bundle, sums_text(bundle) + first + "\n")
    assert_problem(validate_bundle(bundle), "duplicate entry")


def test_t21_checksum_file_must_not_list_itself(bundle):
    set_sums(bundle, sums_text(bundle) + f"{HEX64}  SHA256SUMS\n")
    assert_problem(validate_bundle(bundle), "must not list itself")


@pytest.mark.parametrize(
    "line",
    [
        "not a checksum line",
        f"{HEX64} manifest.json",
        f"{HEX64[:-1]}  manifest.json",
        f"{HEX64.upper()}  manifest.json",
        f"{HEX64}  ",
        "",
    ],
)
def test_t21_malformed_lines(bundle, line):
    set_sums(bundle, sums_text(bundle) + line + "\n")
    assert_problem(validate_bundle(bundle), "SHA256SUMS line", "expected")


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../outside",
        "runs/../manifest.json",
        "a\\b",
        "./manifest.json",
        "a//b",
        "logs/",
        " manifest.json",
        "manifest.json ",
    ],
)
def test_t21_unsafe_paths(bundle, path):
    set_sums(bundle, sums_text(bundle) + f"{HEX64}  {path}\n")
    assert_problem(validate_bundle(bundle), "SHA256SUMS line", "unsafe path")


def test_t21_crlf_line_endings(bundle):
    set_sums(bundle, sums_text(bundle).replace("\n", "\r\n"))
    assert_problem(validate_bundle(bundle), "LF only")


def test_t21_checksum_file_must_be_utf8(bundle):
    (bundle / schema.CHECKSUM_FILE).write_bytes(b"\xff\xfe")
    assert_problem(validate_bundle(bundle), "SHA256SUMS", "UTF-8")


def test_t21_logs_are_covered(tmp_path):
    root = make_bundle(tmp_path, logs={"deep/er/a.log": "x"})
    assert "logs/deep/er/a.log" in sums_text(root)
    (root / "logs/deep/er/b.log").write_text("y")
    assert_problem(validate_bundle(root), "no entry for logs/deep/er/b.log")


# ------------------------------------------------------------------ interface and constraints


def test_every_problem_is_reported_not_only_the_first(bundle):
    def many(manifest):
        manifest["method"].update(beta=2, tol=2)
        manifest["workflow"].update(run_attempt=0)
        manifest["runs"][0]["time_s"] = -1

    edit_manifest(bundle, many, runs_too=True)
    problems = validate_bundle(bundle)
    for needle in ("method.beta", "method.tol", "run_attempt", "time_s"):
        assert_problem(problems, needle)


def test_check_bundle_raises_with_every_problem(bundle):
    edit_manifest(
        bundle, lambda m: m.update(api_generation="legacy", schema_version="1.0")
    )
    with pytest.raises(BundleError) as caught:
        check_bundle(bundle)
    assert len(caught.value.problems) == 2
    assert "2 problem(s)" in str(caught.value)


def test_validation_is_deterministic(bundle):
    edit_manifest(bundle, lambda m: m["method"].update(beta=2))
    assert validate_bundle(bundle) == validate_bundle(bundle)


def test_validation_changes_nothing_on_disk(bundle):
    before = {p: p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
    validate_bundle(bundle, check_directory_name=True)
    assert {p: p.read_bytes() for p in bundle.rglob("*") if p.is_file()} == before


def test_degree_group_count_matches_core():
    assert schema.N_DEGREE_GROUPS == degree_rates.N_DEGREE_GROUPS


def test_artifacts_package_exports_resolve():
    package = importlib.import_module("polynomial_cl.artifacts")
    assert not [n for n in package.__all__ if not hasattr(package, n)]
    assert package.SCHEMA_VERSION == "2.0"
    assert package.API_GENERATION == "v2"


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module


def test_validator_uses_the_standard_library_only():
    forbidden = ("numpy", "stable_cl", "polynomial_cl", "bench", "matplotlib")
    for path in ARTIFACTS.glob("*.py"):
        for name in _imports(path):
            assert name.split(".")[0] not in forbidden, f"{path.name} imports {name}"


def test_artifacts_source_parses_as_python_39():
    for path in ARTIFACTS.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
