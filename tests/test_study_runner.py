# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Run cells of a tiny study on fake data and check everything that ends up in the bundle.

The data are made-up IDX files with real checksums (``study_support``); no real dataset is
used and no experiment of the project is run.
"""

import json
import platform
import shutil
import subprocess
from pathlib import Path

import pytest
import stable_cl
from bundle_support import edit_manifest
from script_runner import run_python
from study_support import (
    SHA,
    THREADS,
    github_environment,
    tiny_config,
    write_fake_mnist,
)

from polynomial_cl.artifacts import BundleError, schema, validate_bundle
from polynomial_cl.continual import make_task_plan, run_condition
from polynomial_cl.data.mnist import FILES
from polynomial_cl.study import (
    ConfigError,
    DatasetError,
    ProvenanceError,
    check_collection,
    collection_index,
    load_study_data,
    parse_config,
    provenance,
    run_cell,
    runner,
)

ROOT = Path(__file__).parents[1]
ENV = github_environment()


# ------------------------------------------------------------------ fixtures


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("mnist")
    write_fake_mnist(root)
    return root


@pytest.fixture(scope="module")
def sums(data_dir):
    return {name: runner.file_sha256(data_dir / name) for name in FILES.values()}


@pytest.fixture(scope="module")
def config(sums):
    return parse_config(tiny_config(sums))


@pytest.fixture(scope="module")
def data(config, data_dir):
    return load_study_data(config, data_dir, download=False)


@pytest.fixture(scope="module")
def bundles(config, data, tmp_path_factory):
    """Three cells run once: ordinary, relaxed, and relaxed with a non-trivial control."""
    out = tmp_path_factory.mktemp("bundles")
    ids = {
        "ordinary": "ordinary-lr0.1-c1_1_1_1",
        "relaxed": "relaxed-b0-lr0.1-c1_1_1_1",
        "controlled": "relaxed-b0-lr1-c1_0.5_1_1",
    }
    paths = {}
    for key, cell_id in ids.items():
        folder = out / key
        folder.mkdir()
        paths[key] = run_cell(
            config, cell_id, folder, data, environ=ENV, log=lambda _: None
        )
    return paths


def manifest_of(path):
    return json.loads((path / schema.MANIFEST_FILE).read_text())


# ------------------------------------------------------------------ provenance


def test_stable_sha_is_the_pinned_commit_and_the_installed_one():
    sha = provenance.stable_sha()
    assert sha == provenance.pinned_stable_sha() == provenance.installed_stable_sha()
    assert len(sha) == 40


def pyproject(tmp_path, *pins):
    text = "[project]\ndependencies = [\n"
    for pin in pins:
        text += f'  "stable-continual-learning @ git+https://example.invalid/s.git@{pin}",\n'
    path = tmp_path / "pyproject.toml"
    path.write_text(text + "]\n")
    return path


def test_the_pin_must_be_exactly_one_full_commit(tmp_path):
    assert provenance.pinned_stable_sha(pyproject(tmp_path, "a" * 40)) == "a" * 40
    for pins in ((), ("a" * 40, "b" * 40), ("abc",)):
        with pytest.raises(ProvenanceError, match="exactly one commit"):
            provenance.pinned_stable_sha(pyproject(tmp_path, *pins))


def test_an_installed_stable_that_is_not_the_pinned_one_is_refused(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(provenance, "installed_stable_sha", lambda *_: "c" * 40)
    with pytest.raises(ProvenanceError, match="differs from the pinned"):
        provenance.stable_sha()


class FakeDistribution:
    def __init__(self, text):
        self.text = text

    def read_text(self, name):
        return self.text


@pytest.mark.parametrize(
    "text",
    [None, "", "not json", "{}", '{"url": "x"}', '{"vcs_info": {"commit_id": "abc"}}'],
)
def test_stable_not_installed_from_a_full_git_commit_is_refused(monkeypatch, text):
    monkeypatch.setattr(
        provenance.importlib.metadata,
        "distribution",
        lambda name: FakeDistribution(text),
    )
    with pytest.raises(ProvenanceError):
        provenance.installed_stable_sha()


def test_stable_not_installed_is_refused(monkeypatch):
    def missing(name):
        raise provenance.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(provenance.importlib.metadata, "distribution", missing)
    with pytest.raises(ProvenanceError, match="not installed"):
        provenance.installed_stable_sha()


def test_core_sha_on_a_runner_is_github_sha():
    assert provenance.core_sha(environ=ENV) == SHA
    for bad in ("", "abc", "G" * 40, SHA.upper()):
        with pytest.raises(ProvenanceError, match="GITHUB_SHA"):
            provenance.core_sha(environ={**ENV, "GITHUB_SHA": bad})


def test_core_sha_outside_a_runner_needs_a_clean_git_checkout(tmp_path):
    assert shutil.which("git"), "git is required"
    with pytest.raises(ProvenanceError, match="cannot determine"):
        provenance.core_sha(root=tmp_path / "missing", environ={})

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "f").write_text("x")
    git("add", "f")
    git("commit", "-q", "-m", "x")
    head = provenance.core_sha(root=tmp_path, environ={})
    assert len(head) == 40
    (tmp_path / "f").write_text("changed")
    with pytest.raises(ProvenanceError, match="uncommitted"):
        provenance.core_sha(root=tmp_path, environ={})


def test_workflow_info_from_the_runner_environment():
    info = provenance.workflow_info(ENV)
    assert info == {
        "run_id": 4242,
        "run_attempt": 2,
        "url": "https://github.com/owner/repo/actions/runs/4242/attempts/2",
        "workflow_path": ".github/workflows/experiments.yml",
    }


def test_workflow_info_outside_a_runner_is_refused_unless_labelled_local():
    with pytest.raises(ProvenanceError, match="allow_local"):
        provenance.workflow_info({})
    assert provenance.workflow_info({}, allow_local=True) == {
        "run_id": 0,
        "run_attempt": 1,
        "url": "local",
        "workflow_path": "local",
    }


@pytest.mark.parametrize(
    "broken",
    [
        {"GITHUB_RUN_ID": "x"},
        {"GITHUB_RUN_ATTEMPT": ""},
        {"GITHUB_REPOSITORY": "other/repo"},
        {"GITHUB_WORKFLOW_REF": "owner/repo/@refs/heads/main"},
    ],
)
def test_workflow_info_refuses_an_inconsistent_environment(broken):
    with pytest.raises(ProvenanceError):
        provenance.workflow_info({**ENV, **broken})


@pytest.mark.parametrize(
    "missing", ["GITHUB_RUN_ID", "GITHUB_SERVER_URL", "GITHUB_WORKFLOW_REF"]
)
def test_workflow_info_refuses_an_incomplete_environment(missing):
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(ProvenanceError, match="incomplete"):
        provenance.workflow_info(env)


def test_blas_threads_are_read_and_never_assumed():
    assert provenance.blas_threads(THREADS) == 1
    assert provenance.blas_threads({"OMP_NUM_THREADS": "4"}) == 4
    with pytest.raises(ProvenanceError, match="set OPENBLAS_NUM_THREADS"):
        provenance.blas_threads({})
    for env in (
        {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "2"},
        {"OMP_NUM_THREADS": "0"},
        {"OMP_NUM_THREADS": "many"},
        {"OMP_NUM_THREADS": "-1"},
    ):
        with pytest.raises(ProvenanceError):
            provenance.blas_threads(env)


def test_the_environment_record_has_the_four_fields():
    info = provenance.environment_info(THREADS)
    assert set(info) == set(schema.ENVIRONMENT_KEYS)
    assert (
        info["blas_threads"] == 1
        and info["python"]
        and info["numpy"]
        and info["platform"]
    )


AZURE = "Linux-6.11.0-1018-azure-x86_64-with-glibc2.39"
RECORD = {"python": "3.12.8", "numpy": "2.2.1", "platform": AZURE, "blas_threads": 1}


def differing(other, base=RECORD):
    return [d[0] for d in provenance.environment_differences(base, {**base, **other})]


def test_runners_that_differ_only_in_the_kernel_release_are_one_environment():
    other = {"platform": "Linux-6.14.0-1012-azure-x86_64-with-glibc2.39"}
    assert differing(other) == []
    assert provenance.environment_identity(RECORD) == provenance.environment_identity(
        {**RECORD, **other}
    )
    assert provenance.environment_identity(RECORD) == {
        "python": "3.12.8",
        "numpy": "2.2.1",
        "blas_threads": 1,
        "system": "Linux",
        "machine": "x86_64",
        "libc": "glibc2.39",
    }


@pytest.mark.parametrize(
    ("change", "fields"),
    [
        ({"python": "3.12.9"}, ["python"]),  # a patch release is another interpreter
        ({"python": "3.13.0"}, ["python"]),
        ({"numpy": "2.2.2"}, ["numpy"]),
        ({"numpy": "1.26.4"}, ["numpy"]),
        ({"blas_threads": 2}, ["blas_threads"]),
        (
            {"platform": "Linux-6.11.0-1018-azure-aarch64-with-glibc2.39"},
            ["machine"],
        ),
        (
            {"platform": "Linux-6.8.0-1018-azure-x86_64-with-glibc2.35"},
            ["libc"],
        ),
        (
            {"platform": "Linux-6.11.0-1018-azure-x86_64-with-musl1.2"},
            ["libc"],
        ),
        ({"platform": "Linux-6.11.0-1018-azure-x86_64"}, ["libc"]),
        (
            {"platform": "Darwin-23.5.0-x86_64-i386-64bit"},
            ["libc", "machine", "platform", "system"],
        ),
    ],
)
def test_a_software_or_runtime_difference_is_never_ignored(change, fields):
    assert differing(change) == fields


def test_the_platform_is_compared_whole_when_it_is_not_a_recognisable_linux_string():
    mac = {**RECORD, "platform": "macOS-14.5-arm64-arm-64bit"}
    assert provenance.environment_differences(mac, dict(mac)) == []
    other = {
        **mac,
        "platform": "macOS-14.6-arm64-arm-64bit",
    }  # nothing is parsed, so nothing
    assert [d[0] for d in provenance.environment_differences(mac, other)] == [
        "platform"
    ]  # may be ignored
    for text in ("Linux", "Linux-x86_64", "Linux--x86_64", "", None, 3):
        bad = {**RECORD, "platform": text}
        assert provenance.environment_differences(bad, dict(bad)) == []
        assert provenance.environment_differences(RECORD, bad) != []


def test_an_incomplete_or_malformed_environment_never_equals_a_complete_one():
    for broken in ({}, {"python": "3.12.8"}, None, "linux", [RECORD]):
        assert provenance.environment_differences(RECORD, broken)
        assert provenance.environment_differences(broken, RECORD)
    assert provenance.environment_differences(RECORD, dict(RECORD)) == []


def test_the_difference_report_names_the_field_and_both_values():
    text = provenance.describe_differences(
        provenance.environment_differences(RECORD, {**RECORD, "numpy": "2.3.0"})
    )
    assert text == "numpy: '2.2.1' != '2.3.0'"


def test_the_environment_record_itself_is_unchanged_and_complete():
    info = provenance.environment_info(THREADS)
    assert set(info) == set(schema.ENVIRONMENT_KEYS)  # nothing added, nothing dropped
    assert (
        info["platform"] == platform.platform()
    )  # the full string, kernel release included


@pytest.mark.skipif(platform.system() != "Linux", reason="parses the Linux format")
def test_this_machines_own_platform_string_is_understood():
    system, machine, _ = provenance._linux_platform(platform.platform())
    assert (system, machine) == ("Linux", platform.machine())


def test_the_protocol_fingerprint_follows_the_protocol():
    protocol = {
        "id": "p",
        "version": "1",
        "condition": "expanding",
        "validation_fraction": 0.1,
    }
    one = provenance.protocol_fingerprint(protocol)
    assert one == provenance.protocol_fingerprint(dict(protocol))
    assert len(one) == 64
    for change in (
        {"id": "q"},
        {"version": "2"},
        {"condition": "fixed_linear"},
        {"validation_fraction": 0.2},
    ):
        assert provenance.protocol_fingerprint({**protocol, **change}) != one


# ------------------------------------------------------------------ data


def test_data_are_loaded_only_when_every_file_matches_the_study(
    config, data_dir, data, sums
):
    assert data.sha256 == sums
    assert len(data.test.train_y) == 600 and len(data.test.test_y) == 120
    assert len(data.selection.train_y) == 540 and len(data.selection.test_y) == 60
    assert set(data.selection.train_y) == set(data.selection.test_y) == set(range(10))


def test_a_changed_checksum_stops_everything(sums, data_dir):
    raw = tiny_config(sums)
    name = FILES["train_images"]
    raw["dataset"]["sha256"][name] = "0" * 64
    with pytest.raises(DatasetError, match=name):
        load_study_data(parse_config(raw), data_dir, download=False)


def test_a_changed_file_is_detected(sums, tmp_path):
    write_fake_mnist(tmp_path)
    with open(tmp_path / FILES["test_labels"], "ab") as handle:
        handle.write(b"\0")
    with pytest.raises(DatasetError, match="does not match"):
        load_study_data(parse_config(tiny_config(sums)), tmp_path, download=False)


def test_a_missing_file_without_downloading_is_an_error(sums, tmp_path):
    with pytest.raises(DatasetError, match="missing"):
        load_study_data(parse_config(tiny_config(sums)), tmp_path, download=False)


def test_existing_files_need_no_download(config, data_dir, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("the network must not be used")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    assert load_study_data(config, data_dir, download=True).sha256


# ------------------------------------------------------------------ run_cell


def test_every_bundle_is_valid_and_named_after_the_revision_and_the_run(bundles):
    for path in bundles.values():
        assert path.name == f"core-results-{SHA[:12]}-4242"
        assert validate_bundle(path, check_directory_name=True) == []


def test_the_manifest_records_what_was_run(bundles, config, sums):
    manifest = manifest_of(bundles["relaxed"])
    assert manifest["schema_version"] == "2.0" and manifest["api_generation"] == "v2"
    assert manifest["core_sha"] == SHA
    assert manifest["stable_sha"] == provenance.pinned_stable_sha()
    assert manifest["workflow"] == provenance.workflow_info(ENV)
    assert manifest["dataset"] == {
        "id": "split-mnist",
        "sha256": sums,
        "projection_seed": 0,
    }
    assert manifest["protocol"] == {
        "id": "tiny-split-mnist",
        "version": "1",
        "fingerprint": provenance.protocol_fingerprint(config.protocol),
    }
    assert manifest["seeds"] == {"selection": [0], "test": [1, 2]}
    assert manifest["training"] == {"epochs": 1, "batch_size": 32}
    assert manifest["replay"] == {"memory_per_class": 5, "sampling": "class_balanced"}
    assert manifest["environment"]["blas_threads"] == 1
    assert [(r["role"], r["seed"]) for r in manifest["runs"]] == [
        ("selection", 0),
        ("test", 1),
        ("test", 2),
    ]


def test_the_method_group_records_the_candidate_exactly(bundles):
    ordinary = manifest_of(bundles["ordinary"])["method"]
    relaxed = manifest_of(bundles["relaxed"])["method"]
    controlled = manifest_of(bundles["controlled"])["method"]
    tolerance = float(
        __import__("inspect").signature(stable_cl.null_basis).parameters["tol"].default
    )
    assert ordinary == {
        "name": "ordinary",
        "beta": 0.0,
        "tol": tolerance,
        "n_ref_per_class": 2,
        "base_rates": [0.1] * 4,
        "degree_control": [1.0] * 4,
    }
    assert relaxed["name"] == "relaxed" and relaxed["beta"] == 0.0
    assert relaxed["tol"] == tolerance
    assert controlled["base_rates"] == [1.0] * 4
    assert controlled["degree_control"] == [1.0, 0.5, 1.0, 1.0]


def test_ordinary_has_no_spectral_bound_and_relaxed_has_one_per_experience(bundles):
    for run in manifest_of(bundles["ordinary"])["runs"]:
        assert run["spectral_bound"] is None
    for key in ("relaxed", "controlled"):
        for run in manifest_of(bundles[key])["runs"]:
            bound = run["spectral_bound"]
            assert len(bound) == 5 and bound[0] == 0.0
            assert all(b >= 0 for b in bound)


def test_matrices_are_five_by_five_with_null_above_the_diagonal(bundles):
    for run in manifest_of(bundles["relaxed"])["runs"]:
        matrix = run["accuracy_matrix"]
        assert len(matrix) == 5
        for i, row in enumerate(matrix):
            assert len(row) == 5
            assert all(v is not None for v in row[: i + 1])
            assert all(v is None for v in row[i + 1 :])
        assert run["time_s"] > 0


def direct_matrix(config, data, cell, role, seed):
    dataset = data.selection if role == "selection" else data.test
    tasks, memory = make_task_plan(
        dataset.train_y, seed, config.replay["memory_per_class"]
    )
    return run_condition(
        config.protocol["condition"],
        dataset,
        tasks,
        memory,
        seed=seed,
        epochs=config.training["epochs"],
        learning_rate=list(cell.base_rates),
        batch_size=config.training["batch_size"],
        method=cell.method,
        beta=cell.beta,
        replay=True,
        n_ref_per_class=config.n_ref_per_class,
        sampling=config.replay["sampling"],
        degree_control_factors=list(cell.control),
    )["accuracy_matrix"]


@pytest.mark.parametrize("key", ["ordinary", "relaxed", "controlled"])
def test_runs_equal_the_experiment_called_directly_on_the_right_data(
    bundles, config, data, key
):
    manifest = manifest_of(bundles[key])
    cell = config.cell(
        {
            "ordinary": "ordinary-lr0.1-c1_1_1_1",
            "relaxed": "relaxed-b0-lr0.1-c1_1_1_1",
            "controlled": "relaxed-b0-lr1-c1_0.5_1_1",
        }[key]
    )
    for run in manifest["runs"]:
        expected = direct_matrix(config, data, cell, run["role"], run["seed"])
        assert run["accuracy_matrix"] == expected


def test_selection_runs_use_the_validation_split_and_test_runs_the_test_set(
    bundles, config, data
):
    manifest = manifest_of(bundles["relaxed"])
    cell = config.cell("relaxed-b0-lr0.1-c1_1_1_1")
    selection = next(r for r in manifest["runs"] if r["role"] == "selection")
    wrong = direct_matrix(config, data, cell, "test", selection["seed"])
    assert selection["accuracy_matrix"] != wrong


def test_a_nonzero_beta_reaches_the_experiment_and_the_record(sums, data, tmp_path):
    raw = tiny_config(sums)
    raw["methods"] = [{"name": "relaxed", "beta": 0.5}]
    raw["rates"] = {"kind": "grid", "values": [1.0]}
    raw["controls"] = [[1.0, 1.0, 1.0, 1.0]]
    config = parse_config(raw)
    cell = config.cells[0]
    path = run_cell(config, cell.id, tmp_path, data, environ=ENV, log=lambda _: None)
    manifest = manifest_of(path)
    assert manifest["method"]["beta"] == 0.5
    zero = type(cell)(cell.id, cell.method, 0.0, cell.base_rates, cell.control)
    differing = 0
    for run in manifest["runs"]:
        args = (config, data, cell, run["role"], run["seed"])
        assert run["accuracy_matrix"] == direct_matrix(*args)
        zero_args = (config, data, zero, run["role"], run["seed"])
        differing += run["accuracy_matrix"] != direct_matrix(*zero_args)
    assert differing  # beta matters here, so passing it on is observable


def test_the_all_ones_control_is_recorded_like_any_other(bundles):
    assert manifest_of(bundles["relaxed"])["method"]["degree_control"] == [1.0] * 4
    assert manifest_of(bundles["controlled"])["method"]["degree_control"] != [1.0] * 4
    for key in ("relaxed", "controlled"):
        assert validate_bundle(bundles[key]) == []


def test_run_files_equal_their_manifest_entries(bundles):
    path = bundles["relaxed"]
    for run in manifest_of(path)["runs"]:
        file = path / "runs" / f"{run['role']}-{run['seed']}.json"
        assert json.loads(file.read_text()) == run


def test_the_log_lists_every_run(bundles):
    log = (bundles["relaxed"] / "logs" / "run.log").read_text()
    assert "selection seed 0" in log and "test seed 1" in log and "test seed 2" in log
    assert "core " + SHA[:12] in log


def test_a_local_run_is_labelled_local(config, data, tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "core_sha", lambda **_: SHA)
    path = run_cell(
        config,
        "ordinary-lr0.1-c1_1_1_1",
        tmp_path,
        data,
        allow_local=True,
        environ=THREADS,
        log=lambda _: None,
    )
    manifest = manifest_of(path)
    assert manifest["workflow"]["run_id"] == 0
    assert (
        manifest["workflow"]["url"] == manifest["workflow"]["workflow_path"] == "local"
    )
    assert path.name == f"core-results-{SHA[:12]}-0"


def test_a_run_outside_a_runner_is_refused_and_leaves_nothing(
    config, data, tmp_path, monkeypatch
):
    monkeypatch.setattr(provenance, "core_sha", lambda **_: SHA)
    with pytest.raises(ProvenanceError, match="allow_local"):
        run_cell(config, "ordinary-lr0.1-c1_1_1_1", tmp_path, data, environ=THREADS)
    assert list(tmp_path.iterdir()) == []


def test_a_run_without_pinned_threads_is_refused(config, data, tmp_path):
    env = {k: v for k, v in ENV.items() if k not in THREADS}
    with pytest.raises(ProvenanceError, match="thread"):
        run_cell(config, "ordinary-lr0.1-c1_1_1_1", tmp_path, data, environ=env)
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_cell_is_refused(config, data, tmp_path):
    with pytest.raises(ConfigError, match="unknown cell"):
        run_cell(config, "ordinary-lr7-c1_1_1_1", tmp_path, data, environ=ENV)


def test_an_existing_bundle_is_never_overwritten(config, data, tmp_path):
    first = run_cell(
        config,
        "ordinary-lr0.1-c1_1_1_1",
        tmp_path,
        data,
        environ=ENV,
        log=lambda _: None,
    )
    before = (first / schema.MANIFEST_FILE).read_bytes()
    with pytest.raises(FileExistsError):
        run_cell(
            config,
            "ordinary-lr1-c1_1_1_1",
            tmp_path,
            data,
            environ=ENV,
            log=lambda _: None,
        )
    assert (first / schema.MANIFEST_FILE).read_bytes() == before


def test_an_invalid_bundle_is_deleted_not_left_behind(
    config, data, tmp_path, monkeypatch
):
    def reject(*args, **kwargs):
        raise BundleError(["forced"])

    monkeypatch.setattr(runner, "check_bundle", reject)
    with pytest.raises(BundleError):
        run_cell(
            config,
            "ordinary-lr0.1-c1_1_1_1",
            tmp_path,
            data,
            environ=ENV,
            log=lambda _: None,
        )
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ collection


@pytest.fixture(scope="module")
def small(sums):
    raw = tiny_config(sums)
    raw["rates"] = {"kind": "grid", "values": [0.1]}
    raw["controls"] = [[1.0, 1.0, 1.0, 1.0]]
    return parse_config(raw)


@pytest.fixture(scope="module")
def small_bundles(small, data, tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    paths = {}
    for cell in small.cell_ids:
        folder = out / cell
        folder.mkdir()
        paths[cell] = run_cell(
            small, cell, folder, data, environ=ENV, log=lambda _: None
        )
    return paths


def collect(small_bundles, tmp_path, *, skip=()):
    """Lay the bundles out the way downloaded artifacts are: one folder per artifact."""
    root = tmp_path / "collected"
    root.mkdir()
    for cell, path in small_bundles.items():
        if cell not in skip:
            shutil.copytree(path, root / f"{path.name}-{cell}")
    return root


def test_a_complete_collection_passes(small, small_bundles, tmp_path):
    root = collect(small_bundles, tmp_path)
    assert check_collection(small, root, expected_core_sha=SHA) == []
    index = collection_index(small, root)
    assert index["cells"] == 2 and index["core_sha"] == SHA
    assert index["stable_sha"] == provenance.pinned_stable_sha()
    assert index["runs_per_cell"] == 3 and len(index["bundle_checksum_files"]) == 2


def test_an_empty_collection_fails(small, tmp_path):
    (tmp_path / "none").mkdir()
    assert check_collection(small, tmp_path / "none") == [
        f"{tmp_path / 'none'}: no bundle folders"
    ]


def problems_of(small, small_bundles, tmp_path, change=None, **options):
    root = collect(small_bundles, tmp_path)
    if change:
        change(root)
    return check_collection(small, root, **options)


def has(problems, *needles):
    return any(all(n in p for n in needles) for p in problems)


def test_a_missing_cell_is_reported(small, small_bundles, tmp_path):
    root = collect(small_bundles, tmp_path, skip=("ordinary-lr0.1-c1_1_1_1",))
    assert has(
        check_collection(small, root), "cell ordinary-lr0.1-c1_1_1_1", "no bundle"
    )


def test_a_duplicated_cell_is_reported(small, small_bundles, tmp_path):
    def duplicate(root):
        source = next(root.iterdir())
        shutil.copytree(source, root / (source.name + "-again"))

    assert has(problems_of(small, small_bundles, tmp_path, duplicate), "2 bundles")


def test_a_swapped_artifact_name_is_reported(small, small_bundles, tmp_path):
    def swap(root):
        a, b = sorted(root.iterdir())
        a.rename(root / "tmp")
        b.rename(a)
        (root / "tmp").rename(b)

    assert has(
        problems_of(small, small_bundles, tmp_path, swap), "artifact name says cell"
    )


def test_a_damaged_bundle_is_reported(small, small_bundles, tmp_path):
    def damage(root):
        target = next(root.iterdir()) / "manifest.json"
        target.write_text(target.read_text() + " ")

    assert has(problems_of(small, small_bundles, tmp_path, damage), "hash mismatch")


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        (lambda m: m["seeds"].update(test=[2, 1]), "seeds differs"),
        (lambda m: m["training"].update(epochs=2), "training differs"),
        (lambda m: m["replay"].update(memory_per_class=6), "replay differs"),
        (lambda m: m["protocol"].update(fingerprint="0" * 64), "protocol differs"),
        (lambda m: m["dataset"].update(projection_seed=1), "projection seed"),
        (lambda m: m["method"].update(n_ref_per_class=9), "n_ref_per_class"),
        (lambda m: m["method"].update(tol=0.5), "tol differs"),
        (
            lambda m: m["dataset"]["sha256"].update({FILES["train_images"]: "0" * 64}),
            "checksums",
        ),
    ],
)
def test_a_bundle_that_differs_from_the_study_is_reported(
    small, small_bundles, tmp_path, change, needle
):
    def edit(root):
        edit_manifest(next(root.iterdir()), change)

    assert has(problems_of(small, small_bundles, tmp_path, edit), needle)


def test_a_bundle_for_no_planned_cell_is_reported(small, small_bundles, tmp_path):
    def retarget(root):
        edit_manifest(
            next(root.iterdir()), lambda m: m["method"].update(base_rates=[9.0] * 4)
        )

    assert has(
        problems_of(small, small_bundles, tmp_path, retarget), "match no planned cell"
    )


def test_bundles_from_different_revisions_are_reported(small, small_bundles, tmp_path):
    def other_revision(root):
        edit_manifest(sorted(root.iterdir())[0], lambda m: m.update(core_sha="f" * 40))

    problems = problems_of(small, small_bundles, tmp_path, other_revision)
    assert has(problems, "disagree on core_sha")


def test_a_collection_from_another_revision_than_expected_is_reported(
    small, small_bundles, tmp_path
):
    problems = problems_of(small, small_bundles, tmp_path, expected_core_sha="e" * 40)
    assert has(problems, "core_sha is not")


def test_bundles_from_different_runs_are_reported(small, small_bundles, tmp_path):
    def other_run(root):
        edit_manifest(
            sorted(root.iterdir())[0], lambda m: m["workflow"].update(run_id=1)
        )

    assert has(
        problems_of(small, small_bundles, tmp_path, other_run), "workflow.run_id"
    )


def test_bundles_from_different_attempts_of_one_run_are_accepted(
    small, small_bundles, tmp_path
):
    def other_attempt(root):
        edit_manifest(
            sorted(root.iterdir())[0], lambda m: m["workflow"].update(run_attempt=3)
        )

    assert problems_of(small, small_bundles, tmp_path, other_attempt) == []


# ------------------------------------------------------------------ the command line


@pytest.fixture
def study_files(sums, data_dir, tmp_path, monkeypatch):
    path = tmp_path / "tiny-study.json"
    raw = tiny_config(sums)
    raw["rates"] = {"kind": "grid", "values": [0.1]}
    raw["controls"] = [[1.0, 1.0, 1.0, 1.0]]
    path.write_text(json.dumps(raw))
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    return path


def script(*args, check=True):
    return run_python(ROOT / "experiments" / "study.py", *args, check=check)


def test_cli_plan_lists_the_cells_and_writes_the_github_outputs(
    study_files, tmp_path, monkeypatch
):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    result = script("plan", "--config", study_files, "--github-output")
    cells = json.loads(result.stdout)
    assert cells == ["ordinary-lr0.1-c1_1_1_1", "relaxed-b0-lr0.1-c1_1_1_1"]
    lines = out.read_text().splitlines()
    assert lines[:3] == [f"cells={json.dumps(cells)}", "count=2", "seeds=6"]
    jobs = [json.loads(line.split("=", 1)[1]) for line in lines[3:]]
    assert [len(chunk) for chunk in jobs] == [
        6,
        0,
        0,
    ]  # 2 cells x (1 + 2) seeds, one chunk
    assert jobs[0][0] == {"cell": cells[0], "role": "selection", "seed": 0}


def test_cli_plan_of_the_shipped_studies():
    counts = {}
    for name in ("primary-comparison", "degree-control"):
        out = script("plan", "--config", ROOT / "configs" / f"{name}.json").stdout
        counts[name] = len(json.loads(out))
    assert counts == {"primary-comparison": 28, "degree-control": 58}


def test_cli_reports_an_invalid_study_without_a_traceback(study_files):
    raw = json.loads(study_files.read_text())
    raw["methods"] = [{"name": "strategy_b"}]
    study_files.write_text(json.dumps(raw))
    result = script("plan", "--config", study_files, check=False)
    assert result.returncode != 0
    assert "error:" in result.stderr and "Traceback" not in result.stderr


def test_cli_verify_data_and_run_cell_and_check(study_files, data_dir, tmp_path):
    script(
        "verify-data", "--config", study_files, "--data-dir", data_dir, "--no-download"
    )
    out = tmp_path / "bundles"
    script(
        "run-cell", "--config", study_files, "--cell", "relaxed-b0-lr0.1-c1_1_1_1",
        "--output", out, "--data-dir", data_dir, "--no-download",
    )  # fmt: skip
    (bundle,) = out.iterdir()
    assert bundle.name == f"core-results-{SHA[:12]}-4242"
    result = script("check", bundle, "--check-directory-name")
    assert "valid" in result.stdout
    with open(bundle / "runs" / "test-1.json", "ab") as handle:
        handle.write(b" ")
    broken = script("check", bundle, check=False)
    assert broken.returncode != 0 and "hash mismatch" in broken.stderr


def test_cli_verify_data_fails_on_a_changed_checksum(study_files, data_dir):
    raw = json.loads(study_files.read_text())
    raw["dataset"]["sha256"][FILES["train_images"]] = "0" * 64
    study_files.write_text(json.dumps(raw))
    result = script(
        "verify-data", "--config", study_files, "--data-dir", data_dir, "--no-download",
        check=False,
    )  # fmt: skip
    assert result.returncode != 0 and "does not match" in result.stderr


def test_cli_check_collection(study_files, small, small_bundles, tmp_path):
    root = collect(small_bundles, tmp_path)
    index = tmp_path / "index.json"
    result = script(
        "check-collection", "--config", study_files, "--root", root, "--core-sha", SHA,
        "--index-output", index,
    )  # fmt: skip
    assert "collection complete: 2 cells" in result.stdout
    assert json.loads(index.read_text())["cells"] == 2
    shutil.rmtree(next(root.iterdir()))
    failed = script(
        "check-collection", "--config", study_files, "--root", root, check=False
    )
    assert failed.returncode != 0 and "no bundle" in failed.stderr
