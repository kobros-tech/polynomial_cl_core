# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Seed jobs: one execution per (cell, role, seed), assembled into schema-2.0 bundles.

Fake data throughout; nothing is downloaded and no workflow is run. The workflow's data flow
(seed records uploaded under their own names, downloaded, assembled, checked) is reproduced
here on a small study.
"""

import json
import shutil
from pathlib import Path

import pytest
from script_runner import run_python
from study_support import (
    SHA,
    github_environment,
    tiny_config,
    write_fake_mnist,
)

from polynomial_cl.artifacts import schema, validate_bundle
from polynomial_cl.data.mnist import FILES
from polynomial_cl.study import (
    DatasetError,
    IncompleteCell,
    SeedRecordError,
    assemble_cell,
    check_collection,
    chunk_jobs,
    collection_index,
    load_study_data,
    parse_config,
    read_seed_record,
    run_cell,
    run_seed,
    runner,
    seed_jobs,
    write_seed_record,
)

ROOT = Path(__file__).parents[1]
CELL = "ordinary-lr0.1-c1_1_1_1"
OTHER = "relaxed-b0-lr0.1-c1_1_1_1"
SEEDS = [("selection", 0), ("test", 1), ("test", 2)]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("mnist")
    write_fake_mnist(root)
    return root


@pytest.fixture(scope="module")
def raw(data_dir):
    sums = {name: runner.file_sha256(data_dir / name) for name in FILES.values()}
    raw = tiny_config(sums)
    raw["rates"] = {"kind": "grid", "values": [0.1]}
    raw["controls"] = [[1.0, 1.0, 1.0, 1.0]]
    return raw


@pytest.fixture(scope="module")
def config(raw):
    return parse_config(raw)


@pytest.fixture(scope="module")
def data(config, data_dir):
    return load_study_data(config, data_dir, download=False)


def seed_dir(role, seed, cell=CELL, run_id=4242, attempt=1):
    return f"seed-{run_id}-{attempt}-{cell}-{role}-{seed}"


def run_one(config, data, role, seed, cell=CELL, attempt=1, run_id=4242):
    env = github_environment(run_id=run_id, attempt=attempt)
    return run_seed(
        config, config.cell(cell), data, role, seed, environ=env, log=lambda _: None
    )


def write_records(config, data, root, *, cell=CELL, attempt=1, skip=()):
    for role, seed in SEEDS:
        if (role, seed) in skip:
            continue
        record = run_one(config, data, role, seed, cell, attempt)
        write_seed_record(record, root / seed_dir(role, seed, cell, attempt=attempt))
    return root


def assemble(config, root, out, *, attempt=1, cell=CELL):
    return assemble_cell(
        config,
        cell,
        root,
        out,
        environ=github_environment(attempt=attempt),
        log=lambda _: None,
        name_with_cell=True,
    )


def tree(path):
    return {
        p.relative_to(path).as_posix(): p.read_bytes()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


# ------------------------------------------------------------------ a seed record


def test_a_seed_record_is_the_run_entry_and_the_identity_of_one_execution(
    config, data, tmp_path
):
    record = run_one(config, data, "test", 1)
    assert set(record.entry) == set(schema.RUN_KEYS)
    assert (record.entry["role"], record.entry["seed"]) == ("test", 1)
    ex = record.execution
    assert ex["format"] == 1 and ex["status"] == "success"
    assert (ex["study"], ex["cell"], ex["role"], ex["seed"]) == (
        config.name,
        CELL,
        "test",
        1,
    )
    assert ex["core_sha"] == SHA and len(ex["stable_sha"]) == 40
    assert ex["workflow"]["run_id"] == 4242 and ex["workflow"]["run_attempt"] == 1
    assert ex["dataset_sha256"] == config.dataset["sha256"]
    assert {"python", "numpy", "platform"} <= set(ex["environment"])
    assert ex["protocol_fingerprint"]
    json.dumps(
        record.execution, allow_nan=False
    )  # no timestamps, no non-finite numbers
    # the record is three files and reads back unchanged
    folder = write_seed_record(record, tmp_path / "r")
    assert sorted(p.name for p in folder.iterdir()) == [
        "execution.json",
        "run.json",
        "run.log",
    ]
    back = read_seed_record(folder)
    assert (back.entry, back.execution, back.log) == (
        record.entry,
        record.execution,
        record.log,
    )


def test_a_seed_record_that_is_not_one_is_refused(tmp_path):
    (tmp_path / "x").mkdir()
    with pytest.raises(SeedRecordError, match="unreadable"):
        read_seed_record(tmp_path / "x")
    for name in ("run.json", "execution.json"):
        (tmp_path / "x" / name).write_text("[1]")
    (tmp_path / "x" / "run.log").write_text("x")
    with pytest.raises(SeedRecordError, match="objects"):
        read_seed_record(tmp_path / "x")
    (tmp_path / "x" / "run.json").write_text('{"a": NaN}')
    with pytest.raises(SeedRecordError, match="unreadable"):
        read_seed_record(tmp_path / "x")


def test_a_seed_is_only_run_for_a_planned_role_and_loaded_data(config, data):
    with pytest.raises(ValueError, match="not a test seed"):
        run_one(config, data, "test", 0)  # 0 is a selection seed
    with pytest.raises(ValueError, match="not a selection seed"):
        run_one(config, data, "selection", 1)


def test_only_the_data_of_the_requested_role_is_built_and_the_files_are_still_verified(
    config, data_dir, raw
):
    test_only = load_study_data(config, data_dir, download=False, roles=("test",))
    assert test_only.selection is None and test_only.test is not None
    with pytest.raises(ValueError, match="not loaded"):
        run_seed(config, config.cell(CELL), test_only, "selection", 0)
    bad = json.loads(json.dumps(raw))
    bad["dataset"]["sha256"][FILES["train_images"]] = "0" * 64
    with pytest.raises(DatasetError, match="does not match"):
        load_study_data(parse_config(bad), data_dir, download=False, roles=("test",))


# ------------------------------------------------------------------ a failed seed


def test_a_failed_seed_leaves_the_others_intact_and_only_it_is_run_again(
    config, data, tmp_path, monkeypatch
):
    real = runner.run_condition

    def flaky(*args, **kwargs):
        if kwargs["seed"] == 2:
            raise RuntimeError("simulated failure of one seed job")
        return real(*args, **kwargs)

    seeds = tmp_path / "seeds"
    monkeypatch.setattr(runner, "run_condition", flaky)
    failed = []
    for (
        role,
        seed,
    ) in SEEDS:  # three independent jobs: one raises, the others are unaffected
        try:
            write_seed_record(
                run_one(config, data, role, seed), seeds / seed_dir(role, seed)
            )
        except RuntimeError:
            failed.append((role, seed))
    assert failed == [("test", 2)]
    assert sorted(p.name for p in seeds.iterdir()) == [
        seed_dir("selection", 0),
        seed_dir("test", 1),
    ]
    out = tmp_path / "bundles"
    with pytest.raises(IncompleteCell) as caught:
        assemble(config, seeds, out)
    assert caught.value.missing == [("test", 2)]
    assert "test seed 2" in str(caught.value) and not out.exists()  # nothing half-built

    monkeypatch.setattr(runner, "run_condition", real)
    # "re-run failed jobs": the failed seed only, as attempt 2; the collection runs again
    write_seed_record(
        run_one(config, data, "test", 2, attempt=2),
        seeds / seed_dir("test", 2, attempt=2),
    )
    bundle = assemble(config, seeds, out, attempt=2)
    assert validate_bundle(bundle) == []
    executions = {
        p.name: json.loads(p.read_text())
        for p in sorted((bundle / "logs" / "seeds").glob("*.execution.json"))
    }
    attempts = {name: ex["workflow"]["run_attempt"] for name, ex in executions.items()}
    assert attempts == {
        "selection-0.execution.json": 1,
        "test-1.execution.json": 1,
        "test-2.execution.json": 2,
    }
    assert (
        json.loads((bundle / schema.MANIFEST_FILE).read_text())["workflow"][
            "run_attempt"
        ]
        == 2
    )
    # the study's other cell completes normally; now the whole collection is checked
    other = write_records(config, data, tmp_path / "other", cell=OTHER, attempt=2)
    assemble(config, other, out, attempt=2, cell=OTHER)
    assert check_collection(config, out, expected_core_sha=SHA) == []


def test_every_missing_seed_is_named_not_only_the_first(config, data, tmp_path):
    seeds = write_records(
        config, data, tmp_path / "s", skip={("selection", 0), ("test", 2)}
    )
    with pytest.raises(IncompleteCell) as caught:
        assemble(config, seeds, tmp_path / "out")
    assert caught.value.missing == [("selection", 0), ("test", 2)]
    assert "selection seed 0, test seed 2" in str(caught.value)
    with pytest.raises(IncompleteCell, match="missing"):
        assemble(config, tmp_path / "nowhere", tmp_path / "out")


def test_the_latest_attempt_of_a_seed_is_used_and_equal_attempts_are_ambiguous(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    again = run_one(config, data, "test", 1, attempt=3)
    write_seed_record(again, seeds / seed_dir("test", 1, attempt=3))
    bundle = assemble(config, seeds, tmp_path / "out", attempt=3)
    entry = json.loads((bundle / "runs" / "test-1.json").read_text())
    assert entry == again.entry  # the attempt-3 record, not the attempt-1 one
    shutil.copytree(seeds / seed_dir("test", 1, attempt=3), seeds / "duplicate")
    with pytest.raises(SeedRecordError, match="two records of attempt 3"):
        assemble(config, seeds, tmp_path / "out2", attempt=3)


# ------------------------------------------------------------------ consistency


def rewrite_execution(folder, **changes):
    path = folder / "execution.json"
    execution = json.loads(path.read_text())
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(execution.get(key), dict):
            execution[key].update(value)
        else:
            execution[key] = value
    path.write_text(json.dumps(execution))
    return execution


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"core_sha": "f" * 40}, "ran at core"),
        ({"stable_sha": "e" * 40}, "another stable revision"),
        ({"workflow": {"run_id": 9999}}, "another workflow run"),
        ({"environment": {"python": "2.7.0"}}, "another environment"),
        (
            {"dataset_sha256": {FILES["train_images"]: "0" * 64}},
            "dataset checksums differ",
        ),
        ({"protocol_fingerprint": "0" * 64}, "protocol differs"),
        ({"status": "failed"}, "status is 'failed'"),
        ({"study": "another-study"}, "belongs to study"),
        ({"role": "selection"}, "disagree"),
        ({"seed": 77}, "disagree"),
    ],
)
def test_seed_records_that_contradict_the_study_or_each_other_are_refused(
    config, data, tmp_path, changes, message
):
    seeds = write_records(config, data, tmp_path / "s")
    rewrite_execution(seeds / seed_dir("test", 1), **changes)
    with pytest.raises(SeedRecordError, match=message):
        assemble(config, seeds, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_record_for_a_seed_the_study_does_not_plan_is_refused(config, data, tmp_path):
    seeds = write_records(config, data, tmp_path / "s")
    run = json.loads((seeds / seed_dir("test", 1) / "run.json").read_text())
    run["seed"] = 77
    (seeds / seed_dir("test", 1) / "run.json").write_text(json.dumps(run))
    rewrite_execution(seeds / seed_dir("test", 1), seed=77)
    with pytest.raises(SeedRecordError, match="not planned"):
        assemble(config, seeds, tmp_path / "out")


def test_records_of_other_cells_are_ignored_not_mixed_in(config, data, tmp_path):
    seeds = write_records(config, data, tmp_path / "s")
    write_records(config, data, seeds, cell=OTHER)
    bundle = assemble(config, seeds, tmp_path / "out")
    manifest = json.loads((bundle / schema.MANIFEST_FILE).read_text())
    assert manifest["method"]["name"] == "ordinary"
    other = assemble(config, seeds, tmp_path / "out", cell=OTHER)
    assert (
        json.loads((other / schema.MANIFEST_FILE).read_text())["method"]["name"]
        == "relaxed"
    )


def test_the_assembling_checkout_must_be_the_one_the_seeds_ran_at(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    with pytest.raises(Exception, match="GITHUB_SHA|revision|core"):
        assemble_cell(
            config,
            CELL,
            seeds,
            tmp_path / "out",
            environ=github_environment(sha="1" * 40),
            log=lambda _: None,
        )
    with pytest.raises(SeedRecordError, match="another workflow run"):
        assemble_cell(
            config,
            CELL,
            seeds,
            tmp_path / "out2",
            environ=github_environment(run_id=5555),
            log=lambda _: None,
        )


# ------------------------------------------------------------------ the assembled bundle


def test_assembly_does_not_depend_on_the_order_the_records_arrive_in(
    config, data, tmp_path
):
    records = {(r, s): run_one(config, data, r, s) for r, s in SEEDS}
    forward, backward = tmp_path / "f", tmp_path / "b"
    for key in SEEDS:
        write_seed_record(records[key], forward / seed_dir(*key))
    for position, key in enumerate(reversed(SEEDS)):  # names sort in the opposite order
        write_seed_record(records[key], backward / f"{position}-{seed_dir(*key)}")
    assert sorted(p.name.split("-seed-")[0] for p in backward.iterdir()) == [
        "0",
        "1",
        "2",
    ]
    assert sorted(p.name for p in backward.iterdir())[0].endswith("test-2")
    first = assemble(config, forward, tmp_path / "o1")
    second = assemble(config, backward, tmp_path / "o2")
    assert tree(first) == tree(second)  # byte for byte


def test_assembly_accepts_the_directory_names_the_reusable_workflow_uploads(
    config, data, tmp_path
):
    """``experiments.yml`` names a seed artifact ``seed-<study>-<run>-<attempt>-<cell>-...``."""
    records = {(r, s): run_one(config, data, r, s) for r, s in SEEDS}
    plain, named = tmp_path / "plain", tmp_path / "named"
    for role, seed in SEEDS:
        write_seed_record(records[(role, seed)], plain / seed_dir(role, seed))
        write_seed_record(
            records[(role, seed)],
            named / f"seed-{config.name}-4242-1-{CELL}-{role}-{seed}",
        )
    assert tree(assemble(config, plain, tmp_path / "o1")) == tree(
        assemble(config, named, tmp_path / "o2")
    )  # the directory name is only a label; the record's own identity decides


# ------------------------------------------------------------------ separate runners

KERNEL_A = "Linux-6.11.0-1018-azure-x86_64-with-glibc2.39"
KERNEL_B = "Linux-6.14.0-1012-azure-x86_64-with-glibc2.39"
KERNEL_C = "Linux-6.8.0-1030-azure-x86_64-with-glibc2.39"


def on_runners(seeds, platforms, cell=CELL):
    """Give every seed record of ``cell`` the platform of the runner it is said to have run on."""
    for (role, seed), text in zip(SEEDS, platforms):
        rewrite_execution(
            seeds / seed_dir(role, seed, cell), environment={"platform": text}
        )


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_seed_jobs_on_separate_runners_with_different_kernels_assemble(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    on_runners(seeds, [KERNEL_A, KERNEL_B, KERNEL_C])
    before = snapshot(seeds)
    bundle = assemble(config, seeds, tmp_path / "out")
    assert validate_bundle(bundle) == []  # a cell bundle: its name carries the cell
    assert snapshot(seeds) == before  # no seed record was rewritten


def test_every_seed_keeps_its_complete_environment_in_the_bundle(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    platforms = [KERNEL_A, KERNEL_B, KERNEL_C]
    on_runners(seeds, platforms)
    bundle = assemble(config, seeds, tmp_path / "out")
    kept = {}
    for role, seed in SEEDS:
        path = bundle / "logs" / "seeds" / f"{role}-{seed}.execution.json"
        kept[(role, seed)] = json.loads(path.read_text())["environment"]
    assert [
        e["platform"] for e in kept.values()
    ] == platforms  # each runner's own string
    for (role, seed), environment in kept.items():
        original = json.loads(
            (seeds / seed_dir(role, seed) / "execution.json").read_text()
        )["environment"]
        assert environment == original  # all four fields, untouched
        assert set(environment) == set(schema.ENVIRONMENT_KEYS)
    # the manifest describes the reference record; the per-seed truth is in logs/seeds
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["environment"] == kept[SEEDS[0]]


def test_a_collection_of_cells_from_separate_runners_passes_the_collection_check(
    config, data, tmp_path
):
    root = tmp_path / "collection"
    root.mkdir()
    for cell in (CELL, OTHER):
        seeds = write_records(config, data, tmp_path / f"s-{cell}", cell=cell)
        on_runners(seeds, [KERNEL_A, KERNEL_B, KERNEL_C], cell=cell)
        assemble(config, seeds, root, cell=cell)
    assert check_collection(config, root, expected_core_sha=SHA) == []


GENUINE = [
    ("python", {"python": "9.9.9"}),
    ("numpy", {"numpy": "0.0.1"}),
    ("blas_threads", {"blas_threads": 4}),
    ("machine", {"platform": "Linux-6.11.0-1018-azure-aarch64-with-glibc2.39"}),
    ("libc", {"platform": "Linux-6.8.0-1018-azure-x86_64-with-glibc2.35"}),
    ("system", {"platform": "Darwin-23.5.0-x86_64-i386-64bit"}),
]


@pytest.mark.parametrize(("field", "change"), GENUINE, ids=[g[0] for g in GENUINE])
def test_a_genuine_runtime_or_software_mismatch_is_still_refused_by_assembly(
    config, data, tmp_path, field, change
):
    seeds = write_records(config, data, tmp_path / "s")
    on_runners(
        seeds, [KERNEL_A, KERNEL_A, KERNEL_B]
    )  # compatible differences are present too
    rewrite_execution(seeds / seed_dir("test", 1), environment=change)
    with pytest.raises(SeedRecordError, match=rf"another environment.*{field}"):
        assemble(config, seeds, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_refusal_names_the_reference_record_and_both_values(config, data, tmp_path):
    seeds = write_records(config, data, tmp_path / "s")
    on_runners(seeds, [KERNEL_A, KERNEL_A, KERNEL_A])
    rewrite_execution(seeds / seed_dir("test", 1), environment={"numpy": "0.0.1"})
    reference = json.loads(
        (seeds / seed_dir("selection", 0) / "execution.json").read_text()
    )["environment"]["numpy"]
    with pytest.raises(SeedRecordError) as error:
        assemble(config, seeds, tmp_path / "out")
    message = str(error.value)
    assert message.startswith(
        "test seed 1: ran in another environment than selection seed 0"
    )
    assert f"numpy: {reference!r} != '0.0.1'" in message
    assert "platform" not in message  # the kernel-free fields were not the difference


@pytest.mark.parametrize(("field", "change"), GENUINE, ids=[g[0] for g in GENUINE])
def test_a_genuine_mismatch_inside_a_collected_bundle_is_still_reported(
    config, collection, field, change
):
    def edit(directory):
        path = directory / "test-1.execution.json"
        execution = json.loads(path.read_text())
        execution["environment"].update(change)
        path.write_text(json.dumps(execution))

    problems = problems_after(config, collection, CELL, edit)
    assert any(
        "environment differs from the bundle" in p and field in p and "test-1" in p
        for p in problems
    ), problems


def test_a_kernel_only_difference_inside_a_collected_bundle_is_accepted(
    config, collection
):
    def edit(directory):
        path = directory / "test-1.execution.json"
        execution = json.loads(path.read_text())
        execution["environment"]["platform"] = KERNEL_C
        path.write_text(json.dumps(execution))

    assert problems_after(config, collection, CELL, edit) == []


# ------------------------------------------------------------------ the diagnostic command


def environments(seeds):
    result = run_python(
        Path(__file__).parents[1] / "experiments" / "study.py",
        "environments",
        "--seeds",
        seeds,
        check=False,
    )
    report = json.loads(result.stdout) if result.stdout.strip() else None
    return result, report


def test_the_diagnostic_reports_a_kernel_only_difference_as_machine_metadata(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    on_runners(seeds, [KERNEL_A, KERNEL_B, KERNEL_C])
    before = snapshot(seeds)
    result, report = environments(seeds)
    assert result.returncode == 0, result.stderr
    assert report["records"] == 3 and report["compatible"] is True
    assert report["identity_differs_in"] == []
    assert report["differs_only_as_machine_metadata"] == ["platform"]
    assert report["complete_record"]["platform"]["distinct"] == 3
    assert report["compatibility_identity"]["machine"]["distinct"] == 1
    assert snapshot(seeds) == before  # read-only


def test_the_diagnostic_names_the_fields_that_make_assembly_refuse(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    on_runners(seeds, [KERNEL_A, KERNEL_B, KERNEL_A])
    rewrite_execution(seeds / seed_dir("test", 2), environment={"numpy": "0.0.1"})
    result, report = environments(seeds)
    assert result.returncode != 0
    assert report["compatible"] is False
    assert report["identity_differs_in"] == ["numpy"]
    assert report["differs_only_as_machine_metadata"] == ["platform"]
    assert "numpy" in result.stderr


def test_the_diagnostic_does_not_call_the_platform_metadata_when_libc_differs(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    on_runners(
        seeds, [KERNEL_A, KERNEL_A, "Linux-6.8.0-1018-azure-x86_64-with-glibc2.35"]
    )
    _, report = environments(seeds)
    assert report["identity_differs_in"] == ["libc"]
    assert report["differs_only_as_machine_metadata"] == []


def test_the_diagnostic_needs_records_to_report_on(tmp_path):
    (tmp_path / "empty").mkdir()
    result, _ = environments(tmp_path / "empty")
    assert result.returncode != 0 and "no seed records" in result.stderr


def test_a_bundle_keeps_the_identity_and_the_log_of_every_seed_job(
    config, data, tmp_path
):
    seeds = write_records(config, data, tmp_path / "s")
    bundle = assemble(config, seeds, tmp_path / "out")
    assert validate_bundle(bundle) == []
    names = sorted(p.name for p in (bundle / "logs" / "seeds").iterdir())
    assert names == sorted(
        f"{role}-{seed}.{kind}"
        for role, seed in SEEDS
        for kind in ("execution.json", "log")
    )
    listed = (bundle / schema.CHECKSUM_FILE).read_text()
    assert (
        "logs/seeds/test-1.execution.json" in listed
    )  # covered by the bundle checksums
    log = (bundle / "logs" / "run.log").read_text()
    assert (
        log.startswith(f"cell {CELL}:")
        and "selection seed 0" in log
        and "done: 3 runs" in log
    )
    assert bundle.name == f"core-results-{SHA[:12]}-4242-{CELL}"


def test_run_cell_writes_the_same_kind_of_bundle_through_the_same_steps(
    config, data, tmp_path
):
    bundle = run_cell(
        config, CELL, tmp_path, data, environ=github_environment(), log=lambda _: None
    )
    assert (
        bundle.name == f"core-results-{SHA[:12]}-4242"
    )  # the local name, no cell suffix
    assert validate_bundle(bundle, check_directory_name=True) == []
    assert (bundle / "logs" / "seeds" / "test-2.execution.json").is_file()
    with pytest.raises(FileExistsError):
        run_cell(
            config,
            CELL,
            tmp_path,
            data,
            environ=github_environment(),
            log=lambda _: None,
        )


# ------------------------------------------------------------------ the collection checks them


@pytest.fixture
def collection(config, data, tmp_path):
    root = tmp_path / "collection"
    root.mkdir()
    for cell in (CELL, OTHER):
        seeds = write_records(config, data, tmp_path / f"s-{cell}", cell=cell)
        # a known runner, so that no test depends on the platform of the machine running it
        on_runners(seeds, [KERNEL_A] * len(SEEDS), cell=cell)
        assemble(config, seeds, root, cell=cell)
    return root


def bundle_of(root, cell):
    return next(p for p in root.iterdir() if p.name.endswith(cell))


def test_a_complete_collection_of_assembled_cells_passes_and_is_indexed(
    config, collection
):
    assert check_collection(config, collection, expected_core_sha=SHA) == []
    index = collection_index(config, collection)
    assert index["cells"] == 2 and index["runs_per_cell"] == 3


def problems_after(config, collection, cell, edit):
    bundle = bundle_of(collection, cell)
    edit(bundle / "logs" / "seeds")
    runner.write_checksums(bundle)
    return check_collection(config, collection, expected_core_sha=SHA)


def test_a_missing_or_extra_seed_file_is_reported(config, collection):
    problems = problems_after(
        config, collection, CELL, lambda d: (d / "test-1.log").unlink()
    )
    assert any("seeds/test-1.log is missing" in p for p in problems)
    problems = problems_after(
        config, collection, OTHER, lambda d: (d / "extra.txt").write_text("x")
    )
    assert any("seeds/extra.txt is not expected" in p for p in problems)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"core_sha": "f" * 40}, "core_sha differs"),
        ({"stable_sha": "e" * 40}, "stable_sha differs"),
        ({"environment": {"python": "2.7.0"}}, "environment differs"),
        (
            {"dataset_sha256": {FILES["train_images"]: "0" * 64}},
            "dataset_sha256 differs",
        ),
        ({"cell": "another-cell"}, "cell differs"),
        ({"study": "another-study"}, "study differs"),
        ({"seed": 5}, "seed differs"),
        ({"workflow": {"run_id": 5555}}, "another workflow run"),
        ({"workflow": {"run_attempt": 9}}, "run_attempt is not within"),
        ({"workflow": {"run_attempt": 0}}, "run_attempt is not within"),
    ],
)
def test_a_seed_execution_that_contradicts_its_bundle_is_reported(
    config, collection, changes, message
):
    def edit(directory):
        path = directory / "test-1.execution.json"
        execution = json.loads(path.read_text())
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(execution.get(key), dict):
                execution[key].update(value)
            else:
                execution[key] = value
        path.write_text(json.dumps(execution))

    problems = problems_after(config, collection, CELL, edit)
    assert any(message in p and "test-1" in p for p in problems), problems


def test_an_unreadable_seed_execution_is_reported(config, collection):
    problems = problems_after(
        config,
        collection,
        CELL,
        lambda d: (d / "test-2.execution.json").write_text("{nope"),
    )
    assert any("test-2.execution.json" in p for p in problems)
    problems = problems_after(
        config,
        collection,
        OTHER,
        lambda d: (d / "test-2.execution.json").write_text("[1]"),
    )
    assert any("must be an object" in p for p in problems)


# ------------------------------------------------------------------ the command line


def script(*args, check=True):
    return run_python(ROOT / "experiments" / "study.py", *args, check=check)


@pytest.fixture
def study_file(raw, tmp_path, monkeypatch):
    path = tmp_path / "tiny-study.json"
    path.write_text(json.dumps(raw))
    for key, value in github_environment().items():
        monkeypatch.setenv(key, value)
    return path


def test_the_workflow_data_flow_end_to_end_through_the_commands(
    study_file, data_dir, tmp_path
):
    seeds = tmp_path / "seeds"
    for cell in (CELL, OTHER):
        for role, seed in SEEDS:
            script(
                "run-seed", "--config", study_file, "--cell", cell, "--role", role,
                "--seed", str(seed), "--output", seeds / seed_dir(role, seed, cell),
                "--data-dir", data_dir, "--no-download",
            )  # fmt: skip
    out = tmp_path / "bundles"
    result = script(
        "assemble", "--config", study_file, "--seeds", seeds, "--output", out
    )
    assert "assembled 2 of 2 cells" in result.stdout
    checked = script(
        "check-collection", "--config", study_file, "--root", out, "--core-sha", SHA,
        "--index-output", tmp_path / "index.json",
    )  # fmt: skip
    assert "collection complete: 2 cells" in checked.stdout
    assert sorted(p.name for p in out.iterdir()) == [
        f"core-results-{SHA[:12]}-4242-{CELL}",
        f"core-results-{SHA[:12]}-4242-{OTHER}",
    ]


def test_assemble_writes_the_complete_cells_and_names_what_is_missing(
    study_file, data_dir, tmp_path
):
    seeds = tmp_path / "seeds"
    for cell, skipped in ((CELL, None), (OTHER, ("test", 2))):
        for role, seed in SEEDS:
            if (role, seed) == skipped:
                continue
            script(
                "run-seed", "--config", study_file, "--cell", cell, "--role", role,
                "--seed", str(seed), "--output", seeds / seed_dir(role, seed, cell),
                "--data-dir", data_dir, "--no-download",
            )  # fmt: skip
    out = tmp_path / "bundles"
    result = script(
        "assemble",
        "--config",
        study_file,
        "--seeds",
        seeds,
        "--output",
        out,
        check=False,
    )
    assert result.returncode != 0
    assert f"cell {OTHER}: missing test seed 2" in result.stderr
    assert "assembled 1 of 2 cells" in result.stdout
    assert [p.name for p in out.iterdir()] == [f"core-results-{SHA[:12]}-4242-{CELL}"]
    broken = script(
        "check-collection",
        "--config",
        study_file,
        "--root",
        out,
        "--core-sha",
        SHA,
        check=False,
    )
    assert (
        broken.returncode != 0 and "no bundle" in broken.stderr
    )  # an incomplete study never passes


def test_run_seed_refuses_a_role_or_seed_the_study_does_not_plan(
    study_file, data_dir, tmp_path
):
    result = script(
        "run-seed", "--config", study_file, "--cell", CELL, "--role", "test", "--seed", "0",
        "--output", tmp_path / "x", "--data-dir", data_dir, "--no-download", check=False,
    )  # fmt: skip
    assert result.returncode != 0 and "not a test seed" in result.stderr
    bad = script(
        "run-seed", "--config", study_file, "--cell", CELL, "--role", "other", "--seed", "0",
        "--output", tmp_path / "y", check=False,
    )  # fmt: skip
    assert bad.returncode != 0 and "invalid choice" in bad.stderr


# ------------------------------------------------------------------ planning


def test_the_job_list_and_its_chunks_cover_every_seed_once(config):
    jobs = seed_jobs(config)
    assert jobs == [
        {"cell": cell, "role": role, "seed": seed}
        for cell in config.cell_ids
        for role, seed in SEEDS
    ]
    for size, chunks in ((256, 3), (4, 3), (2, 4), (6, 1)):
        parts = chunk_jobs(jobs, size=size, chunks=chunks)
        assert len(parts) == chunks and all(len(p) <= size for p in parts)
        assert [j for p in parts for j in p] == jobs
    with pytest.raises(ValueError, match="needs another run job"):
        chunk_jobs(jobs, size=2, chunks=2)
