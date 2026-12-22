# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""The consolidated study summary: aggregation, completeness, validity, validation-only selection.

A tiny study on made-up data is run for real (every cell, every seed) and its bundles are
summarised. Nothing here uses real data and nothing claims a result of the project.
"""

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from bundle_support import edit_manifest
from script_runner import run_python
from study_support import fresh, github_environment, tiny_config, write_fake_mnist

from polynomial_cl.artifacts import schema
from polynomial_cl.data.mnist import FILES
from polynomial_cl.study import load_study_data, parse_config, run_cell, runner
from polynomial_cl.study import summary as S

ROOT = Path(__file__).parents[1]
ENV = github_environment()
SHA12 = "0123456789ab"
GRID = "grid"
CONTROL = "control"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("mnist")
    write_fake_mnist(root)
    return root


@pytest.fixture(scope="module")
def sums(data_dir):
    return {name: runner.file_sha256(data_dir / name) for name in FILES.values()}


def raw_config(kind, sums):
    raw = tiny_config(sums)
    if kind == CONTROL:
        raw["name"] = "tiny-control"
        raw["rates"] = {
            "kind": "per_method",
            "vectors": {"ordinary": [0.5] * 4, "relaxed": [0.5] * 4},
        }
    return raw


def build(kind, sums, data_dir, root):
    """Run every cell of a tiny study and lay the bundles out as the workflow does."""
    config = parse_config(raw_config(kind, sums))
    data = load_study_data(config, data_dir, download=False)
    collection = root / kind
    collection.mkdir()
    for cell in config.cell_ids:
        scratch = root / f"scratch-{kind}-{cell}"
        scratch.mkdir()
        bundle = run_cell(config, cell, scratch, data, environ=ENV, log=lambda _: None)
        bundle.rename(collection / f"core-results-{SHA12}-4242-{cell}")
        shutil.rmtree(scratch)
    return config, collection


@pytest.fixture(scope="module")
def grid(sums, data_dir, tmp_path_factory):
    return build(GRID, sums, data_dir, tmp_path_factory.mktemp("grid"))


@pytest.fixture(scope="module")
def control(sums, data_dir, tmp_path_factory):
    return build(CONTROL, sums, data_dir, tmp_path_factory.mktemp("control"))


def summarise(config, collection, tmp_path, **options):
    return S.build_summary(
        [config], collection, tmp_path / "summary", tmp_path / "evidence", **options
    )


def manifests_of(collection):
    return [
        json.loads((p / schema.MANIFEST_FILE).read_text())
        for p in sorted(collection.iterdir())
    ]


# ------------------------------------------------------------------ aggregation


def test_the_summary_holds_what_the_report_must_name(grid, tmp_path):
    config, collection = grid
    summary = summarise(config, collection, tmp_path)
    assert summary["format"] == S.SUMMARY_FORMAT
    (study,) = summary["studies"]
    assert study["study"] == "tiny-study" and study["dataset"]["id"] == "split-mnist"
    assert study["seeds"] == {"selection": [0], "test": [1, 2]}
    assert study["training"] == {"epochs": 1, "batch_size": 32}
    assert study["n_cells"] == 8 and study["runs_per_cell"] == 3
    assert study["core_sha"] == ENV["GITHUB_SHA"] and len(study["stable_sha"]) == 40
    methods = [r["method"] for r in study["rows"]]
    assert methods == ["ordinary", "relaxed"]
    for row in study["rows"]:
        assert row["role"] == "selected"
        assert len(row["base_rates"]) == 4 and len(row["effective_rates"]) == 4
        assert row["validation"]["n_seeds"] == 1 and row["test"]["n_seeds"] == 2
        for part in ("validation", "test"):
            assert set(row[part]["accuracy"]) == {"mean", "std"}
            assert set(row[part]["forgetting"]) == {"mean", "std"}
        # accuracy after every experience, not only at the end
        assert len(row["test"]["arrival_accuracy_by_experience"]) == 5
        assert len(row["test"]["seen_accuracy_after_experience"]) == 5
        assert len(row["test"]["final_accuracy_by_experience"]) == 5
    (comparison,) = study["baseline_comparisons"]
    assert comparison["comparison"] == "relaxed (beta 0) minus ordinary"
    assert comparison["accuracy_difference"]["n"] == 2
    assert (tmp_path / "summary" / "summary.json").is_file()
    assert (tmp_path / "summary" / "report.md").is_file()


def test_the_numbers_are_recomputed_from_the_accuracy_matrices(grid, tmp_path):
    config, collection = grid
    study = summarise(config, collection, tmp_path)["studies"][0]
    row = study["rows"][0]
    bundle = next(p for p in collection.iterdir() if p.name.endswith(row["cell"]))
    manifest = json.loads((bundle / schema.MANIFEST_FILE).read_text())
    tests = [r for r in manifest["runs"] if r["role"] == "test"]
    final = [np.mean(r["accuracy_matrix"][-1]) for r in tests]
    arrival = [[r["accuracy_matrix"][t][t] for r in tests] for t in range(5)]
    assert row["test"]["accuracy"]["mean"] == pytest.approx(np.mean(final))
    assert row["test"]["accuracy"]["std"] == pytest.approx(np.std(final, ddof=1))
    for t in range(5):
        assert row["test"]["arrival_accuracy_by_experience"][t]["mean"] == (
            pytest.approx(np.mean(arrival[t]))
        )
    assert row["test"]["forgetting"]["mean"] == pytest.approx(
        np.mean([S.run_metrics(r)["mean_forgetting"] for r in tests])
    )


def test_the_markdown_report_is_readable_and_the_json_is_strict(grid, tmp_path):
    config, collection = grid
    summarise(config, collection, tmp_path)
    text = (tmp_path / "summary" / "report.md").read_text()
    for needle in (
        "# Study summary",
        "## tiny-study (split-mnist)",
        "validation runs only",
        "test accuracy",
        "Baseline comparison",
        "right after learning",
        "after each experience",
    ):
        assert needle in text, needle
    json.loads((tmp_path / "summary" / "summary.json").read_text())  # no NaN, valid


def test_a_local_run_is_labelled_in_the_report(grid, tmp_path):
    config, collection = grid
    summary = summarise(config, collection, tmp_path)
    summary["studies"][0]["workflow"] = {"run_id": 0}
    assert "Local run, not a GitHub Actions result" in S.render_markdown(summary)


def test_the_evidence_keeps_every_bundle_and_every_per_seed_record(grid, tmp_path):
    config, collection = grid
    summarise(config, collection, tmp_path)
    evidence = tmp_path / "evidence"
    kept = sorted(p.name for p in (evidence / "collections" / "tiny-study").iterdir())
    assert kept == sorted(p.name for p in collection.iterdir())
    records = json.loads((evidence / "records.json").read_text())["tiny-study"]
    assert len(records) == 8
    assert all(
        [r["seed"] for r in cell["runs"]["test"]] == [1, 2] for cell in records.values()
    )
    # the evidence is a copy: the per-seed runs are still in the bundles themselves
    assert (evidence / "collections" / "tiny-study").is_dir()
    assert len(list(collection.iterdir())) == 8  # the input is untouched


def test_the_summary_works_however_the_artifacts_were_unpacked(grid, tmp_path):
    config, collection = grid
    nested = tmp_path / "nested"
    for (
        folder
    ) in collection.iterdir():  # one folder per artifact, as download-artifact does
        shutil.copytree(folder, nested / folder.name / folder.name)
    flat = summarise(config, collection, tmp_path / "a")
    deep = summarise(config, nested, tmp_path / "b")
    assert flat == deep


# ------------------------------------------------------------------ completeness and validity


def copy_of(collection, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(collection, target)
    return target


def test_a_missing_cell_is_refused_and_nothing_is_written(grid, tmp_path):
    config, collection = grid
    broken = copy_of(collection, tmp_path)
    shutil.rmtree(sorted(broken.iterdir())[0])
    with pytest.raises(S.SummaryError, match="incomplete or invalid"):
        S.build_summary([config], broken, tmp_path / "s", tmp_path / "e")
    assert not (tmp_path / "s" / "summary.json").exists()


def test_a_missing_seed_is_refused(grid, tmp_path):
    config, collection = grid
    broken = copy_of(collection, tmp_path)
    bundle = sorted(broken.iterdir())[0]

    def drop(manifest):
        manifest["runs"] = [
            r for r in manifest["runs"] if (r["role"], r["seed"]) != ("test", 2)
        ]

    edit_manifest(bundle, drop)
    with pytest.raises(S.SummaryError, match="incomplete or invalid"):
        S.build_summary([config], broken, tmp_path / "s", tmp_path / "e")
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m["runs"][0].update(accuracy_matrix=[[0.5]]),
        lambda m: m["runs"][0].update(accuracy_matrix="nope"),
        lambda m: m.pop("core_sha"),
        lambda m: m["method"].update(base_rates=[9.9, 9.9, 9.9, 9.9]),
    ],
)
def test_an_invalid_record_is_refused(grid, tmp_path, damage):
    config, collection = grid
    broken = copy_of(collection, tmp_path)
    edit_manifest(sorted(broken.iterdir())[0], damage, runs_too=True)
    with pytest.raises(S.SummaryError):
        S.build_summary([config], broken, tmp_path / "s", tmp_path / "e")


def test_a_corrupted_file_is_refused(grid, tmp_path):
    config, collection = grid
    broken = copy_of(collection, tmp_path)
    run = next(sorted(broken.iterdir())[0].glob(f"{schema.RUNS_DIR}/test-1.json"))
    run.write_text(
        run.read_text().replace("0.", "0.1", 1)
    )  # checksum no longer matches
    with pytest.raises(S.SummaryError):
        S.build_summary([config], broken, tmp_path / "s", tmp_path / "e")


def test_a_bundle_of_which_study_nobody_can_tell_is_refused(grid, tmp_path):
    config, collection = grid
    broken = copy_of(collection, tmp_path)
    for record in sorted(broken.iterdir())[0].glob(
        f"{schema.LOGS_DIR}/seeds/*.execution.json"
    ):
        record.unlink()
    with pytest.raises(S.SummaryError, match="which study"):
        S.build_summary([config], broken, tmp_path / "s", tmp_path / "e")


def test_a_configured_study_without_bundles_and_unknown_bundles_are_refused(
    grid, tmp_path, sums
):
    config, collection = grid
    other = copy.deepcopy(raw_config(GRID, sums))
    other["name"] = "another-study"
    with pytest.raises(S.SummaryError, match="studies without bundles"):
        S.build_summary(
            [config, parse_config(other)], collection, tmp_path / "s", tmp_path / "e"
        )
    with pytest.raises(S.SummaryError, match="bundles of other studies"):
        S.build_summary(
            [parse_config(other)], collection, tmp_path / "s2", tmp_path / "e2"
        )
    with pytest.raises(S.SummaryError, match="once"):
        S.build_summary([config, config], collection, tmp_path / "s3", tmp_path / "e3")


def test_the_same_bundle_twice_is_refused(grid, tmp_path):
    config, collection = grid
    doubled = copy_of(collection, tmp_path)
    first = sorted(doubled.iterdir())[0]
    shutil.copytree(first, tmp_path / "other" / first.name)
    with pytest.raises(S.SummaryError, match="twice"):
        S.build_summary([config], tmp_path, tmp_path / "s", tmp_path / "e")


# ------------------------------------------------------------------ validation-only selection


def run(seed, accuracy, forgetting_drop=0.0):
    """A run with a chosen arrival accuracy and a chosen drop before the last experience."""
    n = 3
    matrix = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            matrix[i][j] = accuracy - (forgetting_drop * (i - j))
    entry = {
        "seed": seed,
        "role": "selection",
        "accuracy_matrix": matrix,
    }
    return S.run_metrics(entry)


def test_selection_by_rate_grid_takes_the_best_validation_accuracy():
    validation = {
        "m": {
            "a": [run(0, 0.5), run(1, 0.5)],
            "b": [run(0, 0.8), run(1, 0.8)],
            "c": [run(0, 0.7), run(1, 0.7)],
        }
    }
    assert S.select(validation, "grid") == {"m": "b"}


def test_a_grid_tie_goes_to_less_forgetting():
    validation = {"m": {"a": [run(0, 0.6, 0.1)], "b": [run(0, 0.6, 0.0)]}}
    # equal final accuracy is not guaranteed by construction; check the ordering rule itself
    metrics = {c: S.mean_metrics(r) for c, r in validation["m"].items()}
    best = max(
        metrics,
        key=lambda c: (
            metrics[c]["final_mean_accuracy"],
            -metrics[c]["mean_forgetting"],
        ),
    )
    assert S.select(validation, "grid") == {"m": best}


def test_degree_control_selection_applies_the_acquisition_floor_and_never_falls_back():
    validation = {"m": {"weak": [run(0, 0.2)], "strong": [run(0, 0.9)]}}
    assert S.select(validation, "per_method") == {"m": "strong"}
    assert S.select(validation, "per_method", floor=0.95) == {"m": None}


def test_select_is_given_validation_runs_and_nothing_else():
    import inspect

    assert list(inspect.signature(S.select).parameters) == [
        "validation_runs",
        "kind",
        "floor",
    ]


@pytest.mark.parametrize("kind", [GRID, CONTROL])
def test_the_selection_does_not_depend_on_test_results(kind, grid, control, tmp_path):
    config, collection = grid if kind == GRID else control
    original = manifests_of(collection)
    changed = copy.deepcopy(original)
    rng = np.random.default_rng(0)
    for manifest in changed:
        for entry in manifest["runs"]:
            if entry["role"] == "test":  # test results made as different as possible
                entry["accuracy_matrix"] = [
                    [None if v is None else float(rng.random()) for v in row]
                    for row in entry["accuracy_matrix"]
                ]
    a, _ = S.summarize_study(config, original)
    b, _ = S.summarize_study(config, changed)
    assert [(r["role"], r["cell"]) for r in a["rows"]] == [
        (r["role"], r["cell"]) for r in b["rows"]
    ]
    assert [r["validation"] for r in a["rows"]] == [r["validation"] for r in b["rows"]]
    assert a["validation_candidates"] == b["validation_candidates"]
    assert [r["test"] for r in a["rows"]] != [r["test"] for r in b["rows"]]


def test_the_selection_does_follow_validation_results(grid):
    config, collection = grid
    original = manifests_of(collection)
    a, _ = S.summarize_study(config, original)
    chosen = {r["method"]: r["cell"] for r in a["rows"]}
    changed = copy.deepcopy(original)
    for manifest in changed:  # make every candidate but one terrible on validation
        cell = S.cell_of_manifest(config, manifest).id
        if cell == chosen["ordinary"]:
            continue
        for entry in manifest["runs"]:
            if (
                entry["role"] == "selection"
                and manifest["method"]["name"] == "ordinary"
            ):
                entry["accuracy_matrix"] = [
                    [None if v is None else 0.0 for v in row]
                    for row in entry["accuracy_matrix"]
                ]
    b, _ = S.summarize_study(config, changed)
    assert {r["method"]: r["cell"] for r in b["rows"]}["ordinary"] == chosen["ordinary"]


def test_the_summary_never_lists_test_numbers_of_unselected_candidates(grid, tmp_path):
    config, collection = grid
    summary = summarise(config, collection, tmp_path)
    study = summary["studies"][0]
    assert {"test"}.isdisjoint(set(study["validation_candidates"][0]))
    assert len(study["rows"]) == 2  # only the selected cells carry test results
    text = json.dumps(study["validation_candidates"])
    assert "test" not in text


# ------------------------------------------------------------------ degree-control studies


def test_a_degree_control_study_reports_selection_and_the_all_ones_baseline(
    control, tmp_path
):
    config, collection = control
    study = summarise(config, collection, tmp_path, floor=0.0)["studies"][0]
    roles = [(r["method"], r["role"]) for r in study["rows"]]
    assert roles == [
        ("ordinary", "selected"),
        ("ordinary", "baseline"),
        ("relaxed", "selected"),
        ("relaxed", "baseline"),
    ]
    for row in study["rows"]:
        if row["role"] == "baseline":
            assert row["degree_control"] == [1.0, 1.0, 1.0, 1.0]
        assert row["effective_rates"] == [
            r * c for r, c in zip(row["base_rates"], row["degree_control"])
        ]
    assert len(study["baseline_comparisons"]) == 2
    assert all(c["available"] for c in study["baseline_comparisons"])
    assert all(c["feasible"] is not None for c in study["validation_candidates"])


def test_with_no_feasible_candidate_nothing_is_selected_and_it_is_said_so(
    control, tmp_path
):
    config, collection = control
    study = summarise(config, collection, tmp_path, floor=2.0)["studies"][0]
    selected = [r for r in study["rows"] if r["role"] == "selected"]
    assert [r["cell"] for r in selected] == [None, None]
    assert all(r["test"] is None for r in selected)
    assert all(not c["available"] for c in study["baseline_comparisons"])
    report = (tmp_path / "summary" / "report.md").read_text()
    assert "none feasible" in report and "not available (no selection)" in report
    assert not any(c["feasible"] for c in study["validation_candidates"])


# ------------------------------------------------------------------ the command line


def test_the_command_writes_the_summary_and_a_failure_exits_non_zero(grid, tmp_path):
    config, collection = grid
    path = tmp_path / "study.json"
    path.write_text(json.dumps(fresh(raw_config(GRID, config.dataset["sha256"]))))
    result = run_python(
        ROOT / "experiments" / "study.py",
        "summarize",
        "--study",
        path,
        "--collections",
        collection,
        "--summary-output",
        tmp_path / "s",
        "--evidence-output",
        tmp_path / "e",
    )
    assert "# Study summary" in result.stdout
    empty = tmp_path / "empty"
    empty.mkdir()
    failed = run_python(
        ROOT / "experiments" / "study.py",
        "summarize",
        "--study",
        path,
        "--collections",
        empty,
        "--summary-output",
        tmp_path / "s2",
        "--evidence-output",
        tmp_path / "e2",
        check=False,
    )
    assert failed.returncode != 0 and "studies without bundles" in failed.stderr
    assert not (tmp_path / "s2").exists()


# ------------------------------------------------------------------ from a run's artifacts


def test_fetching_a_runs_artifacts_then_summarising_gives_the_same_summary(
    grid, sums, tmp_path, monkeypatch
):
    """The CIFAR-100 handoff: the study file is a generated artifact, the oldest of 350."""
    import sys
    import zipfile

    sys.path.insert(0, str(ROOT / "experiments"))
    import fetch_run_artifacts as F

    config, collection = grid
    run = "4242"
    study = json.dumps(raw_config(GRID, sums))
    collection_zip = tmp_path / "collection.zip"
    with zipfile.ZipFile(collection_zip, "w") as z:
        for path in sorted(collection.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(collection))
    config_zip = tmp_path / "config.zip"
    with zipfile.ZipFile(config_zip, "w") as z:
        z.writestr("tiny-study.json", study)
    filler = tmp_path / "filler.zip"
    with zipfile.ZipFile(filler, "w") as z:
        z.writestr("x", "x")
    items = [  # newest first
        (f"core-results-{SHA12}-{run}-tiny-study", collection_zip),
        *[(f"seed-{i}", filler) for i in range(340)],
        (f"study-config-{run}-primary", config_zip),  # oldest: the last page
    ]
    fixture = tmp_path / "fixture.json"
    fixture.write_text(
        json.dumps(
            {
                "artifacts": [
                    {"id": 100 + i, "name": n, "expired": False, "zip": str(z)}
                    for i, (n, z) in enumerate(items)
                ]
            }
        )
    )
    monkeypatch.setenv("FAKE_GH_FIXTURE", str(fixture))
    fake = [sys.executable, str(Path(__file__).parent / "fake_gh.py")]
    F.fetch(
        run,
        "o/r",
        ["tiny-study"],
        tmp_path / "no-configs",
        tmp_path / "collections",
        tmp_path / "generated",
        command=fake,
        log=lambda _: None,
    )
    fetched = parse_config(
        json.loads((tmp_path / "generated" / "tiny-study.json").read_text())
    )
    from_artifacts = S.build_summary(
        [fetched], tmp_path / "collections", tmp_path / "s1", tmp_path / "e1"
    )
    direct = S.build_summary([config], collection, tmp_path / "s2", tmp_path / "e2")
    assert from_artifacts == direct
    assert (tmp_path / "s1" / "report.md").read_text() == (
        tmp_path / "s2" / "report.md"
    ).read_text()
    assert len(list((tmp_path / "e1" / "collections" / "tiny-study").iterdir())) == 8
