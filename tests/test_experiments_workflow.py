# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``experiments.yml`` is manual, read-only and consistent with the code it calls.

The workflow is read, never run: nothing here dispatches it or contacts GitHub.
"""

import re
from pathlib import Path

import pytest
from script_runner import run_python

from polynomial_cl.study import load_config
from polynomial_cl.study.collection import _artifact_cell

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
TEXT = (WORKFLOWS / "experiments.yml").read_text(encoding="utf-8")
CONFIGS = sorted((ROOT / "configs").glob("*.json"))

yaml = pytest.importorskip("yaml")
WORKFLOW = yaml.safe_load(TEXT)
TRIGGERS = WORKFLOW.get("on", WORKFLOW.get(True))


def steps(job):
    return WORKFLOW["jobs"][job]["steps"]


def commands(job):
    return "\n".join(s.get("run", "") for s in steps(job))


# ------------------------------------------------------------------ manual and read-only


def test_the_only_trigger_is_a_manual_dispatch():
    assert list(TRIGGERS) == ["workflow_dispatch"]
    for forbidden in (
        "push:",
        "pull_request",
        "schedule:",
        "workflow_run",
        "repository_dispatch",
        "issues:",
        "release:",
    ):
        assert forbidden not in TEXT, forbidden


def test_the_study_choices_are_exactly_the_shipped_studies():
    options = TRIGGERS["workflow_dispatch"]["inputs"]["study"]["options"]
    assert sorted(options) == [p.stem for p in CONFIGS]
    assert options[0] == "primary-comparison"  # the default choice
    assert TRIGGERS["workflow_dispatch"]["inputs"]["study"]["type"] == "choice"


def test_permissions_are_read_only_and_there_are_no_secrets():
    assert WORKFLOW["permissions"] == {"contents": "read"}
    for job in WORKFLOW["jobs"].values():
        assert "permissions" not in job  # no job widens them
    for forbidden in (
        "secrets.",
        "contents: write",
        "pull-requests: write",
        "GITHUB_TOKEN",
    ):
        assert forbidden not in TEXT, forbidden


def test_nothing_is_committed_pushed_or_published():
    for forbidden in (
        "git push",
        "git commit",
        "gh release",
        "gh pr",
        "gh api",
        "curl ",
    ):
        assert forbidden not in TEXT, forbidden


def test_user_input_is_never_interpolated_into_a_shell_command():
    for job in WORKFLOW["jobs"]:
        for step in steps(job):
            assert "${{" not in step.get("run", ""), step["run"]


# ------------------------------------------------------------------ pinning and environment


def test_every_action_is_pinned_to_a_version_or_a_commit():
    used = re.findall(r"uses:\s*(\S+)", TEXT)
    assert used
    for action in used:
        name, _, ref = action.partition("@")
        assert re.fullmatch(r"v\d+(\.\d+){0,2}|[0-9a-f]{40}", ref), action
        assert name.startswith("actions/"), action


def test_actions_are_the_known_set():
    used = {a.partition("@")[0] for a in re.findall(r"uses:\s*(\S+)", TEXT)}
    assert used == {
        "actions/checkout",
        "actions/setup-python",
        "actions/upload-artifact",
        "actions/download-artifact",
    }


def test_the_blas_thread_count_is_pinned_before_python_starts():
    assert WORKFLOW["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert WORKFLOW["env"]["OMP_NUM_THREADS"] == "1"
    assert WORKFLOW["env"]["MKL_NUM_THREADS"] == "1"


def test_every_job_has_a_timeout_and_python_312():
    for name, job in WORKFLOW["jobs"].items():
        assert isinstance(job["timeout-minutes"], int), name
        setups = [
            s
            for s in job["steps"]
            if s.get("uses", "").startswith("actions/setup-python")
        ]
        assert [s["with"]["python-version"] for s in setups] == ["3.12"], name


# ------------------------------------------------------------------ structure


def test_jobs_are_plan_then_run_then_collect():
    jobs = WORKFLOW["jobs"]
    assert list(jobs) == ["plan", "run", "collect"]
    assert jobs["run"]["needs"] == "plan"
    assert jobs["collect"]["needs"] == ["plan", "run"]
    assert (
        "cancelled()" in jobs["collect"]["if"]
    )  # a failed cell is reported, not hidden
    assert jobs["run"]["strategy"]["fail-fast"] is False
    assert (
        jobs["run"]["strategy"]["matrix"]["cell"]
        == "${{ fromJSON(needs.plan.outputs.cells) }}"
    )


def test_the_plan_checks_the_data_before_any_cell_starts():
    text = commands("plan")
    assert text.index("verify-data") < text.index("plan --config")


def test_each_cell_checks_the_revision_and_the_pin_before_it_runs():
    text = commands("run")
    assert 'git rev-parse HEAD)" = "$GITHUB_SHA"' in text
    assert text.index("stable_sha") < text.index("run-cell")


def test_each_cell_uploads_one_artifact_and_fails_if_it_is_empty():
    uploads = [
        s for s in steps("run") if s.get("uses", "").startswith("actions/upload")
    ]
    assert len(uploads) == 1
    options = uploads[0]["with"]
    assert options["if-no-files-found"] == "error"
    assert options["name"] == "${{ steps.name.outputs.artifact }}"


def test_the_collection_downloads_every_bundle_and_checks_it_against_the_study():
    download = next(
        s for s in steps("collect") if s.get("uses", "").startswith("actions/download")
    )
    assert download["with"]["pattern"] == "core-results-*"
    assert "merge-multiple" not in download["with"]  # one folder per artifact
    text = commands("collect")
    assert "check-collection" in text and '--core-sha "$GITHUB_SHA"' in text
    index = next(
        s
        for s in steps("collect")
        if s.get("name") == "Upload the index of the collection"
    )
    assert not index["with"]["name"].startswith(
        "core-results-"
    )  # not mistaken for a bundle


def test_the_workflow_runs_only_commands_the_cli_has():
    called = set(re.findall(r"experiments/study\.py\s+([a-z-]+)", TEXT))
    helptext = run_python(ROOT / "experiments" / "study.py", "--help").stdout
    assert called == {"verify-data", "plan", "run-cell", "check-collection"}
    for command in called:
        assert command in helptext


def test_the_workflow_passes_options_the_commands_accept():
    for command, options in (
        ("verify-data", ["--config", "--data-dir", "--no-download"]),
        ("plan", ["--config", "--github-output"]),
        ("run-cell", ["--config", "--cell", "--output", "--allow-local"]),
        ("check-collection", ["--config", "--root", "--core-sha", "--index-output"]),
    ):
        helptext = run_python(
            ROOT / "experiments" / "study.py", command, "--help"
        ).stdout
        used = re.findall(rf"study\.py\s+{command}\b([^\n]*(?:\n\s+--[^\n]*)*)", TEXT)
        for flag in re.findall(r"--[a-z-]+", " ".join(used)):
            assert flag in helptext, (command, flag)
        for flag in options:
            assert flag in helptext


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_artifact_names_carry_the_cell_the_collection_looks_for(path):
    for cell in load_config(path).cell_ids:
        name = f"core-results-{'0123456789ab'}-4242-{cell}"
        assert _artifact_cell(name) == cell
        assert re.fullmatch(r"[A-Za-z0-9._-]+", name), name  # a legal artifact name
        assert len(name) < 100


def test_the_artifact_name_in_the_workflow_is_bundle_directory_plus_cell():
    text = commands("run")
    assert 'echo "artifact=$bundle-$CELL"' in text
    assert (
        "core-results-" not in text
    )  # the prefix comes from the bundle directory itself
