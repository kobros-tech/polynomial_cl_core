# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``experiments.yml`` is manual, read-only and consistent with the code it calls.

The workflow is read, never run: nothing here dispatches it or contacts GitHub.
"""

import json
import re
from pathlib import Path

import pytest
from script_runner import run_python

from polynomial_cl.study import chunk_jobs, load_config, seed_jobs
from polynomial_cl.study.collection import _artifact_cell
from polynomial_cl.study.plan import CHUNKS, MATRIX_LIMIT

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


def test_every_action_is_pinned_to_a_commit_with_its_version_in_a_comment():
    lines = [ln for ln in TEXT.splitlines() if re.search(r"\buses:", ln)]
    assert lines
    for line in lines:
        match = re.fullmatch(
            r"\s*(?:-\s+)?uses:\s+(\S+)@([0-9a-f]{40})\s+#\s+v\d+\.\d+\.\d+", line
        )
        assert match, line  # a tag or a branch can move; a commit cannot
        assert match.group(1).startswith("actions/"), line


def test_actions_are_the_known_set_and_each_has_one_revision():
    used = re.findall(r"uses:\s*(\S+)@([0-9a-f]{40})", TEXT)
    assert {name for name, _ in used} == {
        "actions/checkout",
        "actions/setup-python",
        "actions/upload-artifact",
        "actions/download-artifact",
        "actions/cache",
        "actions/cache/restore",
    }
    revisions = {}
    for name, sha in used:
        revisions.setdefault(name.split("/")[1], set()).add(sha)
    assert all(
        len(shas) == 1 for shas in revisions.values()
    )  # cache and cache/restore agree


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

RUN_JOBS = ("run-0", "run-1", "run-2")


def test_jobs_are_plan_then_seed_jobs_then_collect():
    jobs = WORKFLOW["jobs"]
    assert list(jobs) == ["plan", *RUN_JOBS, "collect"]
    assert len(RUN_JOBS) == CHUNKS
    for index, name in enumerate(RUN_JOBS):
        job = jobs[name]
        assert job["needs"] == "plan"
        assert job["if"] == f"${{{{ needs.plan.outputs.chunk{index} != '[]' }}}}"
        assert job["strategy"]["fail-fast"] is False  # one failed seed stops no other
        assert job["strategy"]["matrix"] == {
            "include": f"${{{{ fromJSON(needs.plan.outputs.chunk{index}) }}}}"
        }
    collect = jobs["collect"]
    assert collect["needs"] == ["plan", *RUN_JOBS]
    # collect runs when seed jobs failed (so the missing seeds are named), not when cancelled
    assert collect["if"] == "${{ !cancelled() && needs.plan.result == 'success' }}"


def test_the_plan_publishes_every_chunk_the_run_jobs_read():
    outputs = WORKFLOW["jobs"]["plan"]["outputs"]
    for index in range(CHUNKS):
        assert outputs[f"chunk{index}"] == f"${{{{ steps.plan.outputs.chunk{index} }}}}"
    assert {"cells", "count", "seeds"} <= set(outputs)


def test_the_three_run_jobs_are_the_same_job_over_different_chunks():
    def normalised(name):
        job = json.dumps(WORKFLOW["jobs"][name], sort_keys=True)
        return re.sub(r"chunk\d", "chunkN", job)

    assert normalised("run-0") == normalised("run-1") == normalised("run-2")


def test_the_plan_checks_the_data_before_any_seed_starts():
    text = commands("plan")
    assert text.index("verify-data") < text.index("plan --config")


def test_each_seed_job_checks_the_revision_and_the_pin_before_it_runs():
    for name in RUN_JOBS:
        text = commands(name)
        assert 'git rev-parse HEAD)" = "$GITHUB_SHA"' in text
        assert text.index("stable_sha") < text.index("run-seed")


def test_each_seed_job_runs_one_seed_from_its_matrix_entry_through_the_environment():
    for name in RUN_JOBS:
        job = WORKFLOW["jobs"][name]
        assert job["env"] == {
            "CELL": "${{ matrix.cell }}",
            "ROLE": "${{ matrix.role }}",
            "SEED": "${{ matrix.seed }}",
        }
        text = commands(name)
        assert '--cell "$CELL" --role "$ROLE" --seed "$SEED"' in text


def test_each_seed_uploads_its_own_record_and_fails_if_it_is_empty():
    for name in RUN_JOBS:
        uploads = [
            s for s in steps(name) if s.get("uses", "").startswith("actions/upload")
        ]
        assert len(uploads) == 1
        options = uploads[0]["with"]
        assert options["if-no-files-found"] == "error"
        assert options["path"] == "seed"
        # the attempt is in the name: a re-run never collides with an earlier record
        assert options["name"] == (
            "seed-${{ github.run_id }}-${{ github.run_attempt }}-"
            "${{ matrix.cell }}-${{ matrix.role }}-${{ matrix.seed }}"
        )


def test_the_seed_jobs_and_the_plan_share_one_dataset_cache():
    plan_cache = next(
        s for s in steps("plan") if s.get("uses", "").startswith("actions/cache@")
    )
    assert plan_cache["with"]["path"] == "data"
    for name in RUN_JOBS:
        restore = next(
            s
            for s in steps(name)
            if s.get("uses", "").startswith("actions/cache/restore")
        )
        assert restore["with"] == plan_cache["with"]  # same path, same key
    assert "inputs.study" in plan_cache["with"]["key"]


def test_the_collection_assembles_checks_and_uploads_one_complete_collection():
    download = next(
        s for s in steps("collect") if s.get("uses", "").startswith("actions/download")
    )
    assert download["with"]["pattern"] == "seed-${{ github.run_id }}-*"
    assert "merge-multiple" not in download["with"]  # one folder per seed record
    text = commands("collect")
    assert text.index("study.py assemble") < text.index("study.py check-collection")
    assert '--core-sha "$GITHUB_SHA"' in text
    uploads = {
        s["name"]: s
        for s in steps("collect")
        if s.get("uses", "").startswith("actions/upload")
    }
    collection = uploads["Upload the complete collection"]["with"]
    assert collection["name"] == "${{ steps.name.outputs.collection }}"
    assert collection["path"] == "bundles"
    assert "collection=core-results-${GITHUB_SHA::12}-${GITHUB_RUN_ID}" in text
    index = uploads["Upload the index of the collection"]["with"]
    assert not index["name"].startswith(
        "core-results-"
    )  # not mistaken for a collection
    for upload in (collection, index):
        assert upload["if-no-files-found"] == "error" and upload["retention-days"] == 90


def test_the_collection_is_uploaded_only_after_it_has_been_checked():
    names = [s.get("name", "") for s in steps("collect")]
    assert names.index("Check the collection against the study") < names.index(
        "Upload the complete collection"
    )
    for step in steps("collect"):
        assert "if" not in step  # no step is forced to run after a failure


def test_the_workflow_runs_only_commands_the_cli_has():
    called = set(re.findall(r"experiments/study\.py\s+([a-z-]+)", TEXT))
    helptext = run_python(ROOT / "experiments" / "study.py", "--help").stdout
    assert called == {"verify-data", "plan", "run-seed", "assemble", "check-collection"}
    for command in called:
        assert command in helptext


def test_the_workflow_passes_options_the_commands_accept():
    for command, options in (
        ("verify-data", ["--config", "--data-dir", "--no-download"]),
        ("plan", ["--config", "--github-output"]),
        (
            "run-seed",
            ["--config", "--cell", "--role", "--seed", "--output", "--allow-local"],
        ),
        ("assemble", ["--config", "--seeds", "--output", "--allow-local"]),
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


# ------------------------------------------------------------------ the shipped studies fit


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_seed_job_of_a_shipped_study_is_in_exactly_one_chunk_within_the_limit(
    path,
):
    config = load_config(path)
    jobs = seed_jobs(config)
    assert len(jobs) == len(config.cell_ids) * config.runs_per_cell
    chunks = chunk_jobs(jobs)
    assert len(chunks) == CHUNKS and all(len(c) <= MATRIX_LIMIT for c in chunks)
    flat = [job for chunk in chunks for job in chunk]
    assert flat == jobs  # in order, once each
    assert len({(j["cell"], j["role"], j["seed"]) for j in flat}) == len(jobs)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_artifact_names_are_legal_and_short_for_every_seed_and_cell(path):
    config = load_config(path)
    for job in seed_jobs(config):
        seed_name = f"seed-{10**11}-{9}-{job['cell']}-{job['role']}-{job['seed']}"
        assert re.fullmatch(r"[A-Za-z0-9._-]+", seed_name), seed_name
        assert len(seed_name) < 120
    for cell in config.cell_ids:
        name = f"core-results-{'0123456789ab'}-4242-{cell}"
        assert _artifact_cell(name) == cell
        assert re.fullmatch(r"[A-Za-z0-9._-]+", name), name
        assert len(name) < 100


# ------------------------------------------------------------------ the workflow is linted in CI


def test_every_workflow_is_linted_on_every_push_by_a_pinned_actionlint():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {
        hook["id"]: repo
        for repo in config["repos"]
        for hook in repo["hooks"]
        if repo["repo"] == "https://github.com/rhysd/actionlint"
    }
    assert set(hooks) == {"actionlint-docker"}
    assert re.fullmatch(r"[0-9a-f]{40}", hooks["actionlint-docker"]["rev"])  # a commit
    lint = yaml.safe_load((WORKFLOWS / "lint.yml").read_text())
    lint_triggers = lint.get("on", lint.get(True))
    assert {"push", "pull_request"} <= set(lint_triggers)
    runs = " ".join(s.get("run", "") for s in lint["jobs"]["pre-commit"]["steps"])
    assert "pre-commit run --all-files" in runs  # so the hook above runs in CI
