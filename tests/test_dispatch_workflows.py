# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``dispatch-studies.yml`` and ``cifar100-inspect.yml``: automatic, least-privilege, consistent.

``dispatch-studies.yml`` discovers the shipped studies, calls the reusable ``experiments.yml``
once per study and then the reusable ``summarize.yml``; ``cifar100-inspect.yml`` runs only when
something it measures changes. Both study workflows also have a manual trigger. The workflows
are read, never run: nothing here contacts GitHub. The one shell step that discovers the
studies is executed locally against a throwaway directory.
"""

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from script_runner import run_python

from polynomial_cl.data.registry import SPECS
from polynomial_cl.study import ConfigError, load_config, parse_config

ROOT = Path(__file__).parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
CONFIGS = sorted((ROOT / "configs").glob("*.json"))

yaml = pytest.importorskip("yaml")
ALL = (
    "tests",
    "lint",
    "notebooks",
    "experiments",
    "dispatch-studies",
    "cifar100-inspect",
    "cifar100-study",
    "summarize",
)
TEXTS = {name: (WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8") for name in ALL}
FLOWS = {name: yaml.safe_load(text) for name, text in TEXTS.items()}
NEW = ("dispatch-studies", "cifar100-inspect", "cifar100-study", "summarize")


def triggers(name):
    flow = FLOWS[name]
    return flow.get("on", flow.get(True))


def steps(name, job):
    return FLOWS[name]["jobs"][job].get("steps", [])


def path_matches(pattern, path):
    """GitHub's path filter: ``*`` stays inside a folder, ``**`` crosses folders."""
    regex = re.escape(pattern).replace(r"\*\*", "\0").replace(r"\*", "[^/]*")
    return re.fullmatch(regex.replace("\0", ".*"), path) is not None


def triggered_by(name, event, path):
    return any(path_matches(p, path) for p in triggers(name)[event]["paths"])


# ------------------------------------------------------------------ only the intended triggers

TRIGGERS = {
    "tests": {"push", "pull_request"},
    "lint": {"push", "pull_request"},
    "notebooks": {"push", "pull_request"},
    "experiments": {"workflow_call"},
    "dispatch-studies": {"push", "workflow_dispatch"},
    "cifar100-inspect": {"push", "pull_request"},
    "cifar100-study": {"push", "workflow_dispatch"},
    "summarize": {"workflow_call", "workflow_dispatch"},
}


@pytest.mark.parametrize("name", ALL)
def test_each_workflow_has_exactly_its_own_triggers(name):
    assert set(triggers(name)) == TRIGGERS[name]
    for forbidden in (
        "gh workflow run",
        "gh run ",
        "schedule:",
        "repository_dispatch",
        "workflow_run",
        "issues:",
        "release:",
    ):
        assert forbidden not in TEXTS[name], (name, forbidden)
    assert "github.event.inputs" not in TEXTS[name]
    if name not in (
        "experiments",
        "summarize",
    ):  # only the reusable workflows read inputs
        assert not re.search(r"\binputs\.", TEXTS[name]), name


@pytest.mark.parametrize("name", ["tests", "lint", "notebooks", "cifar100-inspect"])
def test_a_push_to_a_pull_request_branch_does_not_run_the_workflow_twice(name):
    # push is limited to main; the same commit on a branch is covered by its pull_request run
    assert triggers(name)["push"]["branches"] == ["main"]
    assert "pull_request" in triggers(name)


@pytest.mark.parametrize("name", ["dispatch-studies", "cifar100-study"])
def test_a_study_workflow_never_runs_on_a_pull_request(name):
    assert "pull_request" not in triggers(name)  # ~860 seed jobs per run
    assert triggers(name)["push"]["branches"] == ["main"]
    assert "workflow_dispatch" in triggers(name)  # and can be started by hand


@pytest.mark.parametrize("name", NEW)
def test_nothing_is_committed_pushed_or_published(name):
    for forbidden in (
        "git push",
        "git commit",
        "gh release",
        "gh pr",
        "gh api",
        "secrets.",
        "GH_TOKEN",
        "contents: write",
        "actions: write",
        "pull-requests: write",
    ):
        assert forbidden not in TEXTS[name], forbidden


@pytest.mark.parametrize("name", NEW)
def test_user_input_is_never_interpolated_into_a_shell_command(name):
    for job in FLOWS[name]["jobs"]:
        for step in steps(name, job):
            assert "${{" not in step.get("run", ""), step["run"]


@pytest.mark.parametrize("name", NEW)
def test_every_action_is_pinned_to_a_commit_and_from_the_known_set(name):
    lines = [ln for ln in TEXTS[name].splitlines() if re.search(r"\buses:", ln)]
    assert lines
    used = []
    for line in lines:
        if re.fullmatch(r"\s*uses:\s+\./\.github/workflows/[a-z0-9-]+\.yml", line):
            continue  # a local reusable workflow runs at the caller's own commit
        match = re.fullmatch(
            r"\s*(?:-\s+)?uses:\s+(\S+)@([0-9a-f]{40})\s+#\s+v\d+\.\d+\.\d+", line
        )
        assert match, line  # a tag can move; a commit cannot
        used.append(match.group(1))
    allowed = {
        "dispatch-studies": {"actions/checkout", "actions/setup-python"},
        "cifar100-inspect": {
            "actions/checkout",
            "actions/setup-python",
            "actions/upload-artifact",
        },
        "cifar100-study": {
            "actions/checkout",
            "actions/setup-python",
            "actions/cache/restore",
            "actions/cache/save",
            "actions/upload-artifact",
            "actions/download-artifact",
        },
        "summarize": {  # artifacts are read by experiments/fetch_run_artifacts.py
            "actions/checkout",
            "actions/setup-python",
            "actions/upload-artifact",
        },
    }[name]
    assert set(used) == allowed


def test_the_ops_workflows_use_the_same_action_revisions_as_the_study_workflow():
    def revisions(name):
        return dict(re.findall(r"uses:\s*(\S+)@([0-9a-f]{40})", TEXTS[name]))

    study = revisions("experiments")
    study["actions/cache/save"] = study["actions/cache"]  # one release of actions/cache
    for name in NEW:
        for action, sha in revisions(name).items():
            assert study[action] == sha, (name, action)


@pytest.mark.parametrize("name", NEW)
def test_every_job_that_runs_steps_has_a_timeout_and_python_312(name):
    for job_name, job in FLOWS[name]["jobs"].items():
        if (
            "uses" in job
        ):  # a job that calls a workflow has no steps and no timeout of its own
            assert "steps" not in job and "runs-on" not in job, job_name
            continue
        assert isinstance(job["timeout-minutes"], int), job_name
        setups = [
            s
            for s in job["steps"]
            if s.get("uses", "").startswith("actions/setup-python")
        ]
        assert [s["with"]["python-version"] for s in setups] == ["3.12"]


def test_permissions_are_the_least_that_each_workflow_needs():
    assert FLOWS["cifar100-inspect"]["permissions"] == {"contents": "read"}
    assert "permissions" not in FLOWS["cifar100-inspect"]["jobs"]["inspect"]
    # reading artifacts (to summarise another run's collections) is the only addition
    summarising = {"contents": "read", "actions": "read"}
    for name in ALL:
        expected = summarising if name == "summarize" else {"contents": "read"}
        assert FLOWS[name]["permissions"] == expected, name
        for key, job in FLOWS[name]["jobs"].items():
            calls_summarize = job.get("uses", "").endswith("/summarize.yml")
            assert job.get("permissions", expected) == (
                summarising if calls_summarize else expected
            ), (name, key)
    assert "GITHUB_TOKEN" not in TEXTS["experiments"]
    assert "github.token" not in TEXTS["experiments"]  # only summarize reads other runs


# ------------------------------------------------------------------ dispatch-studies


def test_the_dispatcher_is_discover_then_one_call_of_the_study_workflow_per_study():
    flow = FLOWS["dispatch-studies"]
    assert list(flow["jobs"]) == ["discover", "study", "summary"]
    study = flow["jobs"]["study"]
    assert study["uses"] == "./.github/workflows/experiments.yml"
    assert (WORKFLOWS / "experiments.yml").is_file()
    assert study["needs"] == "discover"
    assert study["strategy"]["fail-fast"] is False  # one failing study stops no other
    assert study["strategy"]["matrix"] == {
        "study": "${{ fromJSON(needs.discover.outputs.studies) }}"
    }
    callee = triggers("experiments")["workflow_call"]["inputs"]
    assert study["with"] == {"study": "${{ matrix.study }}"}
    assert set(study["with"]) <= set(callee)  # only inputs it has ...
    assert {k for k, v in callee.items() if v["required"]} <= set(study["with"])
    assert "secrets" not in study and "env" not in study  # env is not inherited anyway
    assert flow["jobs"]["discover"]["outputs"]["studies"] == (
        "${{ steps.studies.outputs.studies }}"
    )


def test_the_matrix_of_studies_stays_far_below_githubs_limits():
    # one matrix may generate 256 jobs; a caller may use at most 20 unique reusable workflows;
    # the nesting is two levels (a dispatcher, the study or summary workflow) and neither of
    # those calls another workflow
    assert len(CONFIGS) < 256
    for name in ("dispatch-studies", "cifar100-study"):
        called = set(re.findall(r"uses:\s*\./\.github/workflows/(\S+)", TEXTS[name]))
        assert called <= {"experiments.yml", "summarize.yml"}
    for name in ("experiments", "summarize"):
        assert "./.github/workflows/" not in TEXTS[name]


def test_the_dispatcher_and_the_study_workflow_do_not_share_a_concurrency_group():
    # a group shared by caller and called workflow cancels the run that is already going
    assert "concurrency" not in FLOWS["experiments"]
    assert not re.search(r"^\s*concurrency:", TEXTS["experiments"], re.M)
    concurrency = FLOWS["dispatch-studies"]["concurrency"]
    assert concurrency["group"] == "dispatch-studies-${{ github.ref }}"
    assert (
        concurrency["cancel-in-progress"] is True
    )  # a newer main supersedes the older run


def test_the_dispatcher_starts_for_what_a_study_depends_on_and_nothing_else():
    paths = triggers("dispatch-studies")["push"]["paths"]
    for changed in (
        "configs/primary-comparison.json",
        "configs/degree-control.json",
        "src/polynomial_cl/study/runner.py",
        "src/polynomial_cl/study/summary.py",
        "src/polynomial_cl/continual/strategies.py",
        "experiments/study.py",
        "pyproject.toml",
        ".github/workflows/experiments.yml",
        ".github/workflows/dispatch-studies.yml",
    ):
        assert triggered_by("dispatch-studies", "push", changed), changed
    for unrelated in (
        "README.md",
        "tests/test_cifar100.py",
        "notebooks/01_joint_training.ipynb",
        "configs/templates/degree-control-cifar100.template.json",  # not a shipped study
        "experiments/degree_control.py",
        ".github/workflows/tests.yml",
        ".github/workflows/cifar100-inspect.yml",
        ".github/workflows/cifar100-study.yml",
        ".github/workflows/summarize.yml",  # reporting cannot change an experiment
        "experiments/fetch_run_artifacts.py",
    ):
        assert not triggered_by("dispatch-studies", "push", unrelated), unrelated
    for pattern in paths:  # every pattern names something that exists
        assert any(ROOT.glob(pattern)), pattern


def test_the_notebooks_run_for_what_they_execute_and_not_for_documentation_or_studies():
    for event in ("push", "pull_request"):
        for changed in (
            "src/polynomial_cl/features.py",
            "notebooks/02_continual_learning.ipynb",
            "experiments/degree_control.py",  # the notebooks call these scripts
            "tests/test_notebooks.py",
            "pyproject.toml",
            ".github/workflows/notebooks.yml",
        ):
            assert triggered_by("notebooks", event, changed), (event, changed)
        for unrelated in ("README.md", "configs/primary-comparison.json", "LICENSE"):
            assert not triggered_by("notebooks", event, unrelated), (event, unrelated)
    assert (
        triggers("notebooks")["push"]["paths"]
        == (triggers("notebooks")["pull_request"]["paths"])
    )
    assert FLOWS["notebooks"]["concurrency"]["cancel-in-progress"] is True


def discover_script():
    step = next(
        s for s in steps("dispatch-studies", "discover") if s.get("id") == "studies"
    )
    return step["run"]


def run_discover(tmp_path, study_py=None):
    """Run the discovery step in ``tmp_path``; ``study_py`` stands in for the real command."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    folder = tmp_path / "experiments"
    if study_py is None:
        folder.symlink_to(ROOT / "experiments")  # the real command, the real configs
    else:
        folder.mkdir()
        (folder / "study.py").write_text(study_py)
    output = tmp_path / "github_output"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", discover_script()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    written = output.read_text() if output.exists() else ""
    return result, dict(line.split("=", 1) for line in written.splitlines())


def test_discovery_outputs_exactly_the_shipped_studies_of_list_studies(tmp_path):
    expected = run_python(
        ROOT / "experiments" / "study.py", "list-studies"
    ).stdout.split()
    assert expected == [p.stem for p in CONFIGS] and expected
    result, out = run_discover(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(out["studies"]) == expected
    assert out["count"] == str(len(expected))
    assert "--dataset all" in discover_script()  # every dataset, not one chosen by hand


def fake_study(body):
    return f"import sys\nif sys.argv[1:2] == ['list-studies']:\n{body}\n"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("    pass", "no shipped study"),
        ("    print('ok-study'); print('../etc')", "would refuse"),
        ("    print('a b'.replace(' ', '/'))", "would refuse"),
        ("    print('dup'); print('dup')", "duplicate"),
        ("    sys.exit(3)", ""),  # the command itself fails
    ],
)
def test_discovery_fails_closed_and_starts_no_study(tmp_path, body, message):
    result, out = run_discover(tmp_path, fake_study(body))
    assert result.returncode != 0
    assert message in result.stderr
    assert "studies" not in out  # nothing for the matrix to run


def test_a_failed_discovery_means_no_study_job_can_start():
    study = FLOWS["dispatch-studies"]["jobs"]["study"]
    assert study["needs"] == "discover"
    assert "if" not in study  # default: skipped unless discover succeeded


# ------------------------------------------------------------------ list-studies


def listed(*args):
    result = run_python(ROOT / "experiments" / "study.py", "list-studies", *args)
    return result.stdout.split()


def test_list_studies_is_every_shipped_study_in_a_fixed_order():
    assert listed() == listed("--dataset", "all") == [p.stem for p in CONFIGS]
    assert listed() == sorted(listed())


def test_list_studies_filters_by_the_datasets_in_the_study_files():
    for dataset in SPECS:
        expected = [p.stem for p in CONFIGS if load_config(p).dataset["id"] == dataset]
        assert listed("--dataset", dataset) == expected
    assert set(sum((listed("--dataset", d) for d in SPECS), [])) == set(listed())
    result = run_python(
        ROOT / "experiments" / "study.py",
        "list-studies",
        "--dataset",
        "imagenet",
        check=False,
    )
    assert result.returncode != 0 and "invalid choice" in result.stderr


def test_the_inspection_runs_only_for_cifar100_loader_configuration_or_inspection_changes():
    for event in ("push", "pull_request"):
        for changed in (
            "configs/templates/degree-control-cifar100.template.json",
            "configs/templates/primary-comparison-cifar100.template.json",
            "configs/primary-comparison-cifar100.json",  # a CIFAR-100 study once shipped
            "src/polynomial_cl/data/cifar100.py",
            "src/polynomial_cl/data/mnist.py",  # the loader imports the shared projection
            "src/polynomial_cl/data/registry.py",
            "experiments/study.py",  # the inspect-cifar100 command
            "tests/test_cifar100_real_archive.py",
            "pyproject.toml",
            ".github/workflows/cifar100-inspect.yml",
        ):
            assert triggered_by("cifar100-inspect", event, changed), (event, changed)
        for unrelated in (
            "README.md",
            "configs/primary-comparison.json",
            "configs/degree-control.json",
            "src/polynomial_cl/continual/strategies.py",
            "src/polynomial_cl/study/runner.py",
            "src/polynomial_cl/data/synthetic.py",
            "tests/test_cifar100.py",
            "notebooks/01_joint_training.ipynb",
            ".github/workflows/tests.yml",
        ):
            assert not triggered_by("cifar100-inspect", event, unrelated), (
                event,
                unrelated,
            )
    assert (
        triggers("cifar100-inspect")["push"]["paths"]
        == (triggers("cifar100-inspect")["pull_request"]["paths"])
    )


def test_every_literal_trigger_path_of_the_inspection_exists_and_its_patterns_are_used():
    for pattern in triggers("cifar100-inspect")["push"]["paths"]:
        if "*" not in pattern:
            assert (ROOT / pattern).is_file(), pattern
    # the template pattern matches both shipped templates; the study pattern may match none yet
    templates = [
        p.name for p in (ROOT / "configs" / "templates").glob("*cifar100*.json")
    ]
    assert len(templates) == 2
    source = (ROOT / "src" / "polynomial_cl" / "data" / "cifar100.py").read_text()
    assert "from .mnist import make_projection" in source  # why mnist.py is a trigger


def test_the_inspection_has_a_concurrency_group_that_only_cancels_pull_requests():
    concurrency = FLOWS["cifar100-inspect"]["concurrency"]
    assert "pull_request.number" in concurrency["group"]
    assert (
        concurrency["cancel-in-progress"]
        == "${{ github.event_name == 'pull_request' }}"
    )


# ------------------------------------------------------------------ cifar100-inspect


def test_the_inspection_runs_the_cli_and_the_opt_in_smoke_test_in_order():
    runs = [s.get("run", "") for s in steps("cifar100-inspect", "inspect")]
    text = "\n".join(runs)
    for needle in ("fetch(", "inspect-cifar100", "pytest -m real_data"):
        assert needle in text, needle
    assert text.index("fetch(") < text.index("inspect-cifar100") < text.index("pytest")
    env = FLOWS["cifar100-inspect"]["jobs"]["inspect"]["env"]
    assert env["CIFAR100_ARCHIVE"] == "data/cifar100/cifar-100-python.tar.gz"
    helptext = run_python(ROOT / "experiments" / "study.py", "--help").stdout
    assert "inspect-cifar100" in helptext


def test_a_failing_smoke_test_still_fails_the_job_but_the_evidence_is_uploaded():
    inspect_steps = steps("cifar100-inspect", "inspect")
    smoke = next(s for s in inspect_steps if "pytest" in s.get("run", ""))
    assert smoke["shell"] == "bash"  # pipefail: ``| tee`` must not hide a failing test
    upload = next(
        s for s in inspect_steps if s.get("uses", "").startswith("actions/upload")
    )
    assert upload["if"] == "${{ !cancelled() }}"
    paths = upload["with"]["path"].split()
    assert paths == [
        "cifar100-report.json",
        "cifar100-smoke.log",
        "data/cifar100/cifar100-spotcheck.png",
    ]
    assert upload["with"]["name"] == (
        "cifar100-archive-report-${{ github.run_id }}-${{ github.run_attempt }}"
    )  # a re-run attempt never collides with an earlier upload
    assert not upload["with"]["name"].startswith(
        "core-results-"
    )  # never mistaken for a bundle


def test_the_files_the_inspection_uploads_are_the_ones_the_tools_write():
    smoke = (ROOT / "tests" / "test_cifar100_real_archive.py").read_text()
    assert 'with_name("cifar100-spotcheck.png")' in smoke  # next to the archive
    assert "CIFAR100_ARCHIVE" in smoke


# ------------------------------------------------------------------ the round-2 template


TEMPLATE = ROOT / "configs" / "templates" / "degree-control-cifar100.template.json"


def filled_degree_control():
    raw = json.loads(TEMPLATE.read_text())
    raw["dataset"]["sha256"] = {"cifar-100-python.tar.gz": "a" * 64}
    raw["dataset"]["normalization"] = {
        "mean": [0.5, 0.4, 0.3],
        "std": [0.25, 0.24, 0.23],
    }
    raw["rates"] = {
        "kind": "per_method",
        "vectors": {"ordinary": [1.0] * 4, "relaxed": [1.0, 1.0, 0.5, 1.0]},
    }
    return raw


def test_the_degree_control_template_waits_for_selected_rates_and_measured_values():
    with pytest.raises(ConfigError):
        parse_config(json.loads(TEMPLATE.read_text()))
    raw = filled_degree_control()
    raw["rates"] = json.loads(TEMPLATE.read_text())["rates"]  # measured values only
    with pytest.raises(ConfigError, match="rates"):
        parse_config(raw)


def test_the_filled_degree_control_template_is_the_mnist_design_on_cifar100():
    cifar = parse_config(filled_degree_control())
    mnist = load_config(ROOT / "configs" / "degree-control.json")
    assert cifar.dataset["id"] == "split-cifar100"
    assert (
        cifar.controls == mnist.controls
    )  # the control candidates carry over unchanged
    assert cifar.methods == mnist.methods and len(cifar.cell_ids) == len(mnist.cell_ids)
    assert cifar.seeds == mnist.seeds and cifar.training == mnist.training
    primary = json.loads(
        (
            ROOT / "configs" / "templates" / "primary-comparison-cifar100.template.json"
        ).read_text()
    )
    raw = json.loads(TEMPLATE.read_text())
    assert (
        raw["protocol"] == primary["protocol"]
    )  # one protocol for both CIFAR-100 studies
    assert raw["replay"] == primary["replay"]
    assert copy.deepcopy(raw["dataset"]) == primary["dataset"]
