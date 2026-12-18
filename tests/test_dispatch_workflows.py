# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``dispatch-studies.yml`` and ``cifar100-inspect.yml``: manual, least-privilege, consistent.

The workflows are read, never run: nothing here dispatches them or contacts GitHub. The dispatch
script is run against a stand-in ``gh`` that only records what it is asked to do.
"""

import copy
import json
import os
import re
import stat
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
SCRIPT = ROOT / "experiments" / "dispatch_studies.sh"

yaml = pytest.importorskip("yaml")
TEXTS = {
    name: (WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8")
    for name in ("dispatch-studies", "cifar100-inspect", "experiments")
}
FLOWS = {name: yaml.safe_load(text) for name, text in TEXTS.items()}
NEW = ("dispatch-studies", "cifar100-inspect")


def triggers(name):
    flow = FLOWS[name]
    return flow.get("on", flow.get(True))


def steps(name, job):
    return FLOWS[name]["jobs"][job]["steps"]


# ------------------------------------------------------------------ manual and read-only


@pytest.mark.parametrize("name", NEW)
def test_the_only_trigger_is_a_manual_dispatch(name):
    assert list(triggers(name)) == ["workflow_dispatch"]
    for forbidden in (
        "push:",
        "pull_request",
        "schedule:",
        "workflow_run",
        "workflow_call",
        "repository_dispatch",
        "issues:",
        "release:",
    ):
        assert forbidden not in TEXTS[name], forbidden


@pytest.mark.parametrize("name", NEW)
def test_nothing_is_committed_pushed_or_published(name):
    for forbidden in (
        "git push",
        "git commit",
        "gh release",
        "gh pr",
        "gh api",
        "secrets.",
        "contents: write",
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
    }[name]
    assert set(used) == allowed


def test_the_ops_workflows_use_the_same_action_revisions_as_the_study_workflow():
    def revisions(name):
        return dict(re.findall(r"uses:\s*(\S+)@([0-9a-f]{40})", TEXTS[name]))

    study = revisions("experiments")
    for name in NEW:
        for action, sha in revisions(name).items():
            assert study[action] == sha, (name, action)


@pytest.mark.parametrize("name", NEW)
def test_every_job_has_a_timeout_and_python_312(name):
    for job_name, job in FLOWS[name]["jobs"].items():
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
    dispatch = FLOWS["dispatch-studies"]
    assert dispatch["permissions"] == {"contents": "read"}
    # only the one job that starts other workflows may, and it still cannot write contents
    assert dispatch["jobs"]["dispatch"]["permissions"] == {
        "actions": "write",
        "contents": "read",
    }
    assert list(dispatch["jobs"]) == ["dispatch"]
    # the study workflow itself is untouched: still read-only, still no token
    assert FLOWS["experiments"]["permissions"] == {"contents": "read"}
    assert "GITHUB_TOKEN" not in TEXTS["experiments"]


# ------------------------------------------------------------------ dispatch-studies


def test_the_dataset_choices_are_every_registered_dataset_and_all():
    inputs = triggers("dispatch-studies")["workflow_dispatch"]["inputs"]
    assert inputs["dataset"]["type"] == "choice"
    options = inputs["dataset"]["options"]
    assert options[0] == "all"  # the default choice
    assert sorted(options[1:]) == sorted(SPECS) and len(set(options)) == len(options)
    assert list(inputs) == ["dataset"]
    for (
        path
    ) in CONFIGS:  # every shipped study belongs to a dataset the dispatcher offers
        assert load_config(path).dataset["id"] in inputs["dataset"]["options"]


def test_the_dispatcher_starts_only_the_study_workflow_through_the_script():
    steps_ = steps("dispatch-studies", "dispatch")
    text = "\n".join(s.get("run", "") for s in steps_)
    assert "gh " not in text  # the one place that calls gh is the script
    script = SCRIPT.read_text()
    assert re.findall(r"\bgh\s+\w+(?:\s+\w+)?", script) == ["gh workflow run"]
    assert "gh workflow run experiments.yml" in script
    assert '-f "study=$study"' in script
    study_input = triggers("experiments")["workflow_dispatch"]["inputs"]["study"]
    assert study_input["type"] == "choice"  # the input the script fills in exists
    env = FLOWS["dispatch-studies"]["jobs"]["dispatch"]["env"]
    assert env["DATASET"] == "${{ inputs.dataset }}"
    assert env["GH_TOKEN"] == "${{ github.token }}"


def test_the_dispatcher_refuses_a_branch_that_moved_before_it_starts_anything():
    steps_ = steps("dispatch-studies", "dispatch")
    runs = [s.get("run", "") for s in steps_]
    guard = next(i for i, r in enumerate(runs) if "git ls-remote" in r)
    start = next(i for i, r in enumerate(runs) if "dispatch_studies.sh" in r)
    assert guard < start
    assert (
        'test "$(git ls-remote origin "$GITHUB_REF" | cut -f1)" = "$GITHUB_SHA"'
        in runs[guard]
    )


def test_the_workflows_exist_that_the_dispatcher_and_its_script_name():
    assert (WORKFLOWS / "experiments.yml").is_file()
    assert (ROOT / SCRIPT.relative_to(ROOT)).is_file()
    assert SCRIPT.stat().st_mode & stat.S_IXUSR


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


# ------------------------------------------------------------------ the dispatch script


def fake_gh(tmp_path, fail_on=None):
    """A ``gh`` that records its arguments and fails for one study if asked to."""
    log = tmp_path / "gh.log"
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{log}"\n'
        + (f'case "$*" in *"study={fail_on}"*) exit 1;; esac\n' if fail_on else "")
        + "exit 0\n"
    )
    gh.chmod(0o755)
    return gh.parent, log


def use_this_python(bin_dir):
    """Make ``python`` in ``bin_dir`` the interpreter that runs the tests (with its packages)."""
    python = bin_dir / "python"
    python.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)


def dispatch(tmp_path, dataset, *, fail_on=None, ref="c8"):
    bin_dir, log = fake_gh(tmp_path, fail_on)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    env["GITHUB_REF_NAME"] = ref
    env["PYTHON"] = sys.executable
    # the script calls ``python``; make that the interpreter that runs the tests
    use_this_python(bin_dir)
    result = subprocess.run(
        ["bash", str(SCRIPT), dataset], env=env, capture_output=True, text=True
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls


def test_the_script_dispatches_exactly_one_run_per_study_of_the_dataset(tmp_path):
    for dataset in ("all", *sorted(SPECS)):
        sub = tmp_path / dataset
        sub.mkdir()
        studies = listed("--dataset", dataset)
        if not studies:
            continue
        result, calls = dispatch(sub, dataset)
        assert result.returncode == 0, result.stderr
        assert calls == [
            f"workflow run experiments.yml --ref c8 -f study={s}" for s in studies
        ]


def test_every_study_is_attempted_and_a_failure_is_reported(tmp_path):
    studies = listed()
    assert len(studies) >= 2
    result, calls = dispatch(tmp_path, "all", fail_on=studies[0])
    assert result.returncode == 1
    assert len(calls) == len(studies)  # the others were still started
    assert f"could not start study '{studies[0]}'" in result.stderr


def test_the_script_needs_a_ref_and_refuses_an_unknown_or_empty_dataset(tmp_path):
    bin_dir, _ = fake_gh(tmp_path)
    use_this_python(bin_dir)
    base = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    without_ref = {k: v for k, v in base.items() if k != "GITHUB_REF_NAME"}
    result = subprocess.run(
        ["bash", str(SCRIPT), "all"], env=without_ref, capture_output=True, text=True
    )
    assert result.returncode != 0 and "GITHUB_REF_NAME" in result.stderr
    result = subprocess.run(
        ["bash", str(SCRIPT), "imagenet"],
        env={**base, "GITHUB_REF_NAME": "c8"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not (tmp_path / "gh.log").exists()  # nothing was dispatched
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        env={**base, "GITHUB_REF_NAME": "c8"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "usage" in result.stderr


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
    assert upload["with"]["name"] == "cifar100-archive-report-${{ github.run_id }}"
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
