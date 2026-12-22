# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``cifar100-study.yml`` and ``summarize.yml``: the artifacts each step needs are the ones an
earlier step uploads, a failure stops the chain, and every command and option exists.

The workflows are read, never run: nothing here contacts GitHub.
"""

import fnmatch
import json
import re
import sys
from pathlib import Path

import pytest
from script_runner import run_python

from polynomial_cl.study import seed_jobs

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import fetch_run_artifacts as F  # noqa: E402

FETCH = "Fetch the collections and the generated study files of the run"
WORKFLOWS = ROOT / ".github" / "workflows"
yaml = pytest.importorskip("yaml")
TEXT = {
    n: (WORKFLOWS / f"{n}.yml").read_text(encoding="utf-8")
    for n in ("cifar100-study", "summarize", "experiments", "dispatch-studies")
}
FLOW = {n: yaml.safe_load(t) for n, t in TEXT.items()}
CIFAR, SUMMARIZE = FLOW["cifar100-study"], FLOW["summarize"]
TEMPLATES = ROOT / "configs" / "templates"
STUDIES = ("primary-comparison-cifar100", "degree-control-cifar100")


def steps(flow, job):
    return flow["jobs"][job]["steps"]


def by_name(flow, job, name):
    return next(s for s in steps(flow, job) if s.get("name") == name)


def uploads(flow, job):
    return [
        s["with"] for s in steps(flow, job) if "upload-artifact" in s.get("uses", "")
    ]


def downloads(flow, job):
    return [
        s["with"] for s in steps(flow, job) if "download-artifact" in s.get("uses", "")
    ]


# ------------------------------------------------------------------ the CIFAR-100 chain


def test_the_chain_is_prepare_primary_select_degree_summary():
    jobs = CIFAR["jobs"]
    assert list(jobs) == ["prepare", "primary", "select", "degree", "summary"]
    assert jobs["primary"]["needs"] == "prepare"
    assert jobs["select"]["needs"] == "primary"
    assert jobs["degree"]["needs"] == "select"
    assert jobs["summary"]["needs"] == ["primary", "degree"]
    for name in ("primary", "degree", "summary"):
        assert jobs[name]["uses"].startswith("./.github/workflows/")
    # nothing forces a job to run after a failure: a failed stage fails the run and skips the rest
    for job in jobs.values():
        assert "if" not in job
        for step in job.get("steps", []):
            assert "if" not in step or "cache" in step["uses"], step
            assert "continue-on-error" not in step
    assert "always()" not in TEXT["cifar100-study"]
    assert "!cancelled()" not in TEXT["cifar100-study"]


def test_each_study_is_the_template_of_that_name():
    names = {
        p.name.replace(".template.json", ""): json.loads(p.read_text())["name"]
        for p in TEMPLATES.glob("*cifar100*.template.json")
    }
    assert set(names.values()) == set(STUDIES) and set(names) == set(STUDIES)
    jobs = CIFAR["jobs"]
    assert jobs["primary"]["with"]["study"] == STUDIES[0]
    assert jobs["degree"]["with"]["study"] == STUDIES[1]
    assert jobs["summary"]["with"]["studies"].split() == list(STUDIES)
    primary = by_name(
        CIFAR, "prepare", "Write the primary-comparison study file from its template"
    )
    assert "primary-comparison-cifar100.template.json" in primary["run"]
    degree = by_name(
        CIFAR, "select", "Write the degree-control study file with the selected rates"
    )
    assert "degree-control-cifar100.template.json" in degree["run"]
    assert "--selection selection/summary.json" in degree["run"]


def test_the_study_file_artifacts_a_stage_reads_are_the_ones_an_earlier_stage_wrote():
    run = "${{ github.run_id }}"
    config_up = {
        u["name"]: u for u in uploads(CIFAR, "prepare") + uploads(CIFAR, "select")
    }
    primary = f"study-config-{run}-primary"
    degree = f"study-config-{run}-degree"
    assert primary in config_up and degree in config_up
    assert config_up[primary]["path"] == f"generated/{STUDIES[0]}.json"
    assert config_up[degree]["path"] == f"generated/{STUDIES[1]}.json"
    assert CIFAR["jobs"]["primary"]["with"]["config_artifact"] == primary
    assert CIFAR["jobs"]["degree"]["with"]["config_artifact"] == degree
    report = f"cifar100-archive-report-{run}"
    assert report in config_up
    wanted = {d["name"] for d in downloads(CIFAR, "select") if "name" in d}
    assert wanted == {report, primary}
    # the summary finds them among the run's study-config-<run id>-* artifacts, by exact id
    for name in (primary, degree):
        assert re.fullmatch(r"study-config-4242-.+", name.replace(run, "4242"))


def test_the_selection_job_summarises_only_the_primary_collection():
    pull = next(d for d in downloads(CIFAR, "select") if "pattern" in d)
    assert pull["pattern"] == (
        "core-results-*-${{ github.run_id }}-primary-comparison-cifar100"
    )
    names = [
        f"core-results-0123456789ab-4242-{STUDIES[0]}",
        f"core-results-0123456789ab-4242-{STUDIES[1]}",
    ]
    pattern = pull["pattern"].replace("${{ github.run_id }}", "4242")
    assert [fnmatch.fnmatchcase(n, pattern) for n in names] == [True, False]
    run = by_name(
        CIFAR,
        "select",
        "Summarise the primary comparison (selection reads validation runs only)",
    )["run"]
    assert f"--study inputs/{STUDIES[0]}.json" in run
    # the selection is not the study's summary: that name belongs to summarize.yml
    assert {u["name"] for u in uploads(CIFAR, "select")}.isdisjoint(
        {"study-summary", "study-evidence"}
    )


def test_the_archive_is_cached_by_its_checksums_and_never_downloaded_twice():
    prepare = steps(CIFAR, "prepare")
    names = [s.get("name") for s in prepare]
    restore = by_name(
        CIFAR, "prepare", "Restore the archive an earlier run saved, if any"
    )
    assert restore["with"]["restore-keys"] == "data-split-cifar100-"
    assert names.index(restore["name"]) < names.index(
        "Download the official archive (nothing is downloaded when it was restored)"
    )
    save = by_name(
        CIFAR, "prepare", "Save the verified archive for this and later runs"
    )
    assert "cache-matched-key" in save["if"]
    assert save["with"]["key"] == "${{ steps.datakey.outputs.key }}"

    # the key is made exactly like the one the study workflow restores with
    def script(flow, job):
        run = next(s for s in steps(flow, job) if s.get("id") == "datakey")["run"]
        return re.search(r"<<'PY'.*?\n(.*?)PY", run, re.S).group(1)

    ours, theirs = script(CIFAR, "prepare"), script(FLOW["experiments"], "plan")
    for text in (ours, theirs):
        assert 'dataset["sha256"], sort_keys=True' in text
        assert "data-{dataset['id']}-{digest[:16]}" in text


def test_the_archive_is_verified_before_a_study_file_is_made_from_it():
    names = [s.get("name") for s in steps(CIFAR, "prepare")]
    assert names.index(
        "Verify the official MD5 and record the SHA-256 and channel statistics"
    ) < names.index("Write the primary-comparison study file from its template")
    inspect = by_name(
        CIFAR,
        "prepare",
        "Verify the official MD5 and record the SHA-256 and channel statistics",
    )
    assert "inspect-cifar100" in inspect["run"]


# ------------------------------------------------------------------ the summary job


def test_the_summary_artifacts_are_the_two_named_ones_with_retention():
    ups = {u["name"]: u for u in uploads(SUMMARIZE, "summarize")}
    assert set(ups) == {"study-summary", "study-evidence"}
    assert ups["study-summary"]["path"] == "summary"
    assert ups["study-evidence"]["path"] == "evidence"
    for up in ups.values():
        assert up["if-no-files-found"] == "error" and up["overwrite"] is True
        assert up["retention-days"] == 90
    run = next(
        s for s in steps(SUMMARIZE, "summarize") if "summarize" in s.get("run", "")
    )["run"]
    assert "--summary-output summary" in run and "--evidence-output evidence" in run


def test_the_summary_is_uploaded_only_after_a_complete_check_and_failures_are_loud():
    seq = [s.get("name", "") for s in steps(SUMMARIZE, "summarize")]
    fetch = FETCH
    check = "Summarise (refused unless every study is complete and valid)"
    assert seq.index(fetch) < seq.index(check) < seq.index("Upload the compact summary")
    for step in steps(SUMMARIZE, "summarize"):
        assert "if" not in step and "continue-on-error" not in step
    run = by_name(SUMMARIZE, "summarize", check)["run"]
    assert "|| true" not in run and "exit 1" in run


def test_the_summary_fetches_with_the_script_not_with_download_artifact():
    # download-artifact never lists the last page of a run's artifacts when given a run id, so
    # in a run with ~870 artifacts it cannot see the oldest ones (the generated study files)
    assert all(
        "download-artifact" not in s.get("uses", "")
        for s in steps(SUMMARIZE, "summarize")
    )
    step = by_name(SUMMARIZE, "summarize", FETCH)
    assert step["env"] == {
        "GITHUB_TOKEN": "${{ github.token }}"
    }  # read-only, this step only
    assert "fetch_run_artifacts.py" in step["run"]
    for flag in (
        '--run "$RUN_ID"',
        '--repo "$GITHUB_REPOSITORY"',
        '--studies "$STUDIES"',
        "--shipped configs",
        "--collections collections",
        "--generated generated",
    ):
        assert flag in step["run"], flag
    assert all("env" not in s for s in steps(SUMMARIZE, "summarize") if s is not step)


def test_the_script_finds_the_names_the_study_workflow_gives_its_collections():
    # experiments.yml names a collection core-results-<12 hex of the commit>-<run id>-<study>
    assert (
        "core-results-${GITHUB_SHA::12}-${GITHUB_RUN_ID}-${STUDY_NAME}"
        in TEXT["experiments"]
    )
    for study in ("primary-comparison", "degree-control", *STUDIES):
        name = f"core-results-0123456789ab-4242-{study}"
        pattern = rf"core-results-[0-9a-f]{{12}}-4242-{re.escape(study)}"
        found = F.pick([{"name": name}, {"name": "seed-x-4242-1"}], pattern, "x")
        assert [a["name"] for a in found] == [name]


def test_the_inputs_are_validated_and_never_interpolated_into_the_shell():
    for flow in (SUMMARIZE,):
        for step in steps(flow, "summarize"):
            assert "${{" not in step.get("run", "")
    assert SUMMARIZE["env"] == {
        "STUDIES": "${{ inputs.studies }}",
        "RUN_ID": "${{ inputs.run_id }}",
    }
    check = by_name(SUMMARIZE, "summarize", "Check the inputs")["run"]
    assert "^[0-9]+$" in check and "exit 1" in check


def test_the_summary_is_started_by_both_study_workflows_after_every_study_succeeded():
    dispatch = FLOW["dispatch-studies"]["jobs"]["summary"]
    assert dispatch["needs"] == ["discover", "study"] and "if" not in dispatch
    assert dispatch["uses"] == "./.github/workflows/summarize.yml"
    assert dispatch["with"] == {
        "studies": "${{ join(fromJSON(needs.discover.outputs.studies), ' ') }}",
        "run_id": "${{ github.run_id }}",
    }
    callee = (
        SUMMARIZE["on"]["workflow_call"]["inputs"]
        if "on" in SUMMARIZE
        else SUMMARIZE[True]["workflow_call"]["inputs"]
    )
    for job in (dispatch, CIFAR["jobs"]["summary"]):
        assert set(job["with"]) == set(callee)


def test_the_manual_summary_can_summarise_any_earlier_run():
    triggers = SUMMARIZE.get("on", SUMMARIZE.get(True))
    manual = triggers["workflow_dispatch"]["inputs"]
    assert manual["run_id"]["required"] is True
    assert manual["studies"]["default"] == "primary-comparison degree-control"
    assert set(manual) == set(triggers["workflow_call"]["inputs"])


def test_the_summarised_studies_of_the_default_are_the_shipped_ones():
    shipped = sorted(p.stem for p in (ROOT / "configs").glob("*.json"))
    triggers = SUMMARIZE.get("on", SUMMARIZE.get(True))
    assert (
        sorted(triggers["workflow_dispatch"]["inputs"]["studies"]["default"].split())
        == shipped
    )


# ------------------------------------------------------------------ commands exist


def test_every_command_and_option_the_workflows_use_exists():
    helptext = {}
    script = (ROOT / "experiments" / "fetch_run_artifacts.py").read_text()

    def options(command):
        if command not in helptext:
            helptext[command] = run_python(
                ROOT / "experiments" / "study.py", command, "--help"
            ).stdout
        return helptext[command]

    fetch_flags = set(re.findall(r"(?<![\w-])--[a-z-]+", script))
    fetch_step = by_name(SUMMARIZE, "summarize", FETCH)["run"]
    assert set(re.findall(r"(?<![\w-])--[a-z-]+", fetch_step)) <= fetch_flags
    for name in ("cifar100-study", "summarize"):
        text = TEXT[name].replace(">\n", " ")
        text = re.sub(r"\\\n\s*", " ", text)
        text = re.sub(r"\n\s+--", " --", text)
        for command, rest in re.findall(
            r"experiments/study\.py\s+([a-z0-9-]+)([^\n]*)", text
        ):
            for flag in re.findall(r"(?<![\w-])--[a-z-]+", rest):
                assert flag in options(command), (name, command, flag)


def test_the_cifar_study_files_would_fit_the_matrix_limits_and_the_artifact_names():
    for path in sorted(TEMPLATES.glob("*cifar100*.template.json")):
        raw = json.loads(path.read_text())
        raw["dataset"]["sha256"] = {"cifar-100-python.tar.gz": "a" * 64}
        raw["dataset"]["normalization"] = {"mean": [0.5] * 3, "std": [0.25] * 3}
        if raw["rates"]["kind"] == "per_method":
            raw["rates"]["vectors"] = {"ordinary": [1.0] * 4, "relaxed": [1.0] * 4}
        config = __import__(
            "polynomial_cl.study", fromlist=["parse_config"]
        ).parse_config(raw)
        jobs = seed_jobs(config)
        assert len(jobs) == len(config.cell_ids) * config.runs_per_cell <= 3 * 256
        for job in jobs:
            name = f"seed-{config.name}-{10**11}-9-{job['cell']}-{job['role']}-{job['seed']}"
            assert re.fullmatch(r"[A-Za-z0-9._-]+", name) and len(name) < 140
        for cell in config.cell_ids:
            assert len(f"core-results-0123456789ab-{10**11}-{cell}") < 120


@pytest.mark.parametrize("name", ["dispatch-studies", "cifar100-study"])
def test_fixing_the_summary_stage_does_not_restart_the_experiments(name):
    from test_dispatch_workflows import triggered_by

    for changed in (
        ".github/workflows/summarize.yml",
        "experiments/fetch_run_artifacts.py",
        "tests/test_fetch_run_artifacts.py",
        "README.md",
    ):
        assert not triggered_by(name, "push", changed), changed
    # and what does change an experiment still does
    assert triggered_by(name, "push", ".github/workflows/experiments.yml")
    assert triggered_by(name, "push", "experiments/study.py")
