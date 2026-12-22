# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""CIFAR-100 study files are generated from measured values and a validation-only selection.

The report is a stand-in with the shape ``inspect-cifar100`` prints for the official archive;
its numbers are made up and no experiment is run.
"""

import copy
import json
from pathlib import Path

import pytest
from script_runner import run_python

from polynomial_cl.data.cifar100 import OFFICIAL_MD5
from polynomial_cl.study import ConfigError, parse_config
from polynomial_cl.study.generate import fill_template, selected_rates

ROOT = Path(__file__).parents[1]
TEMPLATES = ROOT / "configs" / "templates"
PRIMARY = json.loads(
    (TEMPLATES / "primary-comparison-cifar100.template.json").read_text()
)
DEGREE = json.loads((TEMPLATES / "degree-control-cifar100.template.json").read_text())
SHA = "ab" * 32
REPORT = {
    "sha256": SHA,
    "md5": OFFICIAL_MD5,
    "official_md5": OFFICIAL_MD5,
    "official_md5_match": True,
    "study_file": {
        "dataset.sha256": {"cifar-100-python.tar.gz": SHA},
        "dataset.normalization": {
            "mean": [0.5071, 0.4865, 0.4409],
            "std": [0.2673, 0.2564, 0.2762],
        },
    },
}


def summary(vectors, sha=SHA):
    rows = [
        {"role": "selected", "method": m, "base_rates": v} for m, v in vectors.items()
    ]
    return {
        "studies": [
            {
                "study": "primary-comparison-cifar100",
                "dataset": {"sha256": {"cifar-100-python.tar.gz": sha}},
                "rows": rows,
            }
        ]
    }


def test_the_primary_study_is_the_template_with_measured_values_and_no_placeholder():
    study = fill_template(PRIMARY, REPORT)
    assert "FILL-IN" not in json.dumps(study)
    assert study["dataset"]["sha256"] == {"cifar-100-python.tar.gz": SHA}
    assert (
        study["dataset"]["normalization"]
        == REPORT["study_file"]["dataset.normalization"]
    )
    config = parse_config(study)
    assert config.name == "primary-comparison-cifar100" and len(config.cells) == 28
    assert config.seeds == {"selection": [0, 1, 2], "test": list(range(3, 10))}


def test_the_template_itself_is_untouched():
    before = copy.deepcopy(PRIMARY)
    fill_template(PRIMARY, REPORT)
    assert PRIMARY == before and "FILL-IN" in json.dumps(PRIMARY)


def test_the_degree_study_uses_the_selected_rate_of_each_method():
    vectors = {"ordinary": [0.3] * 4, "relaxed": [3.0] * 4}
    study = fill_template(DEGREE, REPORT, summary(vectors))
    assert study["rates"] == {"kind": "per_method", "vectors": vectors}
    config = parse_config(study)
    assert config.name == "degree-control-cifar100" and len(config.cells) == 58
    assert "FILL-IN" not in json.dumps(study)


def test_the_degree_study_needs_a_selection():
    with pytest.raises(ConfigError, match="primary-comparison"):
        fill_template(DEGREE, REPORT)


@pytest.mark.parametrize(
    "bad",
    [
        {"official_md5_match": False},
        {"md5": "0" * 32},
        {"study_file": None},
    ],
)
def test_a_report_that_is_not_the_official_archives_is_refused(bad):
    report = {**REPORT, **bad}
    if report["study_file"] is None:
        del report["study_file"]
    with pytest.raises(ConfigError, match="official"):
        fill_template(PRIMARY, report)


def test_a_selection_from_another_archive_or_with_a_gap_is_refused():
    ok = {"ordinary": [0.3] * 4, "relaxed": [3.0] * 4}
    with pytest.raises(ConfigError, match="another archive"):
        selected_rates(summary(ok, sha="cd" * 32), REPORT)
    gap = summary(ok)
    gap["studies"][0]["rows"][1]["base_rates"] = None
    with pytest.raises(ConfigError, match="no rate"):
        selected_rates(gap, REPORT)
    with pytest.raises(ConfigError, match="no single study"):
        selected_rates({"studies": []}, REPORT)
    twice = summary(ok)
    twice["studies"][0]["rows"].append(twice["studies"][0]["rows"][0])
    with pytest.raises(ConfigError, match="two selected"):
        selected_rates(twice, REPORT)


def test_a_template_that_would_leave_a_placeholder_is_refused():
    template = copy.deepcopy(PRIMARY)
    template["protocol"]["id"] = "FILL-IN: something new"
    with pytest.raises(ConfigError, match="placeholders"):
        fill_template(template, REPORT)


def test_the_command_writes_a_named_file_and_refuses_a_bad_report(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(REPORT))
    template = TEMPLATES / "primary-comparison-cifar100.template.json"
    run_python(
        ROOT / "experiments" / "study.py",
        "make-config",
        "--template",
        template,
        "--report",
        report,
        "--output",
        tmp_path / "out",
    )
    written = json.loads(
        (tmp_path / "out" / "primary-comparison-cifar100.json").read_text()
    )
    assert written["dataset"]["sha256"] == {"cifar-100-python.tar.gz": SHA}
    report.write_text(json.dumps({**REPORT, "official_md5_match": False}))
    failed = run_python(
        ROOT / "experiments" / "study.py",
        "make-config",
        "--template",
        template,
        "--report",
        report,
        "--output",
        tmp_path / "out2",
        check=False,
    )
    assert failed.returncode != 0 and "official" in failed.stderr
    assert not (tmp_path / "out2").exists()
