# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""The CIFAR-100 study template and the tool that fills in what only the real archive can tell.

The template records the protocol parameters chosen for the study; it cannot be parsed until
the archive's SHA-256 and the training images' channel statistics (both measured, never
guessed) are filled in. Nothing here needs the real archive.
"""

import copy
import json
from pathlib import Path

import pytest
from cifar_support import write_fake_cifar100
from script_runner import run_python

from polynomial_cl.data import cifar100
from polynomial_cl.study import ConfigError, parse_config
from polynomial_cl.study.protocol import resolve_protocol

ROOT = Path(__file__).parents[1]
TEMPLATE = ROOT / "configs" / "templates" / "primary-comparison-cifar100.template.json"
FILLED = {
    "dataset.sha256": {"cifar-100-python.tar.gz": "a" * 64},
    "dataset.normalization": {"mean": [0.5, 0.4, 0.3], "std": [0.25, 0.24, 0.23]},
}


def template():
    return json.loads(TEMPLATE.read_text())


def fill(raw, study_file=FILLED):
    raw = copy.deepcopy(raw)
    raw["dataset"]["sha256"] = study_file["dataset.sha256"]
    raw["dataset"]["normalization"] = study_file["dataset.normalization"]
    return raw


def test_the_template_cannot_be_used_before_the_measured_values_are_filled_in():
    with pytest.raises(ConfigError, match="sha256"):
        parse_config(template())
    half = template()
    half["dataset"]["sha256"] = FILLED["dataset.sha256"]
    with pytest.raises(ConfigError, match="normalization"):
        parse_config(half)


def test_the_filled_template_is_a_valid_study_with_the_chosen_protocol():
    config = parse_config(fill(template()))
    resolved = resolve_protocol(config)
    assert config.dataset["id"] == "split-cifar100" and len(config.cell_ids) == 28
    assert resolved.experience_sizes == (10,) * 10 and resolved.n_classes == 100
    assert resolved.class_order == tuple(range(100)) and resolved.is_identity
    assert resolved.degrees == (1, 2, 3, 3, 3, 3, 3, 3, 3, 3)
    assert resolved.n_components == 16 and resolved.validation_seed == 123
    assert config.protocol["validation_fraction"] == 0.1
    assert config.replay == {"memory_per_class": 20, "sampling": "class_balanced"}
    assert (
        config.training["batch_size"] >= 100
    )  # one slot per class at the last experience


def test_the_template_changes_only_what_the_dataset_requires():
    mnist = json.loads((ROOT / "configs" / "primary-comparison.json").read_text())
    cifar = template()
    for key in ("seeds", "training", "n_ref_per_class", "methods", "rates", "controls"):
        assert cifar[key] == mnist[key]  # nothing new is tuned
    assert cifar["replay"]["sampling"] == mnist["replay"]["sampling"]


# ------------------------------------------------------------------ inspect-cifar100


def test_only_an_archive_with_the_official_md5_is_ever_parsed(tmp_path, monkeypatch):
    info = write_fake_cifar100(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("an unofficial archive was unpickled")

    monkeypatch.setattr(cifar100.pickle, "loads", forbidden)
    report = cifar100.inspect_archive(info["path"])
    assert report["official_md5_match"] is False
    assert report["sha256"] == info["sha256"] and report["md5"] == info["md5"]
    assert "study_file" not in report and "n_train" not in report


def test_the_report_of_an_official_archive_fills_the_template(tmp_path, monkeypatch):
    info = write_fake_cifar100(tmp_path)
    monkeypatch.setattr(
        cifar100, "OFFICIAL_MD5", info["md5"]
    )  # pretend it is the official one
    report = cifar100.inspect_archive(
        info["path"], n_train=info["n_train"], n_test=info["n_test"]
    )
    assert report["official_md5_match"] is True
    assert (report["n_train"], report["n_test"]) == (info["n_train"], info["n_test"])
    assert report["images_per_class_train"] == [30, 30]
    assert report["images_per_class_test"] == [4, 4]
    assert report["class_names"][:2] == ["class_000", "class_001"]
    mean, std = cifar100.channel_statistics(info["train_images"])
    study_file = report["study_file"]
    assert study_file["dataset.sha256"] == {"cifar-100-python.tar.gz": info["sha256"]}
    assert study_file["dataset.normalization"]["mean"] == pytest.approx(mean, abs=1e-8)
    assert study_file["dataset.normalization"]["std"] == pytest.approx(std, abs=1e-8)
    json.dumps(report)  # printable
    # what the report prints is exactly what the study file accepts, and passes the data check
    config = parse_config(fill(template(), study_file))
    assert config.dataset["normalization"] == study_file["dataset.normalization"]
    cifar100.check_normalization(
        info["train_images"],
        study_file["dataset.normalization"]["mean"],
        study_file["dataset.normalization"]["std"],
    )


def test_the_command_refuses_an_unofficial_archive_and_prints_its_digests(tmp_path):
    info = write_fake_cifar100(tmp_path)
    result = run_python(
        ROOT / "experiments" / "study.py",
        "inspect-cifar100",
        "--archive",
        info["path"],
        check=False,
    )
    assert result.returncode != 0 and "not the official CIFAR-100" in result.stderr
    report = json.loads(result.stdout)
    assert report["sha256"] == info["sha256"] and report["official_md5_match"] is False
