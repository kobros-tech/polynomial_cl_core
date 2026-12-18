# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Opt-in smoke test against the REAL CIFAR-100 archive (the loader's acceptance gate).

The ordinary tests use a miniature archive in the real layout; this file is what shows that the
layout assumed there is the one of the real file. It needs a downloaded archive and is not part
of the default test run::

    CIFAR100_ARCHIVE=/path/to/cifar-100-python.tar.gz \\
        pytest -m real_data tests/test_cifar100_real_archive.py -s

It prints the study-file values (SHA-256 and channel statistics) for you to review, and writes
``cifar100-spotcheck.png`` (the first image of eight classes) next to the archive: look at it, the
channel order cannot be checked by a program. ``CIFAR100_SHA256`` (optional) is the digest you
trust; if set, the archive must match it. Nothing here is downloaded and nothing is trained.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from polynomial_cl.data import cifar100

pytestmark = pytest.mark.real_data

ARCHIVE_PATH = os.environ.get("CIFAR100_ARCHIVE")
needs_archive = pytest.mark.skipif(
    not ARCHIVE_PATH, reason="set CIFAR100_ARCHIVE to run"
)


@pytest.fixture(scope="module")
def report():
    return cifar100.inspect_archive(Path(ARCHIVE_PATH))


@needs_archive
def test_the_archive_is_the_official_one(report):
    print(
        "\n"
        + json.dumps({k: v for k, v in report.items() if k != "class_names"}, indent=2)
    )
    assert report["official_md5_match"], f"MD5 {report['md5']} is not the official one"
    expected = os.environ.get("CIFAR100_SHA256")
    if expected:
        assert report["sha256"] == expected


@needs_archive
def test_the_real_archive_has_the_layout_the_loader_assumes(report):
    assert (report["n_train"], report["n_test"]) == (50_000, 10_000)
    assert report["images_per_class_train"] == [500, 500]
    assert report["images_per_class_test"] == [100, 100]
    assert len(report["class_names"]) == 100 and len(set(report["class_names"])) == 100
    raw = cifar100.read_archive(Path(ARCHIVE_PATH), sha256=report["sha256"])
    assert (
        raw.train_images.shape == (50_000, 3, 32, 32)
        and raw.train_images.dtype == np.uint8
    )
    assert raw.test_images.shape == (10_000, 3, 32, 32)
    assert set(np.unique(raw.train_labels)) == set(range(100))
    names = list(raw.class_names)
    print("classes 0..4:", names[:5], "... 95..99:", names[-5:])
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    figure, axes = pyplot.subplots(1, 8, figsize=(16, 2.4))
    for axis, label in zip(axes, range(8)):
        row = int(np.flatnonzero(raw.train_labels == label)[0])
        axis.imshow(
            raw.train_images[row].transpose(1, 2, 0)
        )  # (3,32,32) -> (32,32,3) as RGB
        axis.set_title(names[label], fontsize=8)
        axis.axis("off")
    target = Path(ARCHIVE_PATH).with_name("cifar100-spotcheck.png")
    figure.savefig(target, dpi=100)
    print(f"spot-check image: {target}")


@needs_archive
def test_the_real_archive_loads_projects_and_is_deterministic(report, tmp_path):
    study_file = report["study_file"]
    options = {
        "sha256": report["sha256"],
        "projection_seed": 0,
        "n_components": 16,
        "mean": study_file["dataset.normalization"]["mean"],
        "std": study_file["dataset.normalization"]["std"],
        "download": False,
    }
    first = cifar100.load_projected_cifar100(Path(ARCHIVE_PATH).parent, **options)
    second = cifar100.load_projected_cifar100(Path(ARCHIVE_PATH).parent, **options)
    assert first[0].shape == (50_000, 16) and first[2].shape == (10_000, 16)
    assert first[0].dtype == np.float32
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert np.isfinite(first[0]).all() and np.isfinite(first[2]).all()
