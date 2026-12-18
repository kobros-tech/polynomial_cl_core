# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""A tiny study for the tests: fake MNIST files (real IDX format, made-up pixels), their real
checksums, and a study configuration that points at them. No experiment is run with real data."""

import copy
import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np

from polynomial_cl.data.mnist import FILES

SHA = "0123456789abcdef0123456789abcdef01234567"
THREADS = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def github_environment(run_id=4242, attempt=2, sha=SHA):
    """The variables a GitHub Actions runner sets, as far as the study code reads them."""
    return {
        "GITHUB_ACTIONS": "true",
        "GITHUB_SHA": sha,
        "GITHUB_RUN_ID": str(run_id),
        "GITHUB_RUN_ATTEMPT": str(attempt),
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_WORKFLOW_REF": (
            "owner/repo/.github/workflows/experiments.yml@refs/heads/main"
        ),
        **THREADS,
    }


def write_fake_mnist(root, per_class_train=60, per_class_test=12, seed=0):
    """Write the four IDX archives; classes differ by a bright band. Returns their hashes."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def images(per_class):
        labels = np.repeat(np.arange(10, dtype=np.uint8), per_class)
        pixels = rng.integers(0, 60, size=(len(labels), 784), dtype=np.uint8)
        for row, label in enumerate(labels.tolist()):
            pixels[row, label * 70 : label * 70 + 70] += 150
        order = rng.permutation(len(labels))
        return pixels[order], labels[order]

    def archive(name, header, payload):
        with gzip.GzipFile(root / name, "wb", mtime=0) as stream:
            stream.write(header + payload)

    sums = {}
    for prefix, per_class in (("train", per_class_train), ("test", per_class_test)):
        pixels, labels = images(per_class)
        image_name, label_name = FILES[f"{prefix}_images"], FILES[f"{prefix}_labels"]
        archive(
            image_name,
            struct.pack(">IIII", 2051, len(labels), 28, 28),
            pixels.tobytes(),
        )
        archive(label_name, struct.pack(">II", 2049, len(labels)), labels.tobytes())
        for name in (image_name, label_name):
            sums[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return sums


def tiny_config(sums):
    """A complete study file (as a dict): 2 methods x 2 rates x 2 controls = 8 cells."""
    return {
        "config_version": "1.0",
        "name": "tiny-study",
        "protocol": {
            "id": "tiny-split-mnist",
            "version": "1",
            "condition": "expanding",
            "validation_fraction": 0.1,
        },
        "dataset": {"id": "split-mnist", "projection_seed": 0, "sha256": dict(sums)},
        "seeds": {"selection": [0], "test": [1, 2]},
        "training": {"epochs": 1, "batch_size": 32},
        "replay": {"memory_per_class": 5, "sampling": "class_balanced"},
        "n_ref_per_class": 2,
        "methods": [{"name": "ordinary"}, {"name": "relaxed", "beta": 0.0}],
        "rates": {"kind": "grid", "values": [0.1, 1.0]},
        "controls": [[1.0, 1.0, 1.0, 1.0], [1.0, 0.5, 1.0, 1.0]],
    }


def fresh(config):
    return copy.deepcopy(config)
