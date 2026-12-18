# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""A miniature CIFAR-100 for the tests: the real archive layout (``cifar-100-python/{train,test,
meta}`` pickles in a gzipped tar), made-up pixels, real checksums. Nothing here is downloaded
and no experiment is run with real data."""

import copy
import dataclasses
import gzip
import hashlib
import io
import pickle
import tarfile
from pathlib import Path

import numpy as np

from polynomial_cl.data import registry
from polynomial_cl.data.cifar100 import ARCHIVE, BASE_FOLDER, INPUT_DIM, N_CLASSES

PER_CLASS_TRAIN = 30
PER_CLASS_TEST = 4
N_COMPONENTS = 10
PERMUTED_ORDER = [*range(50, 100), *range(0, 50)]


def class_names():
    return [f"class_{i:03d}" for i in range(N_CLASSES)]


def _entry(per_class, rng):
    labels = np.repeat(np.arange(N_CLASSES), per_class)
    pixels = rng.integers(0, 256, size=(len(labels), INPUT_DIM), dtype=np.uint8)
    order = rng.permutation(len(labels))
    labels, pixels = labels[order], pixels[order]
    return {
        "batch_label": "synthetic",
        "filenames": [f"img_{i}.png" for i in range(len(labels))],
        "fine_labels": labels.tolist(),
        "coarse_labels": (labels // 5).tolist(),
        "data": pixels,
    }


def write_fake_cifar100(
    root,
    per_class_train=PER_CLASS_TRAIN,
    per_class_test=PER_CLASS_TEST,
    seed=0,
    omit=(),
    mutate=None,
):
    """Write the archive under ``root``; returns its digests, sizes and decoded arrays."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    members = {
        "train": _entry(per_class_train, rng),
        "test": _entry(per_class_test, rng),
        "meta": {"fine_label_names": class_names(), "coarse_label_names": ["c"] * 20},
    }
    if mutate:
        mutate(members)
    path = root / ARCHIVE
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name, payload in members.items():
            if name in omit:
                continue
            blob = pickle.dumps(payload, protocol=2)
            info = tarfile.TarInfo(f"{BASE_FOLDER}/{name}")
            info.size, info.mtime = len(blob), 0
            archive.addfile(info, io.BytesIO(blob))
    with gzip.GzipFile(path, "wb", mtime=0) as stream:
        stream.write(raw.getvalue())
    data = path.read_bytes()
    train, test = members["train"], members["test"]

    def labels(member):  # a deliberately malformed member has no labels
        return member["fine_labels"] if isinstance(member, dict) else []

    def images(member):
        if isinstance(member, dict) and hasattr(member.get("data"), "reshape"):
            return member["data"].reshape(-1, 3, 32, 32)
        return None

    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),  # noqa: S324 - the official check is an MD5
        "n_train": len(labels(train)),
        "n_test": len(labels(test)),
        "train_images": images(train),
        "train_labels": np.asarray(labels(train)),
        "test_images": images(test),
        "test_labels": np.asarray(labels(test)),
    }


def use_fake_spec(monkeypatch, info):
    """Make the registry's CIFAR-100 entry expect this miniature archive."""
    spec = dataclasses.replace(
        registry.CIFAR100,
        options={
            "md5": info["md5"],
            "n_train": info["n_train"],
            "n_test": info["n_test"],
        },
    )
    monkeypatch.setitem(registry.SPECS, spec.id, spec)


def cifar_config(info, normalization, **protocol):
    """A complete two-cell study file for the miniature archive (10 experiences of 10)."""
    return {
        "config_version": "1.0",
        "name": "tiny-cifar100",
        "protocol": {
            "id": "tiny-split-cifar100",
            "version": "1",
            "condition": "expanding",
            "validation_fraction": 0.3,
            "class_order": PERMUTED_ORDER,
            "experience_sizes": [10] * 10,
            "degrees": [1, 2, 3, 3, 3, 3, 3, 3, 3, 3],
            **protocol,
        },
        "dataset": {
            "id": "split-cifar100",
            "projection_seed": 0,
            "sha256": {ARCHIVE: info["sha256"]},
            "n_components": N_COMPONENTS,
            "normalization": {
                "mean": list(normalization[0]),
                "std": list(normalization[1]),
            },
        },
        "seeds": {"selection": [0], "test": [1, 2]},
        "training": {"epochs": 1, "batch_size": 128},
        "replay": {"memory_per_class": 4, "sampling": "class_balanced"},
        "n_ref_per_class": 2,
        "methods": [{"name": "ordinary"}, {"name": "relaxed", "beta": 0.0}],
        "rates": {"kind": "grid", "values": [0.1]},
        "controls": [[1.0, 1.0, 1.0, 1.0]],
    }


def with_changes(config, **sections):
    """A deep copy of ``config`` with whole sections replaced or merged."""
    config = copy.deepcopy(config)
    for name, change in sections.items():
        if isinstance(change, dict) and isinstance(config.get(name), dict):
            config[name].update(change)
        else:
            config[name] = change
    return config
