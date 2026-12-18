# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The datasets a study can name, and everything the study layer needs to know about each.

Before this module MNIST was wired into the configuration check, the loader, the provenance and
the command line separately. A dataset is now one ``DatasetSpec``: the files whose checksums a
study pins, how to load and project it, and how it relates to the experience structure.

``legacy`` marks the original Split MNIST protocol: five experiences of two classes in label
order, ``N_COMPONENTS`` projected dimensions, fixed normalisation constants. A legacy dataset
takes *no* structure from its configuration, which is what keeps its protocol fingerprint, and
so every existing bundle, valid. Any other dataset must state its class order, experience sizes,
degrees, projection dimension and normalisation explicitly in the study file; nothing is
inferred for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import cifar100, mnist


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    files: tuple  # names of the files whose SHA-256 a study pins
    n_classes: int
    input_dim: int
    default_dir: str
    legacy: bool
    fetch: Callable  # (root: Path, name: str) -> Path
    load: Callable  # (root, dataset_config, *, download) -> (train_x, train_y, test_x, test_y)
    preprocessing: dict  # what the description records about the input representation
    options: dict = field(default_factory=dict)  # dataset-specific, e.g. expected digests


def _load_mnist(root, dataset, *, download):
    return mnist.load_projected_mnist(root, dataset["projection_seed"], download=download)


def _load_cifar100(root, dataset, *, download, options):
    return cifar100.load_projected_cifar100(
        Path(root),
        sha256=dataset["sha256"][cifar100.ARCHIVE],
        projection_seed=dataset["projection_seed"],
        n_components=dataset["n_components"],
        mean=dataset["normalization"]["mean"],
        std=dataset["normalization"]["std"],
        md5=options["md5"],
        n_train=options["n_train"],
        n_test=options["n_test"],
        download=download,
    )


MNIST = DatasetSpec(
    id="split-mnist",
    files=tuple(mnist.FILES.values()),
    n_classes=10,
    input_dim=784,
    default_dir="data/mnist",
    legacy=True,
    fetch=mnist.fetch,
    load=_load_mnist,
    preprocessing={
        "layout": "flat-784",
        "scale": "x/255",
        "mean": [0.1307],
        "std": [0.3081],
        "n_components": mnist.N_COMPONENTS,
    },
)

CIFAR100 = DatasetSpec(
    id="split-cifar100",
    files=(cifar100.ARCHIVE,),
    n_classes=cifar100.N_CLASSES,
    input_dim=cifar100.INPUT_DIM,
    default_dir="data/cifar100",
    legacy=False,
    fetch=lambda root, name: cifar100.fetch(root, name),
    load=lambda root, dataset, *, download: _load_cifar100(
        root,
        dataset,
        download=download,
        options=SPECS["split-cifar100"].options,
    ),
    preprocessing={
        "layout": "nchw-3x32x32",
        "scale": "x/255",
        "channel_order": "rgb",
    },
    options={
        "md5": cifar100.OFFICIAL_MD5,
        "n_train": cifar100.N_TRAIN,
        "n_test": cifar100.N_TEST,
    },
)

# Tests replace an entry (``dataclasses.replace``) to use a miniature archive; code reads it
# through ``get_spec`` so that the replacement is seen everywhere.
SPECS = {spec.id: spec for spec in (MNIST, CIFAR100)}


def get_spec(dataset_id):
    try:
        return SPECS[dataset_id]
    except KeyError:
        raise ValueError(f"unknown dataset {dataset_id!r}; known: {sorted(SPECS)}") from None
