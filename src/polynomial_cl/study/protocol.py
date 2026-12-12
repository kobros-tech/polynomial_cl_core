# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The protocol a study actually runs, resolved once, and its description.

``resolve_protocol(config)`` turns the validated study file into one frozen
``ResolvedProtocol``. It is the *only* source of the experience structure, the degrees, the
label mapping, the hold-out rule and the projection that the runner uses, and the description
that goes into every bundle is generated from the same object. The collection check rebuilds it
from the study file and the code alone (it has no dataset and no bundle to learn from) and
compares.

**Class order, single source of truth.** The study file gives ``class_order`` (the original
labels of the dataset, in the order they are introduced) and ``experience_sizes``. Everything
else is derived: an original label ``o`` becomes the internal label ``class_order.index(o)``;
experience ``t`` holds the next ``experience_sizes[t]`` internal labels. Nothing else defines
or re-derives the sequence. A legacy dataset (Split MNIST) has no such keys: identity order,
five experiences of two classes.

**Two descriptions.** ``resolved()`` (R) is complete and always the same shape. ``description()``
(D) is what the fingerprint hashes: for a legacy dataset it is exactly the historical object
(so every existing fingerprint stays valid), otherwise it is R itself. ``logs/protocol.json``
holds ``{"description": D, "resolved": R, "resolved_sha256": sha256(R)}``; the collection check
requires the file to equal the one rebuilt from the study file, so a change to anything in R
(for example the hold-out seed, which D of a legacy dataset does not contain) is rejected even
when the fingerprint is unchanged.

**Canonical serialisation** (fingerprint, ``resolved_sha256`` and the file itself):

* keys sorted by Unicode code point at every level; arrays keep their order;
* separators ``,`` and ``:`` and no other whitespace;
* ``ensure_ascii``: the text is pure ASCII (every string in D and R is validated to be ASCII,
  so no escape ever occurs), encoded as UTF-8 without a byte-order mark;
* no NaN or infinity; integers within ±(2**53 - 1); floats as Python's shortest round-trip text;
  an integer and a float of the same value are different values;
* the hashed text has no trailing newline; the file is that text plus exactly one ``"\\n"``,
  written as bytes so no platform translates it;
* parsing is strict (``polynomial_cl.artifacts.parse_json``: no duplicate keys, no NaN).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from ..artifacts import parse_json
from ..continual.experiences import (
    LEGACY_SIZES,
    check_degrees,
    derive_task_order,
    legacy_degrees,
)
from ..continual.experiment import TASK_ORDER
from ..data.mnist import N_COMPONENTS
from ..data.registry import get_spec
from .config import canonical_json

DEFAULT_VALIDATION_SEED = 123  # the default of ``holdout_split``; pinned by a test
PROTOCOL_FILE = "protocol.json"
ACCURACY_MATRIX = "row t: accuracy on experiences 0..t after experience t"
LEGACY_PROTOCOL_KEYS = ("id", "version", "condition", "validation_fraction")
_MAX_INT = 2**53 - 1


class CanonicalError(ValueError):
    """A value cannot be written in the canonical form."""


def check_canonical(value, where="value"):
    """Raise ``CanonicalError`` unless ``value`` is made only of canonical JSON types."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        if abs(value) > _MAX_INT:
            raise CanonicalError(f"{where}: integer beyond +-(2**53 - 1)")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalError(f"{where}: NaN and infinity are not allowed")
        return
    if isinstance(value, str):
        if not value.isascii():
            raise CanonicalError(f"{where}: strings must be ASCII")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            check_canonical(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalError(f"{where}: keys must be strings")
            check_canonical(key, f"{where} key")
            check_canonical(item, f"{where}.{key}")
        return
    raise CanonicalError(f"{where}: {type(value).__name__} is not JSON")


def canonical_text(value):
    """The canonical text of ``value`` (no trailing newline)."""
    check_canonical(value)
    return canonical_json(value)


def sha256_of(value):
    return hashlib.sha256(canonical_text(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ResolvedProtocol:
    """Everything a run needs to know about its protocol; see the module docstring."""

    id: str
    version: str
    condition: str
    validation_fraction: float
    validation_seed: int
    dataset_id: str
    legacy: bool
    projection_seed: int
    n_components: int
    normalization: tuple  # ((mean...), (std...)) or None for a legacy dataset
    class_order: tuple
    experience_sizes: tuple
    task_order: tuple  # internal labels, consecutive per experience
    degrees: tuple

    @property
    def n_classes(self):
        return len(self.class_order)

    @property
    def n_experiences(self):
        return len(self.task_order)

    @property
    def original_to_internal(self):
        mapping = [0] * self.n_classes
        for internal, original in enumerate(self.class_order):
            mapping[original] = internal
        return tuple(mapping)

    @property
    def is_identity(self):
        return self.class_order == tuple(range(self.n_classes))

    def relabel(self, labels):
        """Original dataset labels -> internal labels (unchanged for the identity order)."""
        if self.is_identity:
            return labels
        return np.asarray(self.original_to_internal, dtype=np.int64)[labels]

    def original_task_order(self):
        return tuple(
            tuple(self.class_order[c] for c in group) for group in self.task_order
        )

    def resolved(self):
        """R: the complete resolved protocol, as plain JSON values."""
        spec = get_spec(self.dataset_id)
        preprocessing = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in spec.preprocessing.items()
            if k != "n_components"
        }
        if self.normalization is not None:
            preprocessing["mean"] = [float(v) for v in self.normalization[0]]
            preprocessing["std"] = [float(v) for v in self.normalization[1]]
        return {
            "accuracy_matrix": ACCURACY_MATRIX,
            "classes": {
                "class_order": list(self.class_order),
                "experience_sizes": list(self.experience_sizes),
                "internal_task_order": [list(g) for g in self.task_order],
                "original_task_order": [list(g) for g in self.original_task_order()],
                "original_to_internal": list(self.original_to_internal),
            },
            "dataset": {
                "id": self.dataset_id,
                "n_classes": self.n_classes,
                "preprocessing": preprocessing,
                "projection": {
                    "input_dim": spec.input_dim,
                    "method": "gaussian-qr-orthonormal",
                    "n_components": self.n_components,
                    "seed": self.projection_seed,
                },
            },
            "degrees": list(self.degrees),
            "protocol": {
                "condition": self.condition,
                "id": self.id,
                "version": self.version,
            },
            "split": {
                "fraction": self.validation_fraction,
                "rule": "random-permutation-holdout",
                "seed": self.validation_seed,
            },
        }

    def description(self):
        """D: what the fingerprint hashes. The historical object for a legacy dataset."""
        if not self.legacy:
            return self.resolved()
        return {
            "id": self.id,
            "version": self.version,
            "condition": self.condition,
            "validation_fraction": self.validation_fraction,
            "task_order": [list(group) for group in self.task_order],
            "degrees": list(self.degrees),
            "n_components": self.n_components,
            "accuracy_matrix": ACCURACY_MATRIX,
        }

    @property
    def fingerprint(self):
        return sha256_of(self.description())

    @property
    def resolved_sha256(self):
        return sha256_of(self.resolved())

    def file_object(self):
        return {
            "description": self.description(),
            "resolved": self.resolved(),
            "resolved_sha256": self.resolved_sha256,
        }

    def file_bytes(self):
        """The exact bytes of ``logs/protocol.json``."""
        return (canonical_text(self.file_object()) + "\n").encode("ascii")


def resolve_protocol(config):
    """The ``ResolvedProtocol`` of a validated ``StudyConfig`` (a pure function of it)."""
    spec = get_spec(config.dataset["id"])
    protocol, dataset = config.protocol, config.dataset
    seed = protocol.get("validation_seed", DEFAULT_VALIDATION_SEED)
    if spec.legacy:
        class_order = tuple(range(spec.n_classes))
        sizes = LEGACY_SIZES
        if "degrees" in protocol:
            degrees = tuple(protocol["degrees"])
        else:
            degrees = legacy_degrees(protocol["condition"])
        n_components, normalization = N_COMPONENTS, None
    else:
        class_order = tuple(protocol["class_order"])
        sizes = tuple(protocol["experience_sizes"])
        degrees = tuple(protocol["degrees"])
        n_components = dataset["n_components"]
        normalization = (
            tuple(float(v) for v in dataset["normalization"]["mean"]),
            tuple(float(v) for v in dataset["normalization"]["std"]),
        )
    task_order = derive_task_order(sizes)
    degrees = check_degrees(degrees, len(task_order))
    if (
        spec.legacy and task_order != TASK_ORDER
    ):  # pragma: no cover - guarded by the constants
        raise ValueError("the legacy protocol must be the five two-class experiences")
    return ResolvedProtocol(
        id=protocol["id"],
        version=protocol["version"],
        condition=protocol["condition"],
        validation_fraction=protocol["validation_fraction"],
        validation_seed=seed,
        dataset_id=spec.id,
        legacy=spec.legacy,
        projection_seed=dataset["projection_seed"],
        n_components=n_components,
        normalization=normalization,
        class_order=class_order,
        experience_sizes=sizes,
        task_order=task_order,
        degrees=degrees,
    )


def read_protocol_file(data):
    """Parse the bytes of a ``logs/protocol.json``; ``ValueError`` if it is not canonical.

    Returns the object. The bytes must be exactly the canonical text of the parsed object plus
    one newline, so a pretty-printed or re-ordered file is refused even if its content is equal.
    """
    obj = parse_json(data)
    if not isinstance(obj, dict):
        raise ValueError("protocol file must hold an object")
    if data != (canonical_text(obj) + "\n").encode("ascii"):
        raise ValueError("protocol file is not in canonical form")
    return obj
