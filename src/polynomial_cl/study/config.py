# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Versioned study configurations: what to run, validated before anything runs.

A study file (``configs/*.json``, ``config_version`` ``"1.0"``) fixes every choice of one
comparison in advance: the protocol, the data and its checksums, the seed lists, the training
and replay settings, the methods, and the candidates (learning-rate vectors and degree controls)
every method is run with. It expands to *cells*; one cell is one candidate of one method and is
run over every selection and test seed as one result bundle (schema 2.0, ``polynomial_cl.artifacts``).

Equal budget by construction: all methods share the same candidates and the same seeds, so each
method gets exactly the same number of candidates and runs; a ``per_method`` study gives every
method exactly one rate vector and the same controls. Selection of a candidate is done on the
``selection`` runs by the consumer; the ``test`` runs of every candidate are recorded as well,
and nothing here looks at them.

Rates and controls are validated with ``stable_cl.diagonal_rates``: the rules of the shared
mathematical package, not a second copy of them. Methods are the current ones only (``METHODS``).
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stable_cl

from ..artifacts import parse_json
from ..continual.degree_control import validate_seed_lists
from ..continual.degree_rates import N_DEGREE_GROUPS, as_degree_rates
from ..continual.experiences import (
    CONDITIONS,
    check_balanced_batch_size,
    check_degrees,
    derive_task_order,
)
from ..continual.features import MAX_DEGREE, n_polynomial_features
from ..continual.sampling import SAMPLING_POLICIES
from ..continual.strategies import METHODS
from ..data.registry import SPECS, get_spec

CONFIG_VERSION = "1.0"
DATASETS = tuple(SPECS)  # the datasets of ``polynomial_cl.data.registry``

_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_HEX_64 = re.compile(r"[0-9a-f]{64}")

TOP_KEYS = (
    "config_version",
    "name",
    "protocol",
    "dataset",
    "seeds",
    "training",
    "replay",
    "n_ref_per_class",
    "methods",
    "rates",
    "controls",
)
PROTOCOL_KEYS = ("id", "version", "condition", "validation_fraction")
# Optional protocol keys. ``validation_seed`` is the seed of the hold-out split (default 123, the
# value every existing study uses). The other three describe the experience structure: a legacy
# dataset (Split MNIST) must not give them, any other dataset must give all of them.
PROTOCOL_OPTIONAL = ("validation_seed", "class_order", "experience_sizes", "degrees")
STRUCTURE_KEYS = ("class_order", "experience_sizes", "degrees")
DATASET_KEYS = ("id", "projection_seed", "sha256")
# Required for a non-legacy dataset, refused for a legacy one (whose values are fixed in code).
DATASET_OPTIONAL = ("n_components", "normalization")
SEEDS_KEYS = ("selection", "test")
TRAINING_KEYS = ("epochs", "batch_size")
REPLAY_KEYS = ("memory_per_class", "sampling")
RATE_KINDS = ("grid", "per_method")


class ConfigError(ValueError):
    """A study configuration is invalid; the message names the offending field."""


@dataclass(frozen=True)
class Cell:
    """One candidate of one method: run over every selection and test seed."""

    id: str
    method: str
    beta: float  # recorded value; ordinary has no beta and records 0.0
    base_rates: tuple
    control: tuple


@dataclass(frozen=True)
class StudyConfig:
    """A validated study. Build one with ``load_config`` or ``parse_config``."""

    name: str
    protocol: dict
    dataset: dict
    seeds: dict
    training: dict
    replay: dict
    n_ref_per_class: int
    methods: tuple  # ((name, beta), ...)
    rates: dict
    controls: tuple
    cells: tuple

    def cell(self, cell_id):
        for cell in self.cells:
            if cell.id == cell_id:
                return cell
        raise ConfigError(f"unknown cell {cell_id!r}; the study has {len(self.cells)}")

    @property
    def cell_ids(self):
        return [cell.id for cell in self.cells]

    @property
    def runs_per_cell(self):
        return len(self.seeds["selection"]) + len(self.seeds["test"])


# ------------------------------------------------------------------ small checks


def _fail(where, message):
    raise ConfigError(f"{where}: {message}")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _group(raw, keys, where, optional=()):
    if not isinstance(raw, dict):
        _fail(where, "must be an object")
    for key in keys:
        if key not in raw:
            _fail(where, f"missing key '{key}'")
    for key in raw:
        if key not in keys and key not in optional:
            _fail(where, f"unexpected key '{key}'")
    return raw


def _positive_int(value, where):
    if not (_is_int(value) and value >= 1):
        _fail(where, "must be an integer >= 1")
    return value


def _text(value, where):
    if not (isinstance(value, str) and value):
        _fail(where, "must be a non-empty string")
    return value


def _vector(values, where, *, control):
    """Check a rate vector or a control with the rules of ``stable_cl``."""
    if not isinstance(values, list) or len(values) != N_DEGREE_GROUPS:
        _fail(where, f"must be a list of {N_DEGREE_GROUPS} numbers")
    if not all(_is_real(v) for v in values):
        _fail(where, "must contain finite numbers only (no booleans)")
    vector = np.asarray(values, dtype=np.float64)
    try:
        if control:
            stable_cl.diagonal_rates(
                np.ones(N_DEGREE_GROUPS), np.arange(N_DEGREE_GROUPS), vector
            )
        else:
            stable_cl.diagonal_rates(vector, np.arange(N_DEGREE_GROUPS))
            as_degree_rates(vector)  # the exact input run_condition will receive
    except (TypeError, ValueError) as error:
        _fail(where, f"rejected by the shared update rules: {error}")
    return tuple(float(v) for v in values)


# ------------------------------------------------------------------ parts


def _int_list(values, where, *, minimum):
    if not isinstance(values, list) or not values:
        _fail(where, "must be a non-empty list of integers")
    if not all(_is_int(v) and v >= minimum for v in values):
        _fail(where, f"must contain integers >= {minimum} only")
    return values


def _check_degree_label(condition, degrees, where):
    """A ``condition`` is a label of the degree schedule; the two must not contradict."""
    if condition == "fixed_linear" and set(degrees) != {1}:
        _fail(where, "condition 'fixed_linear' means every degree is 1")
    if condition == "fixed_capacity" and set(degrees) != {MAX_DEGREE}:
        _fail(where, f"condition 'fixed_capacity' means every degree is {MAX_DEGREE}")


def _check_null_space_room(protocol, dataset, n_ref_per_class, methods):
    """The relaxed update (beta 0) moves only in the null space of the old classes' references.

    That space is empty once the reference inputs (``n_ref_per_class`` per old class) are at
    least as many as the active features, and then the relaxed method learns nothing in that
    experience (a protocol with degree 1 at its second experience and ten classes per
    experience is such a case). A study that would run into it is refused when it is read.
    Applied to the datasets whose structure is configured; the original Split MNIST studies
    are unchanged.
    """
    if ("relaxed", 0.0) not in methods:
        return
    n_old = 0
    for task, (size, degree) in enumerate(
        zip(protocol["experience_sizes"], protocol["degrees"])
    ):
        features = n_polynomial_features(dataset["n_components"], degree)
        if n_old and n_ref_per_class * n_old >= features:
            _fail(
                "protocol.degrees",
                f"experience {task}: {n_ref_per_class * n_old} reference inputs but only "
                f"{features} features at degree {degree}; the null space of the relaxed "
                "update (beta 0) would be empty and it could learn nothing",
            )
        n_old += size


def _check_protocol(raw, spec):
    raw = _group(raw, PROTOCOL_KEYS, "protocol", PROTOCOL_OPTIONAL)
    _text(raw["id"], "protocol.id")
    _text(raw["version"], "protocol.version")
    if raw["condition"] not in CONDITIONS:
        _fail("protocol.condition", f"must be one of {list(CONDITIONS)}")
    fraction = raw["validation_fraction"]
    if not (_is_real(fraction) and 0 < fraction < 1):
        _fail("protocol.validation_fraction", "must be a number in (0, 1)")
    if "validation_seed" in raw and not (
        _is_int(raw["validation_seed"]) and raw["validation_seed"] >= 0
    ):
        _fail("protocol.validation_seed", "must be an integer >= 0")
    if spec.legacy:
        for key in ("class_order", "experience_sizes"):
            if key in raw:
                _fail(
                    f"protocol.{key}",
                    f"is fixed for {spec.id} and cannot be configured",
                )
        if "degrees" in raw:
            try:
                check_degrees(raw["degrees"], 5)
            except ValueError as error:
                _fail("protocol.degrees", str(error))
            _check_degree_label(raw["condition"], raw["degrees"], "protocol.degrees")
        return dict(raw)
    for key in STRUCTURE_KEYS:
        if key not in raw:
            _fail(
                "protocol",
                f"missing key '{key}': {spec.id} has no default experience structure "
                "and nothing is inferred for it",
            )
    order = _int_list(raw["class_order"], "protocol.class_order", minimum=0)
    if sorted(order) != list(range(spec.n_classes)):
        _fail(
            "protocol.class_order",
            f"must list every class 0..{spec.n_classes - 1} exactly once",
        )
    sizes = _int_list(raw["experience_sizes"], "protocol.experience_sizes", minimum=1)
    if sum(sizes) != spec.n_classes:
        _fail("protocol.experience_sizes", f"must sum to {spec.n_classes}")
    try:
        check_degrees(raw["degrees"], len(sizes))
    except ValueError as error:
        _fail("protocol.degrees", str(error))
    _check_degree_label(raw["condition"], raw["degrees"], "protocol.degrees")
    return dict(raw)


def _check_normalization(raw, channels):
    raw = _group(raw, ("mean", "std"), "dataset.normalization")
    for key in ("mean", "std"):
        values = raw[key]
        if not (
            isinstance(values, list)
            and len(values) == channels
            and all(_is_real(v) and isinstance(v, float) for v in values)
        ):
            _fail(
                f"dataset.normalization.{key}",
                f"must be a list of {channels} finite floats (written with a decimal point)",
            )
    if not all(0 <= v <= 1 for v in raw["mean"]):
        _fail("dataset.normalization.mean", "values must lie in [0, 1]")
    if not all(v > 0 for v in raw["std"]):
        _fail("dataset.normalization.std", "values must be > 0")
    return {"mean": list(raw["mean"]), "std": list(raw["std"])}


def _check_dataset(raw):
    raw = _group(raw, DATASET_KEYS, "dataset", DATASET_OPTIONAL)
    if raw["id"] not in DATASETS:
        _fail("dataset.id", f"must be one of {list(DATASETS)}")
    spec = get_spec(raw["id"])
    seed = raw["projection_seed"]
    if not (_is_int(seed) and seed >= 0):
        _fail("dataset.projection_seed", "must be an integer >= 0")
    sums = raw["sha256"]
    if not isinstance(sums, dict) or set(sums) != set(spec.files):
        _fail("dataset.sha256", f"must map exactly {sorted(spec.files)} to hashes")
    for name, digest in sums.items():
        if not (isinstance(digest, str) and _HEX_64.fullmatch(digest)):
            _fail(f"dataset.sha256[{name!r}]", "must be 64 lowercase hex characters")
    out = {**raw, "sha256": dict(sums)}
    if spec.legacy:
        for key in DATASET_OPTIONAL:
            if key in raw:
                _fail(
                    f"dataset.{key}", f"is fixed for {spec.id} and cannot be configured"
                )
        return out
    for key in DATASET_OPTIONAL:
        if key not in raw:
            _fail("dataset", f"missing key '{key}': {spec.id} has no default for it")
    n_components = raw["n_components"]
    if not (_is_int(n_components) and 1 <= n_components <= spec.input_dim):
        _fail("dataset.n_components", f"must be an integer in 1..{spec.input_dim}")
    out["normalization"] = _check_normalization(raw["normalization"], 3)
    return out


def _check_seeds(raw):
    raw = _group(raw, SEEDS_KEYS, "seeds")
    for role in SEEDS_KEYS:
        seeds = raw[role]
        if not isinstance(seeds, list) or not all(_is_int(s) and s >= 0 for s in seeds):
            _fail(f"seeds.{role}", "must be a list of integers >= 0")
    try:
        validate_seed_lists(raw["selection"], raw["test"])
    except ValueError as error:
        _fail("seeds", str(error))
    return {role: list(raw[role]) for role in SEEDS_KEYS}


def _check_methods(raw):
    if not isinstance(raw, list) or not raw:
        _fail("methods", "must be a non-empty list")
    methods = []
    for index, entry in enumerate(raw):
        where = f"methods[{index}]"
        if not isinstance(entry, dict) or entry.get("name") not in METHODS:
            _fail(where, f"name must be one of {list(METHODS)}")
        extra = set(entry) - {"name", "beta"}
        if extra:
            _fail(where, f"unexpected key '{sorted(extra)[0]}'")
        name = entry["name"]
        if name == "ordinary":
            if "beta" in entry:
                _fail(where, "the ordinary method has no beta")
            beta = 0.0  # the value the API accepts and the bundle records
        else:
            if "beta" not in entry:
                _fail(where, "the relaxed method needs a beta")
            beta = entry["beta"]
            if not (_is_real(beta) and 0 <= beta <= 1):
                _fail(f"{where}.beta", "must be a number in [0, 1]")
            beta = float(beta)
        if (name, beta) in methods:
            _fail(where, f"duplicate method {name!r} with beta {beta:g}")
        methods.append((name, beta))
    return tuple(methods)


def _check_rates(raw, methods):
    if not isinstance(raw, dict) or raw.get("kind") not in RATE_KINDS:
        _fail("rates", f"kind must be one of {list(RATE_KINDS)}")
    if raw["kind"] == "grid":
        _group(raw, ("kind", "values"), "rates")
        values = raw["values"]
        if not isinstance(values, list) or not values:
            _fail("rates.values", "must be a non-empty list")
        if not all(_is_real(v) and v > 0 for v in values):
            _fail("rates.values", "must be finite numbers > 0")
        if any(b <= a for a, b in zip(values, values[1:])):
            _fail("rates.values", "must be strictly increasing")
        return {"kind": "grid", "values": [float(v) for v in values]}
    _group(raw, ("kind", "vectors"), "rates")
    vectors = raw["vectors"]
    names = sorted({name for name, _ in methods})
    if not isinstance(vectors, dict) or sorted(vectors) != names:
        _fail("rates.vectors", f"must have exactly one vector per method: {names}")
    return {
        "kind": "per_method",
        "vectors": {
            name: _vector(vectors[name], f"rates.vectors.{name}", control=False)
            for name in names
        },
    }


def _check_controls(raw):
    if not isinstance(raw, list) or not raw:
        _fail("controls", "must be a non-empty list of control vectors")
    controls = [
        _vector(vector, f"controls[{i}]", control=True) for i, vector in enumerate(raw)
    ]
    if len(set(controls)) != len(controls):
        _fail("controls", "duplicate control vectors")
    return tuple(controls)


def _number_key(value):
    return f"{value:g}"


def _expand(name, methods, rates, controls):
    cells = []
    for method, beta in methods:
        label = method if method == "ordinary" else f"{method}-b{_number_key(beta)}"
        if rates["kind"] == "grid":
            vectors = [
                (f"lr{_number_key(r)}", (r,) * N_DEGREE_GROUPS) for r in rates["values"]
            ]
        else:
            vector = rates["vectors"][method]
            vectors = [("r" + "_".join(_number_key(v) for v in vector), vector)]
        for rate_key, vector in vectors:
            for control in controls:
                control_key = "c" + "_".join(_number_key(v) for v in control)
                cells.append(
                    Cell(
                        id=f"{label}-{rate_key}-{control_key}",
                        method=method,
                        beta=beta,
                        base_rates=tuple(float(v) for v in vector),
                        control=control,
                    )
                )
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):  # pragma: no cover - guarded by the checks above
        raise ConfigError(f"{name}: cell ids are not unique")
    return tuple(cells)


# ------------------------------------------------------------------ entry points


def parse_config(raw):
    """Validate a parsed study object and expand it to cells."""
    raw = _group(raw, TOP_KEYS, "study")
    if raw["config_version"] != CONFIG_VERSION or not isinstance(
        raw["config_version"], str
    ):
        _fail("config_version", f"unsupported; expected {CONFIG_VERSION!r}")
    name = raw["name"]
    if not (isinstance(name, str) and _NAME.fullmatch(name)):
        _fail("name", "must be lowercase letters, digits and '-'")
    methods = _check_methods(raw["methods"])
    training = _group(raw["training"], TRAINING_KEYS, "training")
    for key in TRAINING_KEYS:
        _positive_int(training[key], f"training.{key}")
    replay = _group(raw["replay"], REPLAY_KEYS, "replay")
    _positive_int(replay["memory_per_class"], "replay.memory_per_class")
    if replay["sampling"] not in SAMPLING_POLICIES:
        _fail("replay.sampling", f"must be one of {sorted(SAMPLING_POLICIES)}")
    rates = _check_rates(raw["rates"], methods)
    controls = _check_controls(raw["controls"])
    dataset = _check_dataset(raw["dataset"])
    protocol = _check_protocol(raw["protocol"], get_spec(dataset["id"]))
    if not get_spec(dataset["id"]).legacy:
        _check_null_space_room(
            protocol,
            dataset,
            _positive_int(raw["n_ref_per_class"], "n_ref_per_class"),
            methods,
        )
    if replay["sampling"] == "class_balanced":
        sizes = protocol.get("experience_sizes", (2,) * 5)
        try:
            check_balanced_batch_size(
                training["batch_size"], derive_task_order(sizes), replay=True
            )
        except ValueError as error:
            _fail("training.batch_size", str(error))
    return StudyConfig(
        name=name,
        protocol=protocol,
        dataset=dataset,
        seeds=_check_seeds(raw["seeds"]),
        training=dict(training),
        replay=dict(replay),
        n_ref_per_class=_positive_int(raw["n_ref_per_class"], "n_ref_per_class"),
        methods=methods,
        rates=rates,
        controls=controls,
        cells=_expand(name, methods, rates, controls),
    )


def load_config(path):
    """Read and validate a study file (strict JSON, closed keys)."""
    path = Path(path)
    try:
        raw = parse_json(path.read_bytes())
    except (ValueError, OSError) as error:
        raise ConfigError(f"{path}: not valid JSON ({error})") from error
    try:
        return parse_config(raw)
    except ConfigError as error:
        raise ConfigError(f"{path.name}: {error}") from error


def canonical_json(value):
    """Deterministic JSON text, the basis of every fingerprint."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
