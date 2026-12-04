# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Run one cell of a study and write it as a schema-2.0 result bundle.

``load_study_data`` verifies the dataset files against the checksums in the study before any
run (a mismatch stops everything). ``run_cell`` then runs the cell's method over every
selection seed on a validation split carved out of the training data and over every test seed
on the test data, builds the manifest, writes ``manifest.json``, ``runs/<role>-<seed>.json``,
``logs/`` and ``SHA256SUMS``, and validates the finished bundle with the core-side validator.
A bundle that does not validate is deleted, so an invalid result is never left behind.

Nothing is tuned or selected here: every candidate of the study is run exactly as configured
and recorded.
"""

import hashlib
import inspect
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import stable_cl

from ..artifacts import check_bundle, schema
from ..continual import (
    holdout_split,
    make_feature_data,
    make_task_plan,
    run_condition,
)
from ..continual.experiment import FeatureData
from ..data.mnist import FILES, load_projected_mnist
from . import provenance
from .config import StudyConfig

ROLES = schema.ROLES


class DatasetError(RuntimeError):
    """The dataset files do not match the checksums of the study."""


@dataclass(frozen=True)
class StudyData:
    """What every run of a study uses: the two data sets and the verified file hashes."""

    selection: FeatureData  # fit part of the training data / its validation part
    test: FeatureData  # the full training data / the test set
    sha256: dict


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_study_data(config, data_dir, *, download=True):
    """Verified, projected data. Every file must match ``config.dataset['sha256']``."""
    from ..data.mnist import fetch

    root = Path(data_dir)
    expected = config.dataset["sha256"]
    found = {}
    for name in FILES.values():
        path = fetch(root, name) if download else root / name
        if not path.is_file():
            raise DatasetError(f"{path} is missing and downloading is off")
        found[name] = file_sha256(path)
        if found[name] != expected[name]:
            raise DatasetError(
                f"{name}: sha256 {found[name]} does not match the study's {expected[name]}"
            )
    train_x, train_y, test_x, test_y = load_projected_mnist(
        root, config.dataset["projection_seed"], download=False
    )
    fit = holdout_split(train_x, train_y, config.protocol["validation_fraction"])
    return StudyData(
        selection=make_feature_data(*fit),
        test=make_feature_data(train_x, train_y, test_x, test_y),
        sha256=found,
    )


def stable_tolerance():
    """The tolerance ``stable_cl.null_basis`` applies when core does not pass one."""
    return float(inspect.signature(stable_cl.null_basis).parameters["tol"].default)


def _run_entry(role, seed, record, seconds):
    return {
        "seed": seed,
        "role": role,
        "accuracy_matrix": record["accuracy_matrix"],
        "spectral_bound": record["spectral_bound_by_task"],
        "time_s": float(seconds),
    }


def run_seeds(config, cell, data, role, log):
    """The run entries of one cell for every seed of ``role``."""
    entries = []
    dataset = data.selection if role == "selection" else data.test
    for seed in config.seeds[role]:
        tasks, memory = make_task_plan(
            dataset.train_y, seed, config.replay["memory_per_class"]
        )
        timings = {}
        record = run_condition(
            config.protocol["condition"],
            dataset,
            tasks,
            memory,
            seed=seed,
            epochs=config.training["epochs"],
            learning_rate=list(cell.base_rates),
            batch_size=config.training["batch_size"],
            method=cell.method,
            beta=cell.beta,
            replay=True,
            n_ref_per_class=config.n_ref_per_class,
            sampling=config.replay["sampling"],
            degree_control_factors=list(cell.control),
            timings=timings,
        )
        entries.append(_run_entry(role, seed, record, timings["total_seconds"]))
        log(
            f"{role} seed {seed}: final accuracy {record['final_mean_accuracy']:.4f}, "
            f"forgetting {record['mean_forgetting']:.4f} "
            f"({timings['total_seconds']:.1f}s)"
        )
    return entries


def build_manifest(config, cell, entries, *, sha, stable, workflow, environment, data):
    return {
        "schema_version": schema.SCHEMA_VERSION,
        "api_generation": schema.API_GENERATION,
        "core_sha": sha,
        "stable_sha": stable,
        "workflow": dict(workflow),
        "dataset": {
            "id": config.dataset["id"],
            "sha256": dict(data.sha256),
            "projection_seed": config.dataset["projection_seed"],
        },
        "protocol": {
            "id": config.protocol["id"],
            "version": config.protocol["version"],
            "fingerprint": provenance.protocol_fingerprint(config.protocol),
        },
        "seeds": {role: list(config.seeds[role]) for role in ROLES},
        "method": {
            "name": cell.method,
            "beta": cell.beta,
            "tol": stable_tolerance(),
            "n_ref_per_class": config.n_ref_per_class,
            "base_rates": list(cell.base_rates),
            "degree_control": list(cell.control),
        },
        "replay": dict(config.replay),
        "training": dict(config.training),
        "environment": dict(environment),
        "runs": entries,
    }


def _dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def write_checksums(root):
    """``SHA256SUMS``: ``sha256sum`` lines for every file of the bundle except itself."""
    root = Path(root)
    lines = []
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = file.relative_to(root).as_posix()
        if rel != schema.CHECKSUM_FILE:
            lines.append(f"{file_sha256(file)}  {rel}")
    (root / schema.CHECKSUM_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bundle(output_root, manifest, log_lines):
    """Write and validate the bundle; returns its directory (deleted again if invalid)."""
    name = schema.directory_name(manifest["core_sha"], manifest["workflow"]["run_id"])
    root = Path(output_root) / name
    if root.exists():
        raise FileExistsError(f"{root} already exists")
    (root / schema.RUNS_DIR).mkdir(parents=True)
    (root / schema.LOGS_DIR).mkdir()
    try:
        (root / schema.MANIFEST_FILE).write_text(_dump(manifest), encoding="utf-8")
        for entry in manifest["runs"]:
            key = schema.run_key(entry["role"], entry["seed"])
            (root / schema.RUNS_DIR / f"{key}.json").write_text(
                _dump(entry), encoding="utf-8"
            )
        (root / schema.LOGS_DIR / "run.log").write_text(
            "\n".join(log_lines) + "\n", encoding="utf-8"
        )
        write_checksums(root)
        check_bundle(root, check_directory_name=True)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def run_cell(
    config: StudyConfig,
    cell_id,
    output_root,
    data: StudyData,
    *,
    allow_local=False,
    environ=None,
    log=print,
):
    """Run one cell over all its seeds and write the validated bundle; returns its path."""
    cell = config.cell(cell_id)
    sha = provenance.core_sha(environ=environ)
    stable = provenance.stable_sha()
    workflow = provenance.workflow_info(environ, allow_local=allow_local)
    environment = provenance.environment_info(environ)
    lines = []

    def record_line(text):
        lines.append(text)
        log(text)

    record_line(f"cell {cell.id}: {config.name}, core {sha[:12]}, stable {stable[:12]}")
    started = time.perf_counter()
    entries = []
    for role in ROLES:
        entries += run_seeds(config, cell, data, role, record_line)
    record_line(f"done in {time.perf_counter() - started:.1f}s")
    manifest = build_manifest(
        config,
        cell,
        entries,
        sha=sha,
        stable=stable,
        workflow=workflow,
        environment=environment,
        data=data,
    )
    return write_bundle(output_root, manifest, lines)
