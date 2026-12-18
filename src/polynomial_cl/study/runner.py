# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Run the seed jobs of a study and assemble them into schema-2.0 result bundles.

The unit of execution is one *seed job*: one cell, one role (``selection`` or ``test``), one
seed. ``run_seed`` runs it and returns a ``SeedRecord``: the run entry exactly as it will appear
in the bundle, the log of that run, and an execution record (core and stable revision, workflow
run and attempt, environment, verified dataset checksums). A seed record is written as three
files (``run.json``, ``run.log``, ``execution.json``) so that every job can be stored, inspected
and retried on its own.

``assemble_cell`` turns the seed records of one cell into the bundle: ``manifest.json``,
``runs/<role>-<seed>.json``, ``logs/`` (with every seed's execution record and log under
``logs/seeds/``) and ``SHA256SUMS``, and validates it with the core-side validator. A cell
with a missing seed is never assembled: the missing seeds are reported by name and the others
stay untouched. If a seed has records from several attempts of one workflow run, the latest
attempt is used. ``run_cell`` runs every seed of a cell in one process and assembles it, through
the same two functions, for local use.

``load_study_data`` verifies the dataset files against the checksums in the study before any
run (a mismatch stops everything). Nothing is tuned or selected here: every candidate of the
study is run exactly as configured and recorded.
"""

import hashlib
import inspect
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import stable_cl

from ..artifacts import check_bundle, parse_json, schema
from ..continual import (
    holdout_split,
    make_feature_data,
    make_task_plan,
    run_condition,
)
from ..continual.experiences import seen_counts
from ..continual.experiment import FeatureData
from ..data.registry import get_spec
from . import provenance
from .config import StudyConfig
from .protocol import PROTOCOL_FILE, resolve_protocol

ROLES = schema.ROLES


class DatasetError(RuntimeError):
    """The dataset files do not match the checksums of the study."""


class ProtocolMismatch(RuntimeError):
    """What a run did differs from the protocol it is about to be described as."""


@dataclass(frozen=True)
class StudyData:
    """What every run of a study uses: the two data sets and the verified file hashes."""

    selection: FeatureData | None = (
        None  # fit part of the training data / its validation part
    )
    test: FeatureData | None = None  # the full training data / the test set
    sha256: dict | None = None
    resolved: object = (
        None  # the ResolvedProtocol the data was relabelled and split with
    )


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_study_data(config, data_dir, *, download=True, roles=ROLES):
    """Verified, projected data. Every file must match ``config.dataset['sha256']``.

    Only the data of ``roles`` is built (a seed job needs one role); the files are always all
    verified.
    """
    spec = get_spec(config.dataset["id"])
    resolved = resolve_protocol(config)
    root = Path(data_dir)
    expected = config.dataset["sha256"]
    found = {}
    for name in spec.files:
        path = spec.fetch(root, name) if download else root / name
        if not path.is_file():
            raise DatasetError(f"{path} is missing and downloading is off")
        found[name] = file_sha256(path)
        if found[name] != expected[name]:
            raise DatasetError(
                f"{name}: sha256 {found[name]} does not match the study's {expected[name]}"
            )
    train_x, train_y, test_x, test_y = spec.load(root, config.dataset, download=False)
    # The original labels become the internal ones exactly once, here, from the resolved
    # protocol; the hold-out uses the resolved fraction and seed.
    train_y, test_y = resolved.relabel(train_y), resolved.relabel(test_y)
    selection = test = None
    if "selection" in roles:
        fit = holdout_split(
            train_x,
            train_y,
            resolved.validation_fraction,
            seed=resolved.validation_seed,
        )
        selection = make_feature_data(*fit)
    if "test" in roles:
        test = make_feature_data(train_x, train_y, test_x, test_y)
    return StudyData(selection=selection, test=test, sha256=found, resolved=resolved)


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


def check_executed(record, resolved):
    """Raise ``ProtocolMismatch`` unless the run did what ``resolved`` says it did.

    The description of a bundle is generated from the resolved protocol; this is the check that
    the run it describes really used it: matrix size, degrees, which classes were in each pool.
    """
    seen = seen_counts(resolved.task_order)
    if len(record["accuracy_matrix"]) != resolved.n_experiences:
        raise ProtocolMismatch(
            "the accuracy matrix does not have one row per experience"
        )
    if record["active_degree_by_task"] != list(resolved.degrees):
        raise ProtocolMismatch(
            "the degrees the run used differ from the resolved protocol"
        )
    for task, log in enumerate(record["sampling_by_task"]):
        pool = log["pool_sizes_by_class"]
        support = [c for c, size in enumerate(pool) if size > 0]
        if len(pool) != resolved.n_classes or support != list(range(seen[task])):
            raise ProtocolMismatch(
                f"experience {task}: the training pool does not hold exactly the classes "
                f"0..{seen[task] - 1} of the resolved protocol"
            )


EXECUTION_FORMAT = 1
SEED_FILES = ("run.json", "run.log", "execution.json")
SEEDS_DIR = "seeds"  # under logs/ in a bundle


class IncompleteCell(RuntimeError):
    """A cell has no record for some of its seeds; nothing was assembled."""

    def __init__(self, cell, missing):
        self.cell, self.missing = cell, list(missing)
        listed = ", ".join(f"{role} seed {seed}" for role, seed in self.missing)
        super().__init__(f"cell {cell}: missing {listed}")


class SeedRecordError(ValueError):
    """The seed records of a cell contradict each other, the study or the checkout."""


@dataclass(frozen=True)
class SeedRecord:
    """The result and the identity of one seed job."""

    entry: dict  # the run entry, exactly as it appears in the bundle
    log: str
    execution: dict


def _dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def run_seed(
    config,
    cell,
    data,
    role,
    seed,
    *,
    allow_local=False,
    environ=None,
    log=print,
):
    """Run one seed of one cell and return its ``SeedRecord``."""
    if seed not in config.seeds[role]:
        raise ValueError(f"{seed} is not a {role} seed of {config.name}")
    dataset = data.selection if role == "selection" else data.test
    if dataset is None:
        raise ValueError(f"the data was not loaded for role {role!r}")
    sha = provenance.core_sha(environ=environ)
    stable = provenance.stable_sha()
    workflow = provenance.workflow_info(environ, allow_local=allow_local)
    environment = provenance.environment_info(environ)
    resolved = data.resolved or resolve_protocol(config)
    memory_per_class = config.replay["memory_per_class"]
    tasks, memory = make_task_plan(
        dataset.train_y, seed, memory_per_class, resolved.task_order
    )
    smallest = min(len(rows) for rows in memory.values())
    if smallest != memory_per_class:
        raise ProtocolMismatch(
            f"replay.memory_per_class is {memory_per_class} but a class has only "
            f"{smallest} training examples; the recorded memory would not be the real one"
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
        task_order=resolved.task_order,
        degrees=resolved.degrees,
    )
    check_executed(record, resolved)
    text = (
        f"{role} seed {seed}: final accuracy {record['final_mean_accuracy']:.4f}, "
        f"forgetting {record['mean_forgetting']:.4f} ({timings['total_seconds']:.1f}s)"
    )
    log(text)
    execution = {
        "format": EXECUTION_FORMAT,
        "study": config.name,
        "cell": cell.id,
        "role": role,
        "seed": seed,
        "status": "success",
        "core_sha": sha,
        "stable_sha": stable,
        "workflow": dict(workflow),
        "environment": dict(environment),
        "dataset_sha256": dict(data.sha256),
        "protocol_fingerprint": resolved.fingerprint,
    }
    return SeedRecord(
        entry=_run_entry(role, seed, record, timings["total_seconds"]),
        log=text,
        execution=execution,
    )


def write_seed_record(record, directory):
    """Write ``run.json``, ``run.log`` and ``execution.json`` into a new directory."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(_dump(record.entry), encoding="utf-8")
    (directory / "run.log").write_text(record.log + "\n", encoding="utf-8")
    (directory / "execution.json").write_text(_dump(record.execution), encoding="utf-8")
    return directory


def read_seed_record(directory):
    """Read a seed record back (strict JSON); ``SeedRecordError`` if it is not one."""
    directory = Path(directory)
    try:
        entry = parse_json((directory / "run.json").read_bytes())
        execution = parse_json((directory / "execution.json").read_bytes())
        log = (directory / "run.log").read_text(encoding="utf-8").rstrip("\n")
    except (OSError, ValueError) as error:
        raise SeedRecordError(
            f"{directory.name}: unreadable seed record ({error})"
        ) from error
    if not (isinstance(entry, dict) and isinstance(execution, dict)):
        raise SeedRecordError(
            f"{directory.name}: run.json and execution.json must be objects"
        )
    return SeedRecord(entry=entry, log=log, execution=execution)


def _latest_records(config, cell, seed_root):
    """The usable record of every (role, seed) of ``cell`` under ``seed_root``."""
    found = {}
    root = Path(seed_root)
    for directory in (
        sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    ):
        if not (directory / "execution.json").is_file():
            continue
        record = read_seed_record(directory)
        execution = record.execution
        if execution.get("cell") != cell.id:
            continue
        if execution.get("study") != config.name:
            raise SeedRecordError(
                f"{directory.name}: belongs to study {execution.get('study')!r}, not {config.name!r}"
            )
        role, seed = execution.get("role"), execution.get("seed")
        if (record.entry.get("role"), record.entry.get("seed")) != (role, seed):
            raise SeedRecordError(
                f"{directory.name}: run.json and execution.json disagree"
            )
        if role not in ROLES or seed not in config.seeds[role]:
            raise SeedRecordError(
                f"{directory.name}: {role} seed {seed} is not planned"
            )
        attempt = execution["workflow"]["run_attempt"]
        kept = found.get((role, seed))
        if kept is None or attempt > kept[0]:
            found[(role, seed)] = (attempt, record)
        elif attempt == kept[0]:
            raise SeedRecordError(
                f"{role} seed {seed}: two records of attempt {attempt}"
            )
    return {key: record for key, (_, record) in found.items()}


def _check_consistent(config, records, sha, stable, workflow, resolved):
    """The seed records of one cell must come from one run, one checkout, one environment."""
    (first_key, first_record), *_ = records.items()
    first = first_record.execution
    for (role, seed), record in records.items():
        execution = record.execution
        where = f"{role} seed {seed}"
        if execution["core_sha"] != sha:
            raise SeedRecordError(
                f"{where}: ran at core {execution['core_sha']}, not {sha}"
            )
        if execution["stable_sha"] != stable:
            raise SeedRecordError(f"{where}: ran with another stable revision")
        if execution["workflow"]["run_id"] != workflow["run_id"]:
            raise SeedRecordError(f"{where}: belongs to another workflow run")
        # The seed jobs run on separate machines: compare what makes a result comparable (Python,
        # NumPy, BLAS threads, OS, architecture, libc), not the machine's kernel release. Every
        # record keeps its complete environment either way.
        differences = provenance.environment_differences(
            first["environment"], execution["environment"]
        )
        if differences:
            raise SeedRecordError(
                f"{where}: ran in another environment than {first_key[0]} seed "
                f"{first_key[1]} ({provenance.describe_differences(differences)})"
            )
        if execution["dataset_sha256"] != config.dataset["sha256"]:
            raise SeedRecordError(f"{where}: dataset checksums differ from the study")
        if execution["protocol_fingerprint"] != resolved.fingerprint:
            raise SeedRecordError(f"{where}: protocol differs from the study")
        if execution["status"] != "success":
            raise SeedRecordError(f"{where}: status is {execution['status']!r}")


def build_manifest(
    config,
    cell,
    entries,
    *,
    sha,
    stable,
    workflow,
    environment,
    dataset_sha256,
    resolved,
):
    return {
        "schema_version": schema.SCHEMA_VERSION,
        "api_generation": schema.API_GENERATION,
        "core_sha": sha,
        "stable_sha": stable,
        "workflow": dict(workflow),
        "dataset": {
            "id": config.dataset["id"],
            "sha256": dict(dataset_sha256),
            "projection_seed": config.dataset["projection_seed"],
        },
        "protocol": {
            "id": config.protocol["id"],
            "version": config.protocol["version"],
            "fingerprint": resolved.fingerprint,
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


def write_checksums(root):
    """``SHA256SUMS``: ``sha256sum`` lines for every file of the bundle except itself."""
    root = Path(root)
    lines = []
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = file.relative_to(root).as_posix()
        if rel != schema.CHECKSUM_FILE:
            lines.append(f"{file_sha256(file)}  {rel}")
    (root / schema.CHECKSUM_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bundle(
    output_root, manifest, log_lines, seed_files=None, *, cell=None, protocol_file=None
):
    """Write and validate the bundle; returns its directory (never left behind if invalid).

    ``seed_files`` maps names under ``logs/seeds/`` to text. ``protocol_file`` (bytes) becomes
    ``logs/protocol.json``, written as given so that no platform can translate its newline.
    With ``cell`` the directory is named ``<bundle name>-<cell>``, the name its artifact has in
    a collection of many cells.
    """
    name = schema.directory_name(manifest["core_sha"], manifest["workflow"]["run_id"])
    output_root = Path(output_root)
    final = output_root / (f"{name}-{cell}" if cell else name)
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_root))
    root = (
        staging / name
    )  # validated under its schema name, then moved to its final one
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
        if protocol_file is not None:
            (root / schema.LOGS_DIR / PROTOCOL_FILE).write_bytes(protocol_file)
        for relative, text in sorted((seed_files or {}).items()):
            target = root / schema.LOGS_DIR / SEEDS_DIR / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        write_checksums(root)
        check_bundle(root, check_directory_name=True)
        os.replace(root, final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return final


def assemble_cell(
    config: StudyConfig,
    cell_id,
    seed_root,
    output_root,
    *,
    allow_local=False,
    environ=None,
    log=print,
    name_with_cell=False,
):
    """Assemble the bundle of one cell from its seed records; returns its path.

    Raises ``IncompleteCell`` (naming every missing seed) if any seed has no record, and
    ``SeedRecordError`` if the records contradict each other or the study. The checkout,
    stable revision and workflow run of the assembling process must be those of the records.
    """
    cell = config.cell(cell_id)
    records = _latest_records(config, cell, seed_root)
    wanted = [(role, seed) for role in ROLES for seed in config.seeds[role]]
    missing = [key for key in wanted if key not in records]
    if missing:
        raise IncompleteCell(cell.id, missing)
    sha = provenance.core_sha(environ=environ)
    stable = provenance.stable_sha()
    workflow = provenance.workflow_info(environ, allow_local=allow_local)
    resolved = resolve_protocol(config)
    _check_consistent(config, records, sha, stable, workflow, resolved)
    ordered = [records[key] for key in wanted]
    lines = [f"cell {cell.id}: {config.name}, core {sha[:12]}, stable {stable[:12]}"]
    lines += [record.log for record in ordered]
    total = sum(record.entry["time_s"] for record in ordered)
    lines.append(f"done: {len(ordered)} runs, {total:.1f}s of run time")
    seed_files = {}
    for (role, seed), record in zip(wanted, ordered):
        key = schema.run_key(role, seed)
        seed_files[f"{key}.execution.json"] = _dump(record.execution)
        seed_files[f"{key}.log"] = record.log + "\n"
    manifest = build_manifest(
        config,
        cell,
        [record.entry for record in ordered],
        sha=sha,
        stable=stable,
        workflow=workflow,
        environment=ordered[0].execution["environment"],
        dataset_sha256=config.dataset["sha256"],
        resolved=resolved,
    )
    for line in lines:
        log(line)
    return write_bundle(
        output_root,
        manifest,
        lines,
        seed_files,
        cell=cell.id if name_with_cell else None,
        protocol_file=resolved.file_bytes(),
    )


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
    """Run one cell over all its seeds in this process and write its validated bundle.

    The same two steps as the workflow's separate jobs: ``run_seed`` for every seed, then
    ``assemble_cell``.
    """
    cell = config.cell(cell_id)
    if data.resolved is not None and data.resolved != resolve_protocol(config):
        raise ProtocolMismatch(
            "the data was prepared with a different protocol than the study's"
        )
    with tempfile.TemporaryDirectory() as scratch:
        for role in ROLES:
            for seed in config.seeds[role]:
                record = run_seed(
                    config,
                    cell,
                    data,
                    role,
                    seed,
                    allow_local=allow_local,
                    environ=environ,
                    log=log,
                )
                write_seed_record(record, Path(scratch) / schema.run_key(role, seed))
        return assemble_cell(
            config,
            cell.id,
            scratch,
            output_root,
            allow_local=allow_local,
            environ=environ,
            log=log,
        )
