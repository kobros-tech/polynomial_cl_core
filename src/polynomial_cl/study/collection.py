# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Check a downloaded set of result bundles against its study.

The workflow uploads one artifact per cell, named ``core-results-<core_sha12>-<run_id>-<cell>``.
``check_collection`` takes the folder the artifacts were downloaded into (one sub-folder per
artifact) and reports every defect: a bundle that does not validate, a planned cell with no
bundle or with two, a bundle that belongs to no planned cell, a bundle whose content differs
from what the study configures (protocol, data, seeds, training, replay, method), and bundles
that disagree on the revisions, the workflow run or the environment.

The artifact name carries the cell id; the manifest carries the content. They must agree, so a
renamed or swapped artifact is caught.
"""

from pathlib import Path

from ..artifacts import parse_json, schema, validate_bundle
from . import provenance
from .config import StudyConfig
from .protocol import PROTOCOL_FILE, read_protocol_file, resolve_protocol, sha256_of
from .runner import EXECUTION_FORMAT, SEEDS_DIR, file_sha256, stable_tolerance

SAME_ACROSS_BUNDLES = (
    "core_sha",
    "stable_sha",
    "protocol",
    "dataset",
    "seeds",
    "training",
    "replay",
)


def cell_of_manifest(config, manifest):
    """The planned cell whose method, rates and control equal the manifest's, or ``None``."""
    method = manifest["method"]
    for cell in config.cells:
        if (
            method["name"] == cell.method
            and method["beta"] == cell.beta
            and method["base_rates"] == list(cell.base_rates)
            and method["degree_control"] == list(cell.control)
        ):
            return cell
    return None


def expected_content(config):
    """The manifest groups a bundle of this study must have, as configured."""
    return {
        "protocol": {
            "id": config.protocol["id"],
            "version": config.protocol["version"],
            "fingerprint": resolve_protocol(config).fingerprint,
        },
        "seeds": {role: list(config.seeds[role]) for role in schema.ROLES},
        "training": dict(config.training),
        "replay": dict(config.replay),
    }


def check_seed_executions(folder, manifest, cell, config):
    """Problems of ``logs/seeds/``: one execution record and log per run, all consistent.

    Every seed job keeps its own identity inside the bundle. Each record must name this
    study, cell, role and seed, the bundle's revisions, run, environment, dataset and protocol,
    and must come from the bundle's workflow run (any attempt up to the bundle's own).
    """
    seeds_dir = Path(folder) / schema.LOGS_DIR / SEEDS_DIR
    wanted = {}
    for entry in manifest["runs"]:
        key = schema.run_key(entry["role"], entry["seed"])
        wanted[f"{key}.execution.json"] = entry
        wanted[f"{key}.log"] = None
    present = {p.name for p in seeds_dir.iterdir()} if seeds_dir.is_dir() else set()
    problems = [
        f"{SEEDS_DIR}/{name} is missing" for name in sorted(set(wanted) - present)
    ]
    problems += [
        f"{SEEDS_DIR}/{name} is not expected" for name in sorted(present - set(wanted))
    ]
    for name, entry in wanted.items():
        if entry is None or name not in present:
            continue
        where = f"{SEEDS_DIR}/{name}"
        try:
            execution = parse_json((seeds_dir / name).read_bytes())
        except ValueError as error:
            problems.append(f"{where}: {error}")
            continue
        expected = {
            "format": EXECUTION_FORMAT,
            "study": config.name,
            "cell": cell.id,
            "role": entry["role"],
            "seed": entry["seed"],
            "status": "success",
            "core_sha": manifest["core_sha"],
            "stable_sha": manifest["stable_sha"],
            "environment": manifest["environment"],
            "dataset_sha256": manifest["dataset"]["sha256"],
            "protocol_fingerprint": manifest["protocol"]["fingerprint"],
        }
        if not isinstance(execution, dict):
            problems.append(f"{where}: must be an object")
            continue
        for key, value in expected.items():
            if key == "environment":
                # separate runners: the compatibility identity, not the machine's kernel release
                differences = provenance.environment_differences(
                    value, execution.get(key)
                )
                if differences:
                    problems.append(
                        f"{where}: environment differs from the bundle "
                        f"({provenance.describe_differences(differences)})"
                    )
            elif execution.get(key) != value:
                problems.append(f"{where}: {key} differs from the bundle")
        workflow = execution.get("workflow")
        if (
            not isinstance(workflow, dict)
            or workflow.get("run_id") != manifest["workflow"]["run_id"]
        ):
            problems.append(f"{where}: belongs to another workflow run")
        elif not (
            isinstance(workflow.get("run_attempt"), int)
            and 1 <= workflow["run_attempt"] <= manifest["workflow"]["run_attempt"]
        ):
            problems.append(f"{where}: run_attempt is not within the bundle's attempts")
    return problems


def _differences(found, expected, prefix=""):
    """Paths (two levels deep) at which two resolved sections differ."""
    if not (isinstance(found, dict) and isinstance(expected, dict)):
        return [prefix] if found != expected else []
    paths = []
    for key in sorted(set(found) | set(expected)):
        path = f"{prefix}.{key}" if prefix else key
        if found.get(key) != expected.get(key):
            deeper = (
                _differences(found.get(key), expected.get(key), path)
                if not prefix
                else []
            )
            paths += deeper or [path]
    return paths


def check_protocol_file(folder, resolved):
    """Problems of ``logs/protocol.json`` against the protocol rebuilt from the study file."""
    path = Path(folder) / schema.LOGS_DIR / PROTOCOL_FILE
    if not path.is_file():
        return [f"{schema.LOGS_DIR}/{PROTOCOL_FILE} is missing"]
    data = path.read_bytes()
    try:
        found = read_protocol_file(data)
    except ValueError as error:
        return [f"{schema.LOGS_DIR}/{PROTOCOL_FILE}: {error}"]
    expected = resolved.file_object()
    where = f"{schema.LOGS_DIR}/{PROTOCOL_FILE}"
    problems = []
    if set(found) != set(expected):
        problems.append(
            f"{where} has the keys {sorted(found)}, expected {sorted(expected)}"
        )
    try:
        if found["resolved_sha256"] != sha256_of(found["resolved"]):
            problems.append(
                f"{where}: resolved_sha256 does not match its resolved section"
            )
    except (KeyError, ValueError):
        problems.append(f"{where}: resolved section or its checksum is unusable")
    for section in ("resolved", "description", "resolved_sha256"):
        if found.get(section) != expected[section]:
            where_differs = (
                _differences(found.get(section), expected[section])
                if section != "resolved_sha256"
                else []
            )
            detail = f" ({', '.join(where_differs)})" if where_differs else ""
            problems.append(
                f"{where}: {section} differs from the study's resolved protocol{detail}"
            )
    if (
        not problems and data != resolved.file_bytes()
    ):  # pragma: no cover - implied above
        problems.append(f"{where} is not the file the study's protocol produces")
    return problems


def _artifact_cell(name):
    """The cell id inside an artifact name ``core-results-<sha12>-<run_id>-<cell>``."""
    parts = name.split("-", 4)
    if len(parts) != 5 or parts[:2] != ["core", "results"]:
        return None
    return parts[4]


def check_collection(config: StudyConfig, root, *, expected_core_sha=None):
    """Return every problem of the collection under ``root`` (empty means complete)."""
    problems = []
    root = Path(root)
    folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not folders:
        return [f"{root}: no bundle folders"]
    wanted = expected_content(config)
    resolved = resolve_protocol(config)
    seen = {}
    manifests = {}
    protocol_files = {}
    for folder in folders:
        found = validate_bundle(folder)
        problems += [f"{folder.name}: {p}" for p in found]
        if found:
            continue
        manifest = parse_json((folder / schema.MANIFEST_FILE).read_bytes())
        manifests[folder.name] = manifest
        cell = cell_of_manifest(config, manifest)
        if cell is None:
            problems.append(
                f"{folder.name}: method/rates/control match no planned cell"
            )
            continue
        named = _artifact_cell(folder.name)
        if named != cell.id:
            problems.append(
                f"{folder.name}: the artifact name says cell {named!r} but the content "
                f"is cell {cell.id!r}"
            )
        seen.setdefault(cell.id, []).append(folder.name)
        problems += [
            f"{folder.name}: {p}"
            for p in check_seed_executions(folder, manifest, cell, config)
        ]
        for key, value in wanted.items():
            if manifest[key] != value:
                problems.append(f"{folder.name}: {key} differs from the study")
        found_file = check_protocol_file(folder, resolved)
        problems += [f"{folder.name}: {p}" for p in found_file]
        if not found_file:
            protocol_files[folder.name] = file_sha256(
                folder / schema.LOGS_DIR / PROTOCOL_FILE
            )
        if manifest["dataset"]["sha256"] != config.dataset["sha256"]:
            problems.append(f"{folder.name}: dataset checksums differ from the study")
        if manifest["dataset"]["projection_seed"] != config.dataset["projection_seed"]:
            problems.append(f"{folder.name}: projection seed differs from the study")
        if manifest["method"]["n_ref_per_class"] != config.n_ref_per_class:
            problems.append(f"{folder.name}: n_ref_per_class differs from the study")
        if manifest["method"]["tol"] != stable_tolerance():
            problems.append(f"{folder.name}: tol differs from stable's tolerance")
        if expected_core_sha and manifest["core_sha"] != expected_core_sha:
            problems.append(f"{folder.name}: core_sha is not {expected_core_sha}")
    for cell_id in config.cell_ids:
        count = len(seen.get(cell_id, []))
        if count == 0:
            problems.append(f"cell {cell_id}: no bundle")
        elif count > 1:
            problems.append(f"cell {cell_id}: {count} bundles ({seen[cell_id]})")
    names = list(manifests.values())
    for key in SAME_ACROSS_BUNDLES:
        if len({_key(m[key]) for m in names}) > 1:
            problems.append(f"bundles disagree on {key}")
    if len(set(protocol_files.values())) > 1:
        problems.append(f"bundles disagree on {schema.LOGS_DIR}/{PROTOCOL_FILE}")
    # Different attempts of one run are fine: "re-run failed jobs" mixes them legitimately.
    if len({m["workflow"]["run_id"] for m in names}) > 1:
        problems.append("bundles disagree on workflow.run_id")
    return problems


def _key(value):
    return repr(sorted(value.items())) if isinstance(value, dict) else repr(value)


def collection_index(config, root):
    """Plain summary of a checked collection: what ran, with which revisions."""
    root = Path(root)
    manifests = [
        parse_json((p / schema.MANIFEST_FILE).read_bytes())
        for p in sorted(root.iterdir())
        if p.is_dir()
    ]
    first = manifests[0]
    first_folder = next(p for p in sorted(root.iterdir()) if p.is_dir())
    protocol_file = read_protocol_file(
        (first_folder / schema.LOGS_DIR / PROTOCOL_FILE).read_bytes()
    )
    return {
        "study": config.name,
        "cells": len(manifests),
        "runs_per_cell": config.runs_per_cell,
        "core_sha": first["core_sha"],
        "stable_sha": first["stable_sha"],
        "workflow": first["workflow"],
        "protocol": first["protocol"],
        "resolved_sha256": protocol_file["resolved_sha256"],
        "bundle_checksum_files": {
            p.name: file_sha256(p / schema.CHECKSUM_FILE)
            for p in sorted(root.iterdir())
            if p.is_dir()
        },
    }
