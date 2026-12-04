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
from .runner import file_sha256, stable_tolerance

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
            "fingerprint": provenance.protocol_fingerprint(config.protocol),
        },
        "seeds": {role: list(config.seeds[role]) for role in schema.ROLES},
        "training": dict(config.training),
        "replay": dict(config.replay),
    }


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
    seen = {}
    manifests = {}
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
        for key, value in wanted.items():
            if manifest[key] != value:
                problems.append(f"{folder.name}: {key} differs from the study")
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
    return {
        "study": config.name,
        "cells": len(manifests),
        "runs_per_cell": config.runs_per_cell,
        "core_sha": first["core_sha"],
        "stable_sha": first["stable_sha"],
        "workflow": first["workflow"],
        "protocol": first["protocol"],
        "bundle_checksum_files": {
            p.name: file_sha256(p / schema.CHECKSUM_FILE)
            for p in sorted(root.iterdir())
            if p.is_dir()
        },
    }
