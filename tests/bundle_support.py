# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Synthetic schema-2.0 bundles for the validator tests.

Nothing here runs an experiment: every value is a made-up constant. ``make_bundle`` writes a
valid bundle, and the ``edit_*`` helpers change one thing and rewrite ``SHA256SUMS`` so that
a test triggers exactly the defect it names.
"""

import copy
import hashlib
import json
from pathlib import Path

from polynomial_cl.artifacts import schema

CORE_SHA = "0123456789abcdef0123456789abcdef01234567"
STABLE_SHA = "b6dbd86c3fc76f888c5c69167ed09ac03cc34a5d"
HEX64 = "ab" * 32
SELECTION = [0, 1]
TEST = [2, 3]

MATRIX = [[0.9, None, None], [0.8, 0.85, None], [0.7, 0.75, 0.8]]


def run_record(role, seed, method, matrix=None):
    return {
        "seed": seed,
        "role": role,
        "accuracy_matrix": copy.deepcopy(MATRIX if matrix is None else matrix),
        "spectral_bound": None if method == "ordinary" else [0.0, 0.01, 0.02],
        "time_s": 1.5,
    }


def valid_manifest(method="relaxed", run_id=12345, control=(1, 1, 1, 1)):
    runs = [run_record("selection", s, method) for s in SELECTION]
    runs += [run_record("test", s, method) for s in TEST]
    return {
        "schema_version": "2.0",
        "api_generation": "v2",
        "core_sha": CORE_SHA,
        "stable_sha": STABLE_SHA,
        "workflow": {
            "run_id": run_id,
            "run_attempt": 1,
            "url": f"https://example.invalid/actions/runs/{run_id}",
            "workflow_path": ".github/workflows/experiments.yml",
        },
        "dataset": {
            "id": "synthetic-digits",
            "sha256": {"train.bin": HEX64, "test.bin": "cd" * 32},
            "projection_seed": 0,
        },
        "protocol": {"id": "synthetic-protocol", "version": "1", "fingerprint": HEX64},
        "seeds": {"selection": list(SELECTION), "test": list(TEST)},
        "method": {
            "name": method,
            "beta": 0.5,
            "tol": 1e-10,
            "n_ref_per_class": 3,
            "base_rates": [0.1, 0.1, 0.1, 0.1],
            "degree_control": list(control),
        },
        "replay": {"memory_per_class": 10, "sampling": "random"},
        "training": {"epochs": 1, "batch_size": 32},
        "environment": {
            "python": "3.9.25",
            "numpy": "1.26.4",
            "platform": "Linux-synthetic",
            "blas_threads": 1,
        },
        "runs": runs,
    }


def dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def write_checksums(root):
    """Rewrite SHA256SUMS to match every file of the bundle except itself."""
    root = Path(root)
    lines = []
    for file in sorted(
        p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
    ):
        rel = file.relative_to(root).as_posix()
        if rel != schema.CHECKSUM_FILE:
            lines.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {rel}")
    (root / schema.CHECKSUM_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_bundle(parent, manifest=None, *, name=None, logs=None, **options):
    """Write a valid bundle under ``parent`` and return its directory."""
    manifest = valid_manifest(**options) if manifest is None else manifest
    name = name or schema.directory_name(
        manifest["core_sha"], manifest["workflow"]["run_id"]
    )
    root = Path(parent) / name
    (root / schema.RUNS_DIR).mkdir(parents=True)
    (root / schema.MANIFEST_FILE).write_text(dump(manifest), encoding="utf-8")
    for entry in manifest["runs"]:
        file = (
            root
            / schema.RUNS_DIR
            / f"{schema.run_key(entry['role'], entry['seed'])}.json"
        )
        file.write_text(dump(entry), encoding="utf-8")
    for rel, text in (logs or {}).items():
        file = root / schema.LOGS_DIR / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    write_checksums(root)
    return root


def load_manifest(root):
    return json.loads((Path(root) / schema.MANIFEST_FILE).read_text(encoding="utf-8"))


def edit_manifest(root, change, *, runs_too=False):
    """Apply ``change(manifest)``, rewrite the manifest and the checksums.

    With ``runs_too`` the run files are rewritten from the changed ``runs`` entries, so the
    manifest and its run files still agree and only the edited field is wrong.
    """
    root = Path(root)
    manifest = load_manifest(root)
    change(manifest)
    (root / schema.MANIFEST_FILE).write_text(dump(manifest), encoding="utf-8")
    if runs_too:
        for entry in manifest["runs"]:
            if "role" not in entry or "seed" not in entry:
                continue  # no file name can be derived; the validator reports the entry
            key = schema.run_key(entry["role"], entry["seed"])
            (root / schema.RUNS_DIR / f"{key}.json").write_text(
                dump(entry), encoding="utf-8"
            )
    write_checksums(root)
    return manifest


def write_raw(root, rel, text):
    """Replace one file with raw text and rewrite the checksums."""
    (Path(root) / rel).write_text(text, encoding="utf-8")
    write_checksums(root)
