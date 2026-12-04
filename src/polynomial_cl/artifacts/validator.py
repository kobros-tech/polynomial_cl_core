# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Validate a core result bundle against schema 2.0.

``validate_bundle`` returns every problem it finds as a list of strings (empty means valid);
``check_bundle`` raises ``BundleError`` carrying that list. The validator reads files only. It
uses the standard library alone, imports neither bench nor ``stable_cl``, and checks format
and consistency, not provenance: the real GitHub run, the stable pin and the experience
count of a protocol are verified elsewhere (C6b, B2, C6).

Rules in one place (the schema itself is in ``schema``):

* Strict JSON: UTF-8, an object at the top, no ``NaN``/``Infinity``, no duplicate keys.
* Closed layout and closed key sets at every level; obsolete keys such as ``strategy`` are
  therefore invalid.
* ``api_generation`` must be ``v2``; ``legacy`` and a missing value are rejected, never
  defaulted.
* ``SHA256SUMS`` lists every file except itself, with matching hashes and safe paths.
* Every run is in the manifest ``runs`` array and, identically, in ``runs/<role>-<seed>.json``.
  The seeds of each role are covered exactly.
* An accuracy matrix is square, finite in [0, 1] on and below the diagonal and ``null`` above.
* ``spectral_bound`` is ``null`` for ``ordinary`` and a list of finite numbers >= 0 for
  ``relaxed`` (its length is the producer's concern, not checked here).
* The directory name is checked only on request (``check_directory_name=True``).

No rule treats a degree control specially, including the all-ones control.
"""

import hashlib
import json
import math
import os
import re
import stat

from . import schema

__all__ = ["BundleError", "check_bundle", "parse_json", "validate_bundle"]

_MISSING = object()
_HEX_40 = re.compile(r"[0-9a-f]{40}")
_HEX_64 = re.compile(r"[0-9a-f]{64}")
_CHECKSUM_LINE = re.compile(r"([0-9a-f]{64})  (.+)")
_MAX_CELL_PROBLEMS = 10


class BundleError(ValueError):
    """A bundle failed validation; ``problems`` lists every defect found."""

    def __init__(self, problems):
        self.problems = list(problems)
        shown = "\n  ".join(self.problems[:20])
        more = len(self.problems) - 20
        tail = f"\n  ... and {more} more" if more > 0 else ""
        super().__init__(f"{len(self.problems)} problem(s):\n  {shown}{tail}")


def validate_bundle(path, *, check_directory_name=False):
    """Return the list of problems found in the bundle directory ``path``."""
    problems = []
    path = os.fspath(path)
    if os.path.islink(path) or not os.path.isdir(path):
        return [f"{path}: is not a bundle directory"]
    layout = _scan_layout(path, problems)
    manifest = _load_json(layout.manifest, schema.MANIFEST_FILE, problems)
    info = _Info()
    if manifest is not _MISSING:
        _check_manifest(manifest, info, problems)
        _check_run_files(layout, info, problems)
    if layout.checksums is not None:
        _check_checksums(path, layout, problems)
    if check_directory_name:
        _check_directory_name(path, info, problems)
    return problems


def check_bundle(path, *, check_directory_name=False):
    """Raise ``BundleError`` if the bundle at ``path`` has any problem."""
    problems = validate_bundle(path, check_directory_name=check_directory_name)
    if problems:
        raise BundleError(problems)


# ---------------------------------------------------------------- scalar predicates


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    """A finite JSON number; booleans are not numbers."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _is_text(value):
    return isinstance(value, str) and len(value) > 0


def _is_hex(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _short(value):
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


# ---------------------------------------------------------------- strict JSON


def _no_constant(name):
    raise ValueError(f"non-finite number literal {name}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number {text}")
    return value


def _no_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def parse_json(data):
    """Parse UTF-8 JSON bytes strictly: no NaN/Infinity, no duplicate keys."""
    text = data.decode("utf-8")
    return json.loads(
        text,
        object_pairs_hook=_no_duplicates,
        parse_constant=_no_constant,
        parse_float=_finite_float,
    )


def _load_json(file, label, problems):
    """Parse one JSON file strictly; ``_MISSING`` if it cannot be used."""
    if file is None:
        return _MISSING
    try:
        with open(file, "rb") as handle:
            data = handle.read()
        return parse_json(data)
    except (ValueError, RecursionError, OSError) as error:
        problems.append(f"{label}: not valid JSON ({error})")
        return _MISSING


def _same(a, b):
    """Equality of parsed JSON that keeps ``True``, ``1`` and ``1.0`` apart."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


# ---------------------------------------------------------------- layout


class _Layout:
    """What is on disk: the files to checksum and the files the layout allows."""

    def __init__(self):
        self.manifest = None
        self.checksums = None
        self.runs = {}  # file name -> path, for regular files directly in runs/
        self.payload = {}  # POSIX path relative to the bundle -> path


def _mode(path):
    return os.lstat(path).st_mode


def _scan_layout(root, problems):
    layout = _Layout()
    allowed = (
        schema.MANIFEST_FILE,
        schema.CHECKSUM_FILE,
        schema.RUNS_DIR,
        schema.LOGS_DIR,
    )
    for name in sorted(os.listdir(root)):
        if name not in allowed:
            problems.append(f"{name}: unexpected entry in the bundle directory")
    for name in (schema.MANIFEST_FILE, schema.CHECKSUM_FILE):
        file = os.path.join(root, name)
        if not os.path.lexists(file):
            problems.append(f"{name}: missing")
        elif not stat.S_ISREG(_mode(file)):
            problems.append(f"{name}: is not a regular file")
        elif name == schema.MANIFEST_FILE:
            layout.manifest = file
            layout.payload[name] = file
        else:
            layout.checksums = file
    runs = os.path.join(root, schema.RUNS_DIR)
    if not os.path.lexists(runs):
        problems.append(f"{schema.RUNS_DIR}/: missing")
    elif not stat.S_ISDIR(_mode(runs)):
        problems.append(f"{schema.RUNS_DIR}/: is not a directory")
    else:
        _scan_runs(runs, layout, problems)
    logs = os.path.join(root, schema.LOGS_DIR)
    if os.path.lexists(logs):
        if not stat.S_ISDIR(_mode(logs)):
            problems.append(f"{schema.LOGS_DIR}: is not a directory")
        else:
            _scan_logs(logs, schema.LOGS_DIR, layout, problems)
    return layout


def _scan_runs(runs, layout, problems):
    for name in sorted(os.listdir(runs)):
        file = os.path.join(runs, name)
        rel = f"{schema.RUNS_DIR}/{name}"
        if not stat.S_ISREG(_mode(file)):
            problems.append(f"{rel}: is not a regular file (symlinks are rejected)")
        elif not name.endswith(".json"):
            problems.append(f"{rel}: runs/ holds only <run_key>.json files")
        else:
            layout.runs[name] = file
            layout.payload[rel] = file


def _scan_logs(folder, rel, layout, problems):
    for name in sorted(os.listdir(folder)):
        file = os.path.join(folder, name)
        item = f"{rel}/{name}"
        mode = _mode(file)
        if stat.S_ISDIR(mode):
            _scan_logs(file, item, layout, problems)
        elif stat.S_ISREG(mode):
            layout.payload[item] = file
        else:
            problems.append(f"{item}: is not a regular file (symlinks are rejected)")


# ---------------------------------------------------------------- checksums


def _unsafe_path(text):
    parts = text.split("/")
    return (
        text != text.strip()
        or text.startswith("/")
        or "\\" in text
        or any(part in ("", ".", "..") for part in parts)
    )


def _sha256_of(file):
    digest = hashlib.sha256()
    with open(file, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_checksums(root, layout, problems):
    label = schema.CHECKSUM_FILE
    try:
        with open(layout.checksums, "rb") as handle:
            text = handle.read().decode("utf-8")
    except (UnicodeDecodeError, OSError) as error:
        problems.append(f"{label}: cannot be read as UTF-8 text ({error})")
        return
    if "\r" in text:
        problems.append(f"{label}: lines must end with LF only")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    listed = {}
    for number, line in enumerate(lines, start=1):
        match = _CHECKSUM_LINE.fullmatch(line)
        if match is None:
            problems.append(
                f"{label} line {number}: expected '<64 lowercase hex>  <path>'"
            )
            continue
        digest, rel = match.groups()
        if _unsafe_path(rel):
            problems.append(f"{label} line {number}: unsafe path {_short(rel)}")
        elif rel == schema.CHECKSUM_FILE:
            problems.append(f"{label} line {number}: must not list itself")
        elif rel in listed:
            problems.append(f"{label} line {number}: duplicate entry for {rel}")
        else:
            listed[rel] = digest
    for rel, digest in listed.items():
        file = layout.payload.get(rel)
        if file is None:
            problems.append(f"{label}: lists {rel}, which is not a file of the bundle")
        elif _sha256_of(file) != digest:
            problems.append(f"{label}: hash mismatch for {rel}")
    for rel in sorted(set(layout.payload) - set(listed)):
        problems.append(f"{label}: no entry for {rel}")


# ---------------------------------------------------------------- manifest


class _Info:
    """Facts established while checking the manifest, used by later checks."""

    def __init__(self):
        self.core_sha = None
        self.run_id = None
        self.method = None
        self.seeds = None  # {role: set of seeds}, only if both lists are valid
        self.entries = {}  # (role, seed) -> manifest entry, valid keys only


def _keys(obj, expected, where, problems):
    """Check that ``obj`` is an object with exactly the ``expected`` keys."""
    if not isinstance(obj, dict):
        problems.append(f"{where}: must be an object")
        return False
    for key in expected:
        if key not in obj:
            problems.append(f"{where}: missing key '{key}'")
    for key in obj:
        if key not in expected:
            problems.append(f"{where}: unexpected key '{key}'")
    return True


def _check_manifest(manifest, info, problems):
    where = "manifest"
    if not _keys(manifest, schema.MANIFEST_KEYS, where, problems):
        return
    get = manifest.get
    _check_versions(manifest, problems)
    for name in ("core_sha", "stable_sha"):
        value = get(name, _MISSING)
        if value is not _MISSING and not _is_hex(value, _HEX_40):
            problems.append(f"{where}.{name}: must be 40 lowercase hex characters")
    if _is_hex(get("core_sha"), _HEX_40):
        info.core_sha = manifest["core_sha"]
    _check_workflow(get("workflow", _MISSING), info, problems)
    _check_dataset(get("dataset", _MISSING), problems)
    _check_protocol(get("protocol", _MISSING), problems)
    _check_seeds(get("seeds", _MISSING), info, problems)
    _check_method(get("method", _MISSING), info, problems)
    _check_settings(manifest, problems)
    _check_runs(get("runs", _MISSING), info, problems)


def _check_versions(manifest, problems):
    version = manifest.get("schema_version", _MISSING)
    if version is not _MISSING and not (
        isinstance(version, str) and version == schema.SCHEMA_VERSION
    ):
        problems.append(
            f"manifest.schema_version: unsupported {_short(version)}, "
            f"expected {schema.SCHEMA_VERSION!r}"
        )
    generation = manifest.get("api_generation", _MISSING)
    if generation is _MISSING:
        problems.append(
            "manifest.api_generation: missing (no default is applied, not even 'v2')"
        )
    elif isinstance(generation, str) and generation == schema.LEGACY_API_GENERATION:
        problems.append(
            "manifest.api_generation: legacy-generation records are not accepted "
            "by the schema-2.0 validator"
        )
    elif not (isinstance(generation, str) and generation == schema.API_GENERATION):
        problems.append(
            f"manifest.api_generation: must be {schema.API_GENERATION!r}, "
            f"got {_short(generation)}"
        )


def _check_workflow(group, info, problems):
    where = "manifest.workflow"
    if group is _MISSING or not _keys(group, schema.WORKFLOW_KEYS, where, problems):
        return
    run_id = group.get("run_id", _MISSING)
    if run_id is not _MISSING:
        if _is_int(run_id) and run_id >= 0:
            info.run_id = run_id
        else:
            problems.append(f"{where}.run_id: must be an integer >= 0")
    attempt = group.get("run_attempt", _MISSING)
    if attempt is not _MISSING and not (_is_int(attempt) and attempt >= 1):
        problems.append(f"{where}.run_attempt: must be an integer >= 1")
    for name in ("url", "workflow_path"):
        value = group.get(name, _MISSING)
        if value is not _MISSING and not _is_text(value):
            problems.append(f"{where}.{name}: must be a non-empty string")


def _check_dataset(group, problems):
    where = "manifest.dataset"
    if group is _MISSING or not _keys(group, schema.DATASET_KEYS, where, problems):
        return
    value = group.get("id", _MISSING)
    if value is not _MISSING and not _is_text(value):
        problems.append(f"{where}.id: must be a non-empty string")
    seed = group.get("projection_seed", _MISSING)
    if seed is not _MISSING and not (_is_int(seed) and seed >= 0):
        problems.append(f"{where}.projection_seed: must be an integer >= 0")
    sums = group.get("sha256", _MISSING)
    if sums is _MISSING:
        return
    if not isinstance(sums, dict) or not sums:
        problems.append(f"{where}.sha256: must be a non-empty object")
        return
    for name, digest in sums.items():
        if not _is_text(name):
            problems.append(f"{where}.sha256: file names must be non-empty strings")
        elif not _is_hex(digest, _HEX_64):
            problems.append(
                f"{where}.sha256[{name!r}]: must be 64 lowercase hex characters"
            )


def _check_protocol(group, problems):
    where = "manifest.protocol"
    if group is _MISSING or not _keys(group, schema.PROTOCOL_KEYS, where, problems):
        return
    for name in ("id", "version"):
        value = group.get(name, _MISSING)
        if value is not _MISSING and not _is_text(value):
            problems.append(f"{where}.{name}: must be a non-empty string")
    fingerprint = group.get("fingerprint", _MISSING)
    if fingerprint is not _MISSING and not _is_hex(fingerprint, _HEX_64):
        problems.append(f"{where}.fingerprint: must be 64 lowercase hex characters")


def _check_seeds(group, info, problems):
    where = "manifest.seeds"
    if group is _MISSING or not _keys(group, schema.SEEDS_KEYS, where, problems):
        return
    lists = {}
    for role in schema.SEEDS_KEYS:
        seeds = group.get(role, _MISSING)
        if seeds is _MISSING:
            continue
        if not isinstance(seeds, list) or not seeds:
            problems.append(f"{where}.{role}: must be a non-empty list")
        elif not all(_is_int(s) and s >= 0 for s in seeds):
            problems.append(f"{where}.{role}: seeds must be integers >= 0")
        elif len(set(seeds)) != len(seeds):
            problems.append(f"{where}.{role}: duplicate seeds")
        else:
            lists[role] = set(seeds)
    if len(lists) == len(schema.SEEDS_KEYS):
        overlap = set.intersection(*lists.values())
        if overlap:
            problems.append(f"{where}: seeds {sorted(overlap)} are in both lists")
        info.seeds = lists


def _check_method(group, info, problems):
    where = "manifest.method"
    if group is _MISSING or not _keys(group, schema.METHOD_KEYS, where, problems):
        return
    name = group.get("name", _MISSING)
    if name is not _MISSING:
        if isinstance(name, str) and name in schema.METHODS:
            info.method = name
        else:
            problems.append(f"{where}.name: must be one of {list(schema.METHODS)}")
    beta = group.get("beta", _MISSING)
    if beta is not _MISSING and not (_is_number(beta) and 0 <= beta <= 1):
        problems.append(f"{where}.beta: must be a number in [0, 1]")
    tol = group.get("tol", _MISSING)
    if tol is not _MISSING and not (_is_number(tol) and 0 <= tol < 1):
        problems.append(f"{where}.tol: must be a number in [0, 1)")
    refs = group.get("n_ref_per_class", _MISSING)
    if refs is not _MISSING and not (_is_int(refs) and refs >= 1):
        problems.append(f"{where}.n_ref_per_class: must be an integer >= 1")
    rates = group.get("base_rates", _MISSING)
    if rates is not _MISSING:
        _check_vector(rates, f"{where}.base_rates", problems, upper=None)
        if _vector_ok(rates, None) and not any(r > 0 for r in rates):
            problems.append(f"{where}.base_rates: at least one rate must be > 0")
    control = group.get("degree_control", _MISSING)
    if control is not _MISSING:
        _check_vector(control, f"{where}.degree_control", problems, upper=1)


def _vector_ok(values, upper):
    return (
        isinstance(values, list)
        and len(values) == schema.N_DEGREE_GROUPS
        and all(
            _is_number(v) and v >= 0 and (upper is None or v <= upper) for v in values
        )
    )


def _check_vector(values, where, problems, upper):
    if not _vector_ok(values, upper):
        bound = "[0, 1]" if upper is not None else ">= 0"
        problems.append(
            f"{where}: must be a list of {schema.N_DEGREE_GROUPS} finite numbers "
            f"{'in ' if upper is not None else ''}{bound}"
        )


def _check_settings(manifest, problems):
    specs = (
        ("replay", schema.REPLAY_KEYS, {"memory_per_class": "int", "sampling": "text"}),
        ("training", schema.TRAINING_KEYS, {"epochs": "int", "batch_size": "int"}),
        (
            "environment",
            schema.ENVIRONMENT_KEYS,
            {
                "python": "text",
                "numpy": "text",
                "platform": "text",
                "blas_threads": "int",
            },
        ),
    )
    for group_name, keys, kinds in specs:
        where = f"manifest.{group_name}"
        group = manifest.get(group_name, _MISSING)
        if group is _MISSING or not _keys(group, keys, where, problems):
            continue
        for key, kind in kinds.items():
            value = group.get(key, _MISSING)
            if value is _MISSING:
                continue
            if kind == "int" and not (_is_int(value) and value >= 1):
                problems.append(f"{where}.{key}: must be an integer >= 1")
            elif kind == "text" and not _is_text(value):
                problems.append(f"{where}.{key}: must be a non-empty string")


# ---------------------------------------------------------------- runs


def _check_runs(runs, info, problems):
    where = "manifest.runs"
    if runs is _MISSING:
        return
    if not isinstance(runs, list) or not runs:
        problems.append(f"{where}: must be a non-empty list")
        return
    sizes = set()
    for index, entry in enumerate(runs):
        label = f"{where}[{index}]"
        if not _keys(entry, schema.RUN_KEYS, label, problems):
            continue
        size = _check_run_entry(entry, label, info, problems)
        if size is not None:
            sizes.add(size)
    if len(sizes) > 1:
        problems.append(
            f"{where}: runs disagree on the number of experiences {sorted(sizes)}"
        )
    _check_coverage(info, problems)


def _check_run_entry(entry, label, info, problems):
    role = entry.get("role", _MISSING)
    seed = entry.get("seed", _MISSING)
    role_ok = isinstance(role, str) and role in schema.ROLES
    seed_ok = _is_int(seed) and seed >= 0
    if role is not _MISSING and not role_ok:
        problems.append(f"{label}.role: must be one of {list(schema.ROLES)}")
    if seed is not _MISSING and not seed_ok:
        problems.append(f"{label}.seed: must be an integer >= 0")
    if role_ok and seed_ok:
        if (role, seed) in info.entries:
            problems.append(f"{label}: duplicate run for role {role!r}, seed {seed}")
        else:
            info.entries[(role, seed)] = entry
    size = None
    if "accuracy_matrix" in entry:
        size = _check_matrix(
            entry["accuracy_matrix"], f"{label}.accuracy_matrix", problems
        )
    if "spectral_bound" in entry:
        _check_spectral_bound(
            entry["spectral_bound"], f"{label}.spectral_bound", info, problems
        )
    time_s = entry.get("time_s", _MISSING)
    if time_s is not _MISSING and not (_is_number(time_s) and time_s >= 0):
        problems.append(f"{label}.time_s: must be a finite number >= 0")
    return size


def _check_matrix(matrix, where, problems):
    """Return the number of experiences if the matrix is valid, else ``None``."""
    if not isinstance(matrix, list) or not matrix:
        problems.append(f"{where}: must be a non-empty list of rows")
        return None
    size = len(matrix)
    found = []
    for i, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != size:
            found.append(f"{where}: row {i} must be a list of {size} entries (square)")
            continue
        for j, value in enumerate(row):
            if j <= i:
                if not (_is_number(value) and 0 <= value <= 1):
                    found.append(f"{where}[{i}][{j}]: must be a number in [0, 1]")
            elif value is not None:
                found.append(f"{where}[{i}][{j}]: above the diagonal must be null")
    problems.extend(found[:_MAX_CELL_PROBLEMS])
    if len(found) > _MAX_CELL_PROBLEMS:
        problems.append(f"{where}: {len(found) - _MAX_CELL_PROBLEMS} more problems")
    return None if found else size


def _check_spectral_bound(value, where, info, problems):
    if info.method == "ordinary":
        if value is not None:
            problems.append(f"{where}: must be null for the ordinary method")
    elif info.method == "relaxed":
        if not isinstance(value, list):
            problems.append(f"{where}: must be a list for the relaxed method")
        elif not all(_is_number(v) and v >= 0 for v in value):
            problems.append(f"{where}: entries must be finite numbers >= 0")


def _check_coverage(info, problems):
    if info.seeds is None:
        return
    where = "manifest.runs"
    for role, seed in info.entries:
        if seed not in info.seeds[role]:
            problems.append(f"{where}: seed {seed} is not in seeds.{role}")
    for role in schema.ROLES:
        for seed in sorted(info.seeds[role]):
            if (role, seed) not in info.entries:
                problems.append(f"{where}: no run for seeds.{role} seed {seed}")


# ---------------------------------------------------------------- run files


def _check_run_files(layout, info, problems):
    expected = {}
    for (role, seed), entry in info.entries.items():
        expected[f"{schema.run_key(role, seed)}.json"] = entry
    for name in sorted(expected):
        rel = f"{schema.RUNS_DIR}/{name}"
        file = layout.runs.get(name)
        if file is None:
            problems.append(f"{rel}: missing (the manifest lists this run)")
            continue
        record = _load_json(file, rel, problems)
        if record is _MISSING:
            continue
        if not _keys(record, schema.RUN_KEYS, rel, problems):
            continue
        if not _same(record, expected[name]):
            problems.append(f"{rel}: differs from its manifest runs entry")
    for name in sorted(set(layout.runs) - set(expected)):
        problems.append(f"{schema.RUNS_DIR}/{name}: not referenced by the manifest")


# ---------------------------------------------------------------- directory name


def _check_directory_name(path, info, problems):
    if info.core_sha is None or info.run_id is None:
        return
    actual = os.path.basename(os.path.normpath(path))
    expected = schema.directory_name(info.core_sha, info.run_id)
    if actual != expected:
        problems.append(f"directory name {actual!r} must be {expected!r}")
