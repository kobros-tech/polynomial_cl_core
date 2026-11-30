# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Schema 2.0 of a core result bundle: names, exact key sets and enumerations.

A bundle is one directory ``core-results-<core_sha12>-<run_id>/``::

    manifest.json        the 13 top-level keys below; ``runs`` indexes every run
    runs/<run_key>.json  one file per run, identical to its manifest ``runs`` entry
    logs/                optional; any files, all checksummed
    SHA256SUMS           ``sha256sum`` lines for every file except itself

Every key set below is closed: a missing or an extra key is a defect, at every level. The
module holds data only. ``validator`` applies the rules; nothing here imports other
packages.
"""

SCHEMA_VERSION = "2.0"

# ``api_generation``: ``v2`` identifies migrated records. ``legacy`` identifies historical
# records, which the schema-2.0 validator never accepts (they load through the C4 loader).
API_GENERATION = "v2"
LEGACY_API_GENERATION = "legacy"

MANIFEST_FILE = "manifest.json"
CHECKSUM_FILE = "SHA256SUMS"
RUNS_DIR = "runs"
LOGS_DIR = "logs"
DIRECTORY_PREFIX = "core-results-"
SHA_PREFIX_LENGTH = 12

MANIFEST_KEYS = (
    "schema_version",
    "api_generation",
    "core_sha",
    "stable_sha",
    "workflow",
    "dataset",
    "protocol",
    "seeds",
    "method",
    "replay",
    "training",
    "environment",
    "runs",
)
WORKFLOW_KEYS = ("run_id", "run_attempt", "url", "workflow_path")
DATASET_KEYS = ("id", "sha256", "projection_seed")
PROTOCOL_KEYS = ("id", "version", "fingerprint")
SEEDS_KEYS = ("selection", "test")
METHOD_KEYS = (
    "name",
    "beta",
    "tol",
    "n_ref_per_class",
    "base_rates",
    "degree_control",
)
REPLAY_KEYS = ("memory_per_class", "sampling")
TRAINING_KEYS = ("epochs", "batch_size")
ENVIRONMENT_KEYS = ("python", "numpy", "platform", "blas_threads")
RUN_KEYS = ("seed", "role", "accuracy_matrix", "spectral_bound", "time_s")

METHODS = ("ordinary", "relaxed")
# A run's ``role`` is the name of the seed list its seed belongs to.
ROLES = SEEDS_KEYS

# One rate and one control factor per degree group (degrees 0..3); equals core's
# ``polynomial_cl.continual.degree_rates.N_DEGREE_GROUPS`` (checked by a test, not imported,
# so the validator stays dependency-free).
N_DEGREE_GROUPS = 4


def run_key(role, seed):
    """Name of a run: ``<role>-<seed>``; its file is ``runs/<run_key>.json``."""
    return f"{role}-{seed}"


def directory_name(core_sha, run_id):
    """``core-results-<core_sha12>-<run_id>``, the directory name of a bundle."""
    return f"{DIRECTORY_PREFIX}{core_sha[:SHA_PREFIX_LENGTH]}-{run_id}"
