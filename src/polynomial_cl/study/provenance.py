# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Where the provenance fields of a result bundle come from, and the checks that stop a bundle
from claiming something that is not true.

* ``core_sha``: ``GITHUB_SHA`` on a runner, else ``git rev-parse HEAD``; a dirty working tree is
  refused outside a runner. A run that cannot say which revision produced it is not allowed.
* ``stable_sha``: the commit pip recorded when it installed the stable package
  (``direct_url.json``). It must equal the commit pinned in ``pyproject.toml``; a different
  installed stable, or one that was not installed from that git commit, is refused.
* ``workflow``: the GitHub run id, attempt, URL and workflow path. Outside GitHub Actions a
  run is refused unless ``allow_local`` is set, and then it is labelled as local (run id 0,
  URL and path ``"local"``), which no real-run verification accepts.
* ``environment``: Python, NumPy, platform and the BLAS thread count. The thread count must be
  pinned before the process starts (``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS`` and
  ``MKL_NUM_THREADS`` equal where set); it is read, never assumed. Every seed record keeps the
  complete record. Seed jobs run on separate machines, so two records are one environment when
  their ``environment_identity`` is equal (see there), not when the whole record is equal: the
  kernel release inside ``platform`` is machine metadata and differs between runners of one image.

Nothing here verifies GitHub itself: that the run exists and ran this workflow is the job of the
consumer's provenance check.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np

from ..continual.experiment import DEGREES, TASK_ORDER
from ..data.mnist import N_COMPONENTS
from .config import canonical_json

ROOT = Path(__file__).resolve().parents[3]
STABLE_DISTRIBUTION = "stable-continual-learning"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
LOCAL = "local"

_SHA = re.compile(r"[0-9a-f]{40}")
_PIN = re.compile(
    r"stable-continual-learning\s*@\s*git\+[^\"'\s]*@([0-9a-f]{40})", re.IGNORECASE
)


class ProvenanceError(RuntimeError):
    """The environment cannot honestly describe the run; nothing is written."""


def core_sha(root=ROOT, environ=None):
    environ = os.environ if environ is None else environ
    if environ.get("GITHUB_ACTIONS") == "true":
        sha = environ.get("GITHUB_SHA", "")
        if not _SHA.fullmatch(sha):
            raise ProvenanceError("GITHUB_SHA is not a 40-character lowercase SHA")
        return sha
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ProvenanceError(f"cannot determine the core revision: {error}") from error
    if not _SHA.fullmatch(head):
        raise ProvenanceError(f"git returned {head!r}, not a 40-character SHA")
    if dirty:
        raise ProvenanceError("the working tree has uncommitted changes")
    return head


def pinned_stable_sha(pyproject=None):
    """The stable commit ``pyproject.toml`` pins."""
    path = Path(pyproject) if pyproject else ROOT / "pyproject.toml"
    found = _PIN.findall(path.read_text(encoding="utf-8"))
    if len(found) != 1:
        raise ProvenanceError(
            f"{path.name} must pin stable to exactly one commit; found {len(found)}"
        )
    return found[0].lower()


def installed_stable_sha(distribution=STABLE_DISTRIBUTION):
    """The commit the installed stable package was installed from."""
    try:
        direct = importlib.metadata.distribution(distribution).read_text(
            "direct_url.json"
        )
    except importlib.metadata.PackageNotFoundError as error:
        raise ProvenanceError(f"{distribution} is not installed") from error
    try:
        commit = json.loads(direct or "")["vcs_info"]["commit_id"]
    except (ValueError, KeyError, TypeError) as error:
        raise ProvenanceError(
            f"{distribution} was not installed from a git commit (no vcs_info in "
            "direct_url.json)"
        ) from error
    if not (isinstance(commit, str) and _SHA.fullmatch(commit)):
        raise ProvenanceError(f"installed stable commit {commit!r} is not a full SHA")
    return commit


def stable_sha(pyproject=None, distribution=STABLE_DISTRIBUTION):
    """The stable commit in use, which must be the pinned one."""
    installed = installed_stable_sha(distribution)
    pinned = pinned_stable_sha(pyproject)
    if installed != pinned:
        raise ProvenanceError(
            f"installed stable {installed} differs from the pinned {pinned}"
        )
    return installed


def workflow_info(environ=None, *, allow_local=False):
    environ = os.environ if environ is None else environ
    if environ.get("GITHUB_ACTIONS") != "true":
        if not allow_local:
            raise ProvenanceError(
                "not running in GitHub Actions; pass allow_local to label the run local"
            )
        return {"run_id": 0, "run_attempt": 1, "url": LOCAL, "workflow_path": LOCAL}
    try:
        run_id = int(environ["GITHUB_RUN_ID"])
        attempt = int(environ["GITHUB_RUN_ATTEMPT"])
        server = environ["GITHUB_SERVER_URL"].rstrip("/")
        repository = environ["GITHUB_REPOSITORY"]
        ref = environ["GITHUB_WORKFLOW_REF"]
    except (KeyError, ValueError) as error:
        raise ProvenanceError(
            f"incomplete GitHub Actions environment: {error!r}"
        ) from error
    prefix = f"{repository}/"
    path = ref.split("@", 1)[0]
    if not path.startswith(prefix) or not path[len(prefix) :]:
        raise ProvenanceError(f"unexpected GITHUB_WORKFLOW_REF {ref!r}")
    return {
        "run_id": run_id,
        "run_attempt": attempt,
        "url": f"{server}/{repository}/actions/runs/{run_id}/attempts/{attempt}",
        "workflow_path": path[len(prefix) :],
    }


def blas_threads(environ=None):
    environ = os.environ if environ is None else environ
    values = {n: environ[n] for n in THREAD_VARIABLES if n in environ}
    if not values:
        raise ProvenanceError(
            f"set {', '.join(THREAD_VARIABLES)} before starting Python; the thread count "
            "is part of the record"
        )
    if len(set(values.values())) != 1:
        raise ProvenanceError(f"thread variables disagree: {values}")
    text = next(iter(values.values()))
    if not (text.isdigit() and int(text) >= 1):
        raise ProvenanceError(f"thread count {text!r} is not an integer >= 1")
    return int(text)


def environment_info(environ=None):
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "blas_threads": blas_threads(environ),
    }


def _linux_platform(text):
    """``(system, machine, libc)`` of a ``platform.platform()`` string on Linux, else ``None``.

    ``Linux-6.11.0-1018-azure-x86_64-with-glibc2.39`` is system ``Linux``, kernel release
    ``6.11.0-1018-azure``, machine ``x86_64`` and libc ``glibc2.39`` (empty if none is named).
    Anything that is not recognisably this format is not parsed.
    """
    if not isinstance(text, str):
        return None
    left, _, libc = text.rpartition("-with-") if "-with-" in text else (text, "", "")
    parts = left.split("-")
    if len(parts) < 3 or parts[0] != "Linux" or not all(parts):
        return None
    return parts[0], parts[-1], libc


# What the environment must agree on for two records to be one environment. The full record
# (``python``, ``numpy``, ``platform``, ``blas_threads``) stays in every seed record; only the
# kernel release is left out of the comparison, because it is descriptive machine metadata.
IDENTITY_KEYS = ("python", "numpy", "blas_threads")


def environment_identity(environment):
    """The part of an environment record that must be equal for the records to be compatible.

    * ``python``, ``numpy`` and ``blas_threads`` exactly (full versions, no rounding).
    * From a Linux ``platform`` string: ``system``, ``machine`` (the architecture) and ``libc``
      (the C library and its version, which carries the math library), but not the kernel
      release, which differs between virtual machines of one runner image.
    * A ``platform`` that is not recognisably Linux is compared as the whole string, so nothing
      is ignored that cannot be understood.

    A record with a missing field keeps ``None`` there, so it never equals a complete one.
    """
    environment = environment if isinstance(environment, dict) else {}
    identity = {key: environment.get(key) for key in IDENTITY_KEYS}
    text = environment.get("platform")
    parsed = _linux_platform(text)
    if parsed is None:
        identity["platform"] = text
    else:
        identity["system"], identity["machine"], identity["libc"] = parsed
    return identity


def environment_differences(first, other):
    """``[(field, first, other)]`` of the compatibility identity on which two records disagree."""
    a, b = environment_identity(first), environment_identity(other)
    return [
        (key, a.get(key), b.get(key))
        for key in sorted(set(a) | set(b))
        if a.get(key) != b.get(key)
    ]


def describe_differences(differences):
    return "; ".join(f"{key}: {a!r} != {b!r}" for key, a, b in differences)


def protocol_fingerprint(protocol):
    """SHA-256 of everything that defines the experience sequence and its evaluation.

    ``protocol`` is the study's protocol object (id, version, condition, validation fraction);
    the sequence of experiences, the degrees active in each and the feature dimension come
    from the code that runs the protocol, so a change to any of them changes the fingerprint.
    """
    description = {
        # Only the historical keys: optional protocol keys (the hold-out seed, ...) belong to the
        # resolved protocol of ``study.protocol`` and must not change a legacy fingerprint.
        **{
            key: protocol[key]
            for key in ("id", "version", "condition", "validation_fraction")
        },
        "task_order": [list(pair) for pair in TASK_ORDER],
        "degrees": list(DEGREES[protocol["condition"]]),
        "n_components": N_COMPONENTS,
        "accuracy_matrix": "row t: accuracy on experiences 0..t after experience t",
    }
    return hashlib.sha256(canonical_json(description).encode("utf-8")).hexdigest()
