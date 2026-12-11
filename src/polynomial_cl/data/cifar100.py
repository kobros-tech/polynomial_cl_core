# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""CIFAR-100 as a class-incremental dataset: a verified archive, explicit preprocessing, a fixed projection.

The authoritative source is ``https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`` (the
"python version" of CIFAR-100: ``cifar-100-python/{train,test,meta}``, pickled dictionaries).
The study pins the archive's SHA-256; the official MD5 is a second, independent check.

**Integrity before parsing.** ``read_archive`` hashes the file and compares both digests *before*
it opens the archive: the members are pickles, and unpickling a file nobody verified executes
whatever it contains. A wrong digest raises ``ChecksumError``; nothing is read, nothing is
accepted silently. The archive is read in memory, member by member; nothing is extracted to disk.

**Preprocessing** (one deterministic chain, no augmentation, no randomness):

1. images are ``uint8`` and laid out ``(N, 3, 32, 32)``: channels first, in the order red,
   green, blue (the pickle holds each image as 1024 red, 1024 green, 1024 blue values, row by
   row);
2. ``float32`` in ``[0, 1]`` (division by 255);
3. per-channel normalisation ``(x - mean_c) / std_c`` with constants taken from the study
   configuration (see ``channel_statistics``: they are checked against the verified training
   images every time the data is loaded, so they cannot drift from the data);
4. flattened to 3072 values per image, channel-major;
5. the shared random projection ``make_projection(seed, 3072, n_components)`` of
   ``polynomial_cl.data.mnist``: orthonormal, not fitted to data, fixed across experiences and
   experiment seeds.

Labels are the *fine* labels, ``0..99``, in the archive's own (alphabetical) numbering. The
class-incremental order is not decided here: ``polynomial_cl.study.protocol`` maps these original
labels to the internal ones.
"""

from __future__ import annotations

import hashlib
import pickle
import tarfile
import urllib.request
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .mnist import make_projection

ARCHIVE = "cifar-100-python.tar.gz"
URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
OFFICIAL_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
BASE_FOLDER = "cifar-100-python"
N_CLASSES = 100
CHANNELS = 3
SIDE = 32
INPUT_DIM = CHANNELS * SIDE * SIDE
N_TRAIN = 50_000
N_TEST = 10_000
NORMALIZATION_TOLERANCE = 1e-6
MAX_MEMBER_BYTES = 256 * 2**20  # the train member is about 150 MB; a larger one is not CIFAR-100

_CHUNK = 5_000  # rows per step when normalising, projecting and summing


class ChecksumError(ValueError):
    """The archive does not match a pinned digest; nothing was parsed."""


class ArchiveFormatError(ValueError):
    """The archive is not a CIFAR-100 python archive of the expected shape."""


class NormalizationError(ValueError):
    """The configured channel statistics are not those of the verified training images."""


class RawCifar100(NamedTuple):
    """The decoded archive: images ``(N, 3, 32, 32)`` uint8, fine labels int64."""

    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    class_names: tuple


def file_digest(path, algorithm):
    """Hex digest of a file (``"sha256"`` or ``"md5"``), read in blocks."""
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(root: Path, name: str = ARCHIVE) -> Path:
    """Download the archive atomically (an interrupted transfer is never reused).

    An existing file is returned as it is: it is verified by ``read_archive``, never trusted
    here.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if path.exists():
        return path
    request = urllib.request.Request(URL, headers={"User-Agent": "polynomial_cl_core/0.1"})
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            temporary.open("wb") as out,
        ):
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def verify_archive(path, *, sha256, md5=OFFICIAL_MD5):
    """Raise ``ChecksumError`` unless both digests of the file match; nothing is parsed."""
    for algorithm, expected in (("sha256", sha256), ("md5", md5)):
        found = file_digest(path, algorithm)
        if found != expected:
            raise ChecksumError(
                f"{Path(path).name}: {algorithm} {found} does not match the expected {expected}"
            )


def _member(archive, name):
    member_name = f"{BASE_FOLDER}/{name}"
    try:
        member = archive.getmember(member_name)
    except KeyError:
        raise ArchiveFormatError(f"the archive has no member {member_name!r}") from None
    if not member.isfile() or member.size > MAX_MEMBER_BYTES:
        raise ArchiveFormatError(f"{member_name!r} is not a regular file of plausible size")
    # Only the digest-verified bytes of this one member are unpickled (see ``read_archive``).
    return pickle.loads(archive.extractfile(member).read(), encoding="latin1")  # noqa: S301


def _split(entry, name, n_expected):
    if not isinstance(entry, dict) or not {"data", "fine_labels"} <= set(entry):
        raise ArchiveFormatError(f"{name!r} needs the keys 'data' and 'fine_labels'")
    data = np.asarray(entry["data"])
    labels = np.asarray(entry["fine_labels"])
    if data.dtype != np.uint8 or data.shape != (n_expected, INPUT_DIM):
        raise ArchiveFormatError(
            f"{name!r} images must be uint8 with shape ({n_expected}, {INPUT_DIM}), "
            f"got {data.dtype} {data.shape}"
        )
    if labels.shape != (n_expected,) or not np.issubdtype(labels.dtype, np.integer):
        raise ArchiveFormatError(f"{name!r} needs {n_expected} integer fine labels")
    if labels.min() < 0 or labels.max() >= N_CLASSES:
        raise ArchiveFormatError(f"{name!r} fine labels must lie in 0..{N_CLASSES - 1}")
    if len(np.unique(labels)) != N_CLASSES:
        raise ArchiveFormatError(f"{name!r} must contain all {N_CLASSES} classes")
    return data.reshape(n_expected, CHANNELS, SIDE, SIDE), labels.astype(np.int64)


def read_archive(path, *, sha256, md5=OFFICIAL_MD5, n_train=N_TRAIN, n_test=N_TEST):
    """Verify the archive, then decode it: ``RawCifar100``.

    ``n_train``/``n_test`` default to the real sizes; they are parameters so that the tests can
    use a miniature archive of the same layout.
    """
    verify_archive(path, sha256=sha256, md5=md5)
    try:
        with tarfile.open(path, "r:gz") as archive:
            train = _member(archive, "train")
            test = _member(archive, "test")
            meta = _member(archive, "meta")
    except (tarfile.TarError, EOFError, pickle.UnpicklingError) as error:
        raise ArchiveFormatError(f"{Path(path).name} cannot be read: {error}") from error
    names = meta.get("fine_label_names") if isinstance(meta, dict) else None
    if not (
        isinstance(names, list)
        and len(names) == N_CLASSES
        and all(isinstance(n, str) for n in names)
    ):
        raise ArchiveFormatError(f"'meta' needs {N_CLASSES} fine_label_names")
    train_images, train_labels = _split(train, "train", n_train)
    test_images, test_labels = _split(test, "test", n_test)
    return RawCifar100(train_images, train_labels, test_images, test_labels, tuple(names))


def channel_statistics(images):
    """Per-channel mean and (population) standard deviation of ``images / 255``.

    ``images`` is ``(N, 3, 32, 32)`` uint8. Accumulated in float64, in blocks, so the result
    does not depend on memory limits. Returns ``(mean, std)`` as two tuples of three floats.
    """
    if images.ndim != 4 or images.shape[1] != CHANNELS:
        raise ValueError("images must have shape (N, 3, H, W)")
    total = np.zeros(CHANNELS)
    squares = np.zeros(CHANNELS)
    for start in range(0, len(images), _CHUNK):
        block = images[start : start + _CHUNK].astype(np.float64) / 255.0
        total += block.sum(axis=(0, 2, 3))
        squares += (block * block).sum(axis=(0, 2, 3))
    count = images.shape[0] * images.shape[2] * images.shape[3]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
    return tuple(float(m) for m in mean), tuple(float(s) for s in std)


def check_normalization(images, mean, std, tolerance=NORMALIZATION_TOLERANCE):
    """Raise ``NormalizationError`` unless ``mean``/``std`` are the statistics of ``images``."""
    found_mean, found_std = channel_statistics(images)
    for label, given, found in (("mean", mean, found_mean), ("std", std, found_std)):
        if max(abs(g - f) for g, f in zip(given, found)) > tolerance:
            raise NormalizationError(
                f"normalization.{label} {list(given)} is not the statistic of the verified "
                f"training images {[round(f, 8) for f in found]} (tolerance {tolerance})"
            )


def project_images(images, projection, mean, std):
    """Normalise ``(N, 3, 32, 32)`` uint8 images and project them: ``(N, n_components)`` float32.

    Steps 2 to 5 of the module docstring, in blocks of rows (the same blocks every time, so the
    result is deterministic).
    """
    if images.ndim != 4 or images.shape[1:] != (CHANNELS, SIDE, SIDE):
        raise ValueError("images must have shape (N, 3, 32, 32)")
    if projection.shape[0] != INPUT_DIM:
        raise ValueError(f"projection must have {INPUT_DIM} rows")
    mean = np.asarray(mean, dtype=np.float32).reshape(1, CHANNELS, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, CHANNELS, 1, 1)
    out = np.empty((len(images), projection.shape[1]), dtype=np.float32)
    for start in range(0, len(images), _CHUNK):
        block = images[start : start + _CHUNK].astype(np.float32) / np.float32(255)
        block = ((block - mean) / std).reshape(len(block), INPUT_DIM)
        out[start : start + _CHUNK] = block @ projection
    return out


def inspect_archive(path, *, n_train=N_TRAIN, n_test=N_TEST):
    """The values a study file needs from a downloaded archive, as a JSON-able report.

    Only a file whose MD5 is the official one is parsed; any other file gets its digests and
    ``official_md5_match: false`` and nothing else (it is never unpickled).
    """
    sha256, md5 = file_digest(path, "sha256"), file_digest(path, "md5")
    report = {
        "archive": Path(path).name,
        "sha256": sha256,
        "md5": md5,
        "official_md5": OFFICIAL_MD5,
        "official_md5_match": md5 == OFFICIAL_MD5,
    }
    if not report["official_md5_match"]:
        return report
    raw = read_archive(path, sha256=sha256, md5=md5, n_train=n_train, n_test=n_test)
    mean, std = channel_statistics(raw.train_images)
    per_class_train = np.bincount(raw.train_labels, minlength=N_CLASSES)
    per_class_test = np.bincount(raw.test_labels, minlength=N_CLASSES)
    report.update(
        n_train=len(raw.train_labels),
        n_test=len(raw.test_labels),
        images_per_class_train=[int(per_class_train.min()), int(per_class_train.max())],
        images_per_class_test=[int(per_class_test.min()), int(per_class_test.max())],
        class_names=list(raw.class_names),
        study_file={
            "dataset.sha256": {Path(path).name: sha256},
            "dataset.normalization": {
                "mean": [round(v, 8) for v in mean],
                "std": [round(v, 8) for v in std],
            },
        },
    )
    return report


def load_projected_cifar100(
    root,
    *,
    sha256,
    projection_seed,
    n_components,
    mean,
    std,
    md5=OFFICIAL_MD5,
    n_train=N_TRAIN,
    n_test=N_TEST,
    download=True,
):
    """Load, verify and project CIFAR-100: ``(train_x, train_y, test_x, test_y)``.

    Labels are the original fine labels. The configured ``mean``/``std`` must be the statistics
    of the verified training images (``NormalizationError`` otherwise). With ``download`` false
    the archive must already exist and no network access is attempted.
    """
    root = Path(root)
    path = fetch(root) if download else root / ARCHIVE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing and downloading is off")
    raw = read_archive(path, sha256=sha256, md5=md5, n_train=n_train, n_test=n_test)
    check_normalization(raw.train_images, mean, std)
    projection = make_projection(projection_seed, INPUT_DIM, n_components)
    return (
        project_images(raw.train_images, projection, mean, std),
        raw.train_labels,
        project_images(raw.test_images, projection, mean, std),
        raw.test_labels,
    )
