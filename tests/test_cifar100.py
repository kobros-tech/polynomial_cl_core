# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""The CIFAR-100 loader, on a miniature archive in the real layout (no download, no real data).

The checks that need the real archive (its digests, sizes and the channel layout of real
images) are in ``test_cifar100_real_archive.py``, which is opt-in.
"""

import gzip
import pickle
import shutil

import numpy as np
import pytest
from cifar_support import N_COMPONENTS, write_fake_cifar100

from polynomial_cl.data import cifar100
from polynomial_cl.data.cifar100 import (
    ARCHIVE,
    INPUT_DIM,
    ArchiveFormatError,
    ChecksumError,
    NormalizationError,
    channel_statistics,
    load_projected_cifar100,
    project_images,
    read_archive,
)
from polynomial_cl.data.mnist import make_projection


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("cifar")
    return write_fake_cifar100(root)


def read(info, **overrides):
    options = {
        "sha256": info["sha256"],
        "md5": info["md5"],
        "n_train": info["n_train"],
        "n_test": info["n_test"],
    }
    return read_archive(info["path"], **{**options, **overrides})


def load(info, tmp_path_factory=None, **overrides):
    mean, std = channel_statistics(info["train_images"])
    options = {
        "sha256": info["sha256"],
        "md5": info["md5"],
        "n_train": info["n_train"],
        "n_test": info["n_test"],
        "projection_seed": 0,
        "n_components": N_COMPONENTS,
        "mean": mean,
        "std": std,
        "download": False,
    }
    return load_projected_cifar100(info["path"].parent, **{**options, **overrides})


# ------------------------------------------------------------------ the archive


def test_metadata_shapes_dtypes_and_label_ranges(archive):
    raw = read(archive)
    assert raw.train_images.shape == (archive["n_train"], 3, 32, 32)
    assert raw.test_images.shape == (archive["n_test"], 3, 32, 32)
    assert raw.train_images.dtype == raw.test_images.dtype == np.uint8
    assert raw.train_labels.dtype == raw.test_labels.dtype == np.int64
    for labels in (raw.train_labels, raw.test_labels):
        assert labels.min() == 0 and labels.max() == 99
        assert sorted(np.unique(labels)) == list(range(100))
    assert len(raw.class_names) == 100 and raw.class_names[3] == "class_003"
    assert np.array_equal(raw.train_images, archive["train_images"])
    assert np.array_equal(raw.test_labels, archive["test_labels"])


def test_the_pixel_layout_is_channels_first_in_the_order_red_green_blue(tmp_path):
    def mutate(members):
        data = members["train"]["data"]
        data[0, :1024], data[0, 1024:2048], data[0, 2048:] = 10, 20, 30

    info = write_fake_cifar100(tmp_path, mutate=mutate)
    raw = read(info)
    first = raw.train_images[0]
    assert (first[0] == 10).all() and (first[1] == 20).all() and (first[2] == 30).all()


@pytest.mark.parametrize("which", ["sha256", "md5"])
def test_a_wrong_digest_is_refused_before_anything_is_unpickled(
    archive, monkeypatch, which
):
    def forbidden(*args, **kwargs):
        raise AssertionError("pickle.loads was called on an unverified archive")

    monkeypatch.setattr(cifar100.pickle, "loads", forbidden)
    with pytest.raises(ChecksumError, match=which):
        read(archive, **{which: "0" * (64 if which == "sha256" else 32)})
    with pytest.raises(ChecksumError):
        load(archive, **{which: "f" * (64 if which == "sha256" else 32)})


def test_a_modified_archive_no_longer_matches_its_digests(archive, tmp_path):
    copy = tmp_path / ARCHIVE
    shutil.copy(archive["path"], copy)
    copy.write_bytes(copy.read_bytes() + b"\0")
    with pytest.raises(ChecksumError, match="sha256"):
        read_archive(copy, sha256=archive["sha256"], md5=archive["md5"])


def test_a_member_that_is_missing_or_malformed_is_refused(tmp_path):
    tiny = {"per_class_train": 2, "per_class_test": 1}

    def write(name, **options):
        return write_fake_cifar100(tmp_path / name, **tiny, **options)

    with pytest.raises(ArchiveFormatError, match="meta"):
        read(write("a", omit=("meta",)))

    def short_labels(members):
        members["train"]["fine_labels"] = members["train"]["fine_labels"][:-1]

    with pytest.raises(ArchiveFormatError, match="fine labels"):
        read(write("b", mutate=short_labels), n_train=200)

    def float_images(members):
        members["test"]["data"] = members["test"]["data"].astype(np.float32)

    with pytest.raises(ArchiveFormatError, match="uint8"):
        read(write("c", mutate=float_images))

    def label_out_of_range(members):
        members["train"]["fine_labels"][0] = 100

    with pytest.raises(ArchiveFormatError, match="0..99"):
        read(write("d", mutate=label_out_of_range))

    def missing_class(members):
        members["train"]["fine_labels"] = [
            min(c, 98) for c in members["train"]["fine_labels"]
        ]

    with pytest.raises(ArchiveFormatError, match="all 100 classes"):
        read(write("e", mutate=missing_class))

    def few_names(members):
        members["meta"]["fine_label_names"] = ["a", "b"]

    with pytest.raises(ArchiveFormatError, match="fine_label_names"):
        read(write("f", mutate=few_names))

    def not_a_dict(members):
        members["train"] = [1, 2, 3]

    with pytest.raises(ArchiveFormatError, match="'data' and 'fine_labels'"):
        read(write("g", mutate=not_a_dict), n_train=3)


def test_the_expected_sizes_are_enforced(archive):
    with pytest.raises(ArchiveFormatError, match="shape"):
        read(archive, n_train=archive["n_train"] + 1)
    with pytest.raises(ArchiveFormatError, match="shape"):
        read(archive, n_test=archive["n_test"] - 1)


def test_a_truncated_archive_with_matching_digests_is_a_format_error(tmp_path):
    info = write_fake_cifar100(tmp_path)
    data = info["path"].read_bytes()[:200]
    info["path"].write_bytes(data)
    import hashlib

    with pytest.raises(ArchiveFormatError, match="cannot be read"):
        read_archive(
            info["path"],
            sha256=hashlib.sha256(data).hexdigest(),
            md5=hashlib.md5(data).hexdigest(),  # noqa: S324
            n_train=info["n_train"],
            n_test=info["n_test"],
        )


def test_a_garbled_gzip_stream_is_a_format_error(tmp_path):
    import hashlib

    path = tmp_path / ARCHIVE
    with gzip.open(path, "wb") as stream:
        stream.write(b"not a tar file at all" * 100)
    data = path.read_bytes()
    with pytest.raises(ArchiveFormatError):
        read_archive(
            path,
            sha256=hashlib.sha256(data).hexdigest(),
            md5=hashlib.md5(data).hexdigest(),  # noqa: S324
        )


def test_download_is_off_means_no_network_and_a_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="downloading is off"):
        load_projected_cifar100(
            tmp_path,
            sha256="0" * 64,
            projection_seed=0,
            n_components=4,
            mean=(0.5,) * 3,
            std=(0.2,) * 3,
            download=False,
        )


def test_an_existing_archive_is_never_replaced_by_fetch(archive):
    before = archive["path"].read_bytes()
    assert cifar100.fetch(archive["path"].parent) == archive["path"]
    assert archive["path"].read_bytes() == before


# ------------------------------------------------------------------ preprocessing


def test_channel_statistics_are_the_per_channel_moments_of_the_unit_scaled_pixels(
    archive,
):
    images = archive["train_images"]
    mean, std = channel_statistics(images)
    scaled = images.astype(np.float64) / 255
    assert mean == pytest.approx(tuple(scaled.mean(axis=(0, 2, 3))), abs=1e-12)
    assert std == pytest.approx(tuple(scaled.std(axis=(0, 2, 3))), abs=1e-12)
    # block size does not matter
    saved = cifar100._CHUNK
    cifar100._CHUNK = 7
    try:
        small_mean, small_std = channel_statistics(images)
        assert small_mean == pytest.approx(mean, abs=1e-12)
        assert small_std == pytest.approx(std, abs=1e-12)
    finally:
        cifar100._CHUNK = saved


def test_configured_statistics_must_be_those_of_the_verified_images(archive):
    mean, std = channel_statistics(archive["train_images"])
    cifar100.check_normalization(archive["train_images"], mean, std)
    nudged = tuple(m + 2e-6 for m in mean)
    with pytest.raises(NormalizationError, match="mean"):
        load(archive, mean=nudged)
    with pytest.raises(NormalizationError, match="std"):
        load(archive, std=(0.25, 0.25, 0.25))
    inside = tuple(m + 5e-7 for m in mean)  # within the tolerance
    load(archive, mean=inside)


def test_preprocessing_is_deterministic_and_matches_the_definition(archive):
    first, second = load(archive), load(archive)
    for a, b in zip(first, second):
        assert np.array_equal(a, b)
    mean, std = channel_statistics(archive["train_images"])
    train_x = first[0]
    projection = make_projection(0, INPUT_DIM, N_COMPONENTS)
    scaled = archive["train_images"].astype(np.float32) / np.float32(255)
    normalised = (
        (scaled - np.float32(mean).reshape(1, 3, 1, 1))
        / np.float32(std).reshape(1, 3, 1, 1)
    ).reshape(-1, INPUT_DIM)
    assert np.allclose(train_x, normalised @ projection, atol=1e-4)
    # the loader reports the original labels untouched
    assert np.array_equal(first[1], archive["train_labels"])
    assert np.array_equal(first[3], archive["test_labels"])


def test_the_result_does_not_depend_on_the_block_size(archive):
    mean, std = channel_statistics(archive["train_images"])
    projection = make_projection(0, INPUT_DIM, N_COMPONENTS)
    reference = project_images(archive["train_images"], projection, mean, std)
    saved = cifar100._CHUNK
    cifar100._CHUNK = 11
    try:
        small = project_images(archive["train_images"], projection, mean, std)
    finally:
        cifar100._CHUNK = saved
    assert np.allclose(reference, small, atol=1e-5)


def test_project_images_refuses_the_wrong_shapes(archive):
    projection = make_projection(0, INPUT_DIM, 4)
    with pytest.raises(ValueError, match="shape"):
        project_images(
            archive["train_images"].reshape(-1, INPUT_DIM),
            projection,
            (0,) * 3,
            (1,) * 3,
        )
    with pytest.raises(ValueError, match="rows"):
        project_images(archive["train_images"], projection[:100], (0,) * 3, (1,) * 3)
    with pytest.raises(ValueError, match="shape"):
        channel_statistics(np.zeros((2, 1, 4, 4), np.uint8))


# ------------------------------------------------------------------ projection


def test_projection_shape_dtype_and_orthonormality(archive):
    train_x, _, test_x, _ = load(archive)
    assert train_x.shape == (archive["n_train"], N_COMPONENTS)
    assert test_x.shape == (archive["n_test"], N_COMPONENTS)
    assert train_x.dtype == test_x.dtype == np.float32
    projection = make_projection(0, INPUT_DIM, N_COMPONENTS)
    assert (
        projection.shape == (INPUT_DIM, N_COMPONENTS) and projection.dtype == np.float32
    )
    assert np.allclose(projection.T @ projection, np.eye(N_COMPONENTS), atol=1e-5)


def normalised(images, mean, std):
    scaled = images.astype(np.float32) / np.float32(255)
    scaled = (scaled - np.float32(mean).reshape(1, 3, 1, 1)) / np.float32(std).reshape(
        1, 3, 1, 1
    )
    return scaled.reshape(len(images), INPUT_DIM)


def test_the_projection_depends_on_its_seed_only(archive, tmp_path):
    a, b = load(archive, projection_seed=0), load(archive, projection_seed=1)
    assert not np.array_equal(a[0], b[0])
    assert np.array_equal(
        make_projection(5, INPUT_DIM, 4), make_projection(5, INPUT_DIM, 4)
    )
    # an archive with other pixels is projected by the very same matrix
    other = write_fake_cifar100(tmp_path, seed=7)
    mean, std = channel_statistics(other["train_images"])
    projected = load(other, mean=mean, std=std)[0]
    expected = normalised(other["train_images"], mean, std) @ make_projection(
        0, INPUT_DIM, N_COMPONENTS
    )
    assert np.allclose(projected, expected, atol=1e-4)


def test_unpickling_only_happens_after_verification_and_only_for_known_members(
    archive, monkeypatch
):
    seen = []
    real = pickle.loads

    def spy(data, **kwargs):
        seen.append(len(data))
        return real(data, **kwargs)

    monkeypatch.setattr(cifar100.pickle, "loads", spy)
    read(archive)
    assert len(seen) == 3  # train, test, meta and nothing else
