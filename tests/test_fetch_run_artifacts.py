# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``experiments/fetch_run_artifacts.py``: every page, exact artifacts, loud failures.

``gh`` is replaced by ``fake_gh.py``; nothing contacts GitHub. The fixture reproduces the shape
of the CIFAR-100 run that failed (868 artifacts, the generated study file among the oldest) and
shows why ``actions/download-artifact`` could not see it.
"""

import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import fetch_run_artifacts as F  # noqa: E402

RUN = "50992482641"
SHA12 = "1443c939abcd"
PRIMARY, DEGREE = "primary-comparison-cifar100", "degree-control-cifar100"
FAKE = [sys.executable, str(Path(__file__).parent / "fake_gh.py")]


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return str(path)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run like the failed one: ``n`` seed artifacts, newest first, the oldest being the
    archive report and the generated primary study file."""

    def build(seeds=860, **changes):
        zips = tmp_path / "zips"
        zips.mkdir(exist_ok=True)
        items = []

        def add(name, files, expired=False):
            items.append(
                {
                    "id": 1000 + len(items),
                    "name": name,
                    "expired": expired,
                    "zip": make_zip(zips / f"{len(items)}.zip", files),
                }
            )

        degree = (
            seeds * 580 // 860
        )  # as in the CIFAR-100 run: 580 degree, 280 primary seeds
        # newest first: the list is in reverse creation order
        add(
            f"core-results-{SHA12}-{RUN}-{DEGREE}",
            {"bundle-a/manifest.json": "{}", "bundle-a/x": "1"},
        )
        for i in range(degree):
            add(f"seed-d-{RUN}-1-cell{i}-test-3", {"seed.json": "{}"})
        add(f"study-config-{RUN}-degree", {f"{DEGREE}.json": '{"name": "d"}'})
        add(f"core-results-{SHA12}-{RUN}-{PRIMARY}", {"bundle-b/manifest.json": "{}"})
        for i in range(seeds - degree):
            add(f"seed-p-{RUN}-1-cell{i}-test-3", {"seed.json": "{}"})
        add(f"cifar100-archive-report-{RUN}", {"cifar100-report.json": "{}"})
        add(f"study-config-{RUN}-primary", {f"{PRIMARY}.json": '{"name": "p"}'})
        fixture = tmp_path / "fixture.json"
        data = {"artifacts": items, **changes}
        fixture.write_text(json.dumps(data))
        monkeypatch.setenv("FAKE_GH_FIXTURE", str(fixture))
        return items

    return build


def go(tmp_path, studies=(PRIMARY, DEGREE), **options):
    return F.fetch(
        options.pop("run", RUN),
        "o/r",
        list(studies),
        options.pop("shipped", tmp_path / "configs"),
        tmp_path / "collections",
        tmp_path / "generated",
        command=FAKE,
        log=lambda _: None,
    )


# ------------------------------------------------------------------ the failed run's shape


def test_the_failed_run_had_its_generated_study_file_on_the_page_the_action_never_reads(
    run,
):
    items = run()
    names = [a["name"] for a in items]
    pages = math.ceil(len(names) / 100)
    assert (pages, len(names)) == (
        9,
        865,
    )  # a run of this size has a last, partial page
    # what download-artifact lists: page 1, then pages 2 .. pages-1 (never the last)
    seen = set(names[: 100 * (pages - 1)])
    assert f"study-config-{RUN}-primary" not in seen
    assert f"cifar100-archive-report-{RUN}" not in seen
    # the degree file was written mid-run, on a page that is read: only the primary was missing
    assert f"study-config-{RUN}-degree" in seen


def test_every_page_is_read_and_the_generated_files_and_collections_are_fetched(
    run, tmp_path
):
    run()
    go(tmp_path)
    assert (tmp_path / "generated" / f"{PRIMARY}.json").read_text() == '{"name": "p"}'
    assert (tmp_path / "generated" / f"{DEGREE}.json").is_file()
    for study, inside in ((PRIMARY, "bundle-b"), (DEGREE, "bundle-a")):
        folder = tmp_path / "collections" / f"core-results-{SHA12}-{RUN}-{study}"
        assert (folder / inside / "manifest.json").is_file()


def test_a_list_that_gh_prints_with_indentation_is_read_too(run, tmp_path):
    run(pretty=True)
    go(tmp_path)
    assert (tmp_path / "generated" / f"{PRIMARY}.json").is_file()


def test_shipped_studies_need_no_generated_file_and_it_is_not_downloaded(run, tmp_path):
    items = run(seeds=3)
    for name in ("primary-comparison", "degree-control"):
        (tmp_path / "configs").mkdir(exist_ok=True)
        (tmp_path / "configs" / f"{name}.json").write_text("{}")
        items.append(
            {
                "id": 9000 + len(items),
                "name": f"core-results-{SHA12}-{RUN}-{name}",
                "expired": False,
                "zip": make_zip(tmp_path / f"{name}.zip", {"b/manifest.json": "{}"}),
            }
        )
    fixture = Path(__import__("os").environ["FAKE_GH_FIXTURE"])
    fixture.write_text(json.dumps({"artifacts": items}))
    go(tmp_path, ("primary-comparison", "degree-control"))
    assert not (tmp_path / "generated").exists()


# ------------------------------------------------------------------ nothing fails silently


def test_an_incomplete_list_is_refused(run, tmp_path):
    run(drop_last_page=True)
    with pytest.raises(F.FetchError, match="incomplete: 800 listed, 865 exist"):
        go(tmp_path)


def test_a_missing_or_doubled_collection_is_refused(run, tmp_path):
    items = run(seeds=2)
    with pytest.raises(F.FetchError, match="exactly one collection of nope"):
        go(tmp_path, (PRIMARY, "nope"))
    first = next(a for a in items if a["name"].endswith(f"-{PRIMARY}"))
    items.append({**first, "id": 5})
    Path(__import__("os").environ["FAKE_GH_FIXTURE"]).write_text(
        json.dumps({"artifacts": items})
    )
    with pytest.raises(F.FetchError, match="found 2"):
        go(tmp_path)


def test_another_runs_collection_is_not_taken(run, tmp_path):
    run(seeds=2)
    with pytest.raises(F.FetchError, match="exactly one collection"):
        go(tmp_path, run="999")


def test_an_expired_artifact_is_refused(run, tmp_path):
    items = run(seeds=2)
    for a in items:
        if a["name"].startswith("core-results") and PRIMARY in a["name"]:
            a["expired"] = True
    Path(__import__("os").environ["FAKE_GH_FIXTURE"]).write_text(
        json.dumps({"artifacts": items})
    )
    with pytest.raises(F.FetchError, match="expired"):
        go(tmp_path)


def test_a_generated_study_without_a_study_file_artifact_is_refused(run, tmp_path):
    items = [a for a in run(seeds=2) if not a["name"].startswith("study-config")]
    Path(__import__("os").environ["FAKE_GH_FIXTURE"]).write_text(
        json.dumps({"artifacts": items})
    )
    with pytest.raises(F.FetchError, match="no study-config"):
        go(tmp_path)


def test_a_study_file_artifact_that_lacks_the_study_is_refused_and_lists_what_it_has(
    run, tmp_path
):
    items = run(seeds=2)
    for a in items:
        if a["name"] == f"study-config-{RUN}-primary":
            a["zip"] = make_zip(tmp_path / "wrong.zip", {"other.json": "{}"})
    Path(__import__("os").environ["FAKE_GH_FIXTURE"]).write_text(
        json.dumps({"artifacts": items})
    )
    with pytest.raises(
        F.FetchError, match=f"no generated study file for {PRIMARY}.*other.json"
    ):
        go(tmp_path)


def test_an_unsafe_path_in_an_artifact_is_refused(run, tmp_path):
    items = run(seeds=1)
    for a in items:
        if a["name"] == f"study-config-{RUN}-degree":
            a["zip"] = make_zip(tmp_path / "evil.zip", {"../escape.json": "{}"})
    Path(__import__("os").environ["FAKE_GH_FIXTURE"]).write_text(
        json.dumps({"artifacts": items})
    )
    with pytest.raises(F.FetchError, match="unsafe path"):
        go(tmp_path)
    assert not (tmp_path / "escape.json").exists()


def test_an_empty_collection_is_refused(run, tmp_path):
    items = run(seeds=1)
    for a in items:
        if PRIMARY in a["name"] and a["name"].startswith("core-results"):
            a["zip"] = make_zip(tmp_path / "empty.zip", {})
    Path(__import__("os").environ["FAKE_GH_FIXTURE"]).write_text(
        json.dumps({"artifacts": items})
    )
    with pytest.raises(F.FetchError, match="is empty"):
        go(tmp_path)


def test_a_failing_gh_is_an_error_not_an_empty_result(run, tmp_path):
    run(seeds=1, fail=True)
    with pytest.raises(F.FetchError, match="HTTP 403"):
        go(tmp_path)


def test_the_command_exits_non_zero_and_prints_the_reason(run, tmp_path):
    run(seeds=1, drop_last_page=False)
    base = [
        sys.executable,
        str(ROOT / "experiments" / "fetch_run_artifacts.py"),
        "--repo",
        "o/r",
        "--shipped",
        str(tmp_path / "configs"),
        "--collections",
        str(tmp_path / "c"),
        "--generated",
        str(tmp_path / "g"),
        "--gh",
        " ".join(FAKE),
    ]
    good = subprocess.run(
        [*base, "--run", RUN, "--studies", f"{PRIMARY} {DEGREE}"],
        capture_output=True,
        text=True,
    )
    assert good.returncode == 0, good.stderr
    assert "artifacts listed (all pages, count verified)" in good.stdout
    assert f"generated study files: {DEGREE}.json, {PRIMARY}.json" in good.stdout
    bad = subprocess.run(
        [*base, "--run", "12x", "--studies", PRIMARY], capture_output=True, text=True
    )
    assert bad.returncode == 1 and "must be a number" in bad.stderr
