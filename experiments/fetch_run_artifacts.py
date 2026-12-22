# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Fetch the collections and generated study files of one workflow run (for summarize.yml).

``actions/download-artifact`` cannot be used for this: given a run id and a pattern it lists the
run's artifacts through the REST API but never reads the last page of the list, so with several
hundred seed artifacts the oldest ones (the generated study files, written first) are
invisible, and a pattern that matches nothing is not an error. This script lists every page
(``gh api --paginate``), refuses a list whose length differs from the run's ``total_count``,
requires exactly one collection per study and every generated study file, downloads each by
artifact id, and prints what it found and where it put it. It reads only (``actions: read``).

    python experiments/fetch_run_artifacts.py --run 123 --repo owner/name \\
        --studies "primary-comparison degree-control" --shipped configs \\
        --collections collections --generated generated

Authentication is the ``gh`` CLI's (``GITHUB_TOKEN`` in a workflow).
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path


class FetchError(RuntimeError):
    """The artifacts of the run are not what the summary needs; the message says what."""


def gh(args, *, binary=False, command=("gh",)):
    result = subprocess.run([*command, *args], capture_output=True, check=False)  # noqa: S603 - fixed argument list, no shell
    if result.returncode != 0:
        raise FetchError(
            f"`gh {' '.join(args)}` failed ({result.returncode}): "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout if binary else result.stdout.decode()


def list_artifacts(repo, run, command=("gh",)):
    """Every artifact of the run, all pages, checked against the run's own count."""
    base = f"repos/{repo}/actions/runs/{run}/artifacts"
    text = gh(
        ["api", "--paginate", f"{base}?per_page=100", "--jq", ".artifacts[]"],
        command=command,
    )
    artifacts, decoder, at = [], json.JSONDecoder(), 0
    while at < len(text):  # one JSON value after another, however gh lays them out
        if text[at].isspace():
            at += 1
            continue
        value, at = decoder.raw_decode(text, at)
        artifacts.append(value)
    total = int(
        gh(["api", f"{base}?per_page=1", "--jq", ".total_count"], command=command)
    )
    if len(artifacts) != total:
        raise FetchError(
            f"the list of artifacts of run {run} is incomplete: {len(artifacts)} listed, "
            f"{total} exist"
        )
    return artifacts


def pick(artifacts, pattern, what):
    found = [a for a in artifacts if re.fullmatch(pattern, a["name"])]
    expired = [a["name"] for a in found if a.get("expired")]
    if expired:
        raise FetchError(f"{what} has expired: {', '.join(expired)}")
    return found


def extract(data, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise FetchError(f"unsafe path in an artifact: {member}")
        archive.extractall(destination)


def download(repo, artifact, destination, command):
    data = gh(
        ["api", f"repos/{repo}/actions/artifacts/{artifact['id']}/zip"],
        binary=True,
        command=command,
    )
    extract(data, destination)


def tree(root):
    return sorted(
        str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file()
    )


def fetch(
    run, repo, studies, shipped, collections, generated, command=("gh",), log=print
):
    run = str(run)
    if not re.fullmatch(r"[0-9]+", run):
        raise FetchError("the run id must be a number")
    artifacts = list_artifacts(repo, run, command)
    log(f"run {run}: {len(artifacts)} artifacts listed (all pages, count verified)")

    chosen = {}
    for study in studies:
        pattern = rf"core-results-[0-9a-f]{{12}}-{run}-{re.escape(study)}"
        found = pick(artifacts, pattern, f"the collection of {study}")
        if len(found) != 1:
            near = sorted(a["name"] for a in artifacts if study in a["name"])
            raise FetchError(
                f"expected exactly one collection of {study} in run {run}, found "
                f"{len(found)}; artifacts naming the study: {near or 'none'}"
            )
        chosen[study] = found[0]

    need_generated = [s for s in studies if not (Path(shipped) / f"{s}.json").is_file()]
    configs = pick(artifacts, rf"study-config-{run}-.+", "a generated study file")
    if need_generated and not configs:
        raise FetchError(
            f"{', '.join(need_generated)} is not a shipped study and run {run} has no "
            f"study-config-{run}-* artifact"
        )
    for artifact in configs if need_generated else []:
        log(f"downloading {artifact['name']} (id {artifact['id']}) -> {generated}")
        download(repo, artifact, Path(generated), command)
    for study in need_generated:
        if not (Path(generated) / f"{study}.json").is_file():
            raise FetchError(
                f"no generated study file for {study}; generated files: "
                f"{tree(generated) if Path(generated).is_dir() else 'none'}"
            )
    for artifact in chosen.values():
        target = Path(collections) / artifact["name"]
        log(f"downloading {artifact['name']} (id {artifact['id']}) -> {target}")
        download(repo, artifact, target, command)
        files = tree(target)
        if not files:
            raise FetchError(f"the collection {artifact['name']} is empty")
        log(f"  {len(files)} files")
    if need_generated:
        log(f"generated study files: {', '.join(tree(generated))}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--studies", required=True, help="space-separated study names")
    parser.add_argument("--shipped", type=Path, default=Path("configs"))
    parser.add_argument("--collections", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument(
        "--gh", default=os.environ.get("FETCH_GH", "gh"), help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    try:
        fetch(
            args.run,
            args.repo,
            args.studies.split(),
            args.shipped,
            args.collections,
            args.generated,
            command=tuple(args.gh.split()),
        )
    except (FetchError, zipfile.BadZipFile, json.JSONDecodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
