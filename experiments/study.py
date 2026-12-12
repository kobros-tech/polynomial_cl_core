# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Run a study cell by cell and check the result bundles (the CLI behind ``experiments.yml``).

    plan              the cell ids of a study (one workflow job per cell)
    verify-data       download the dataset and check its files against the study's checksums
    list-studies      the shipped studies of a dataset (what dispatch-studies.yml starts)
    inspect-cifar100  print the checksums and channel statistics a CIFAR-100 study file needs
    run-cell          run one cell over all its seeds and write a validated bundle
    check             validate one bundle
    check-collection  check a folder of downloaded bundles against their study

Every subcommand stops with a non-zero status and a message on the first kind of failure;
nothing here selects, tunes or summarises results.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from polynomial_cl.artifacts import validate_bundle
from polynomial_cl.data.registry import SPECS, get_spec
from polynomial_cl.study import (
    ConfigError,
    DatasetError,
    ProvenanceError,
    check_collection,
    collection_index,
    load_config,
    load_study_data,
    run_cell,
)


def _add_data(p):
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="where the dataset files are (default: data/<the study's dataset>)",
    )
    p.add_argument(
        "--no-download",
        action="store_true",
        help="require the dataset files to exist locally",
    )


def command_plan(args, config):
    cells = config.cell_ids
    print(json.dumps(cells))
    if args.github_output:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write(f"cells={json.dumps(cells)}\n")
            handle.write(f"count={len(cells)}\n")


def _data_dir(args, config):
    if args.data_dir is not None:
        return args.data_dir
    return Path(get_spec(config.dataset["id"]).default_dir)


def command_list_studies(args, config):
    """Print the name of every shipped study (``configs/*.json``) of a dataset, one per line."""
    for path in sorted(
        (Path(__file__).resolve().parents[1] / "configs").glob("*.json")
    ):
        if args.dataset == "all" or load_config(path).dataset["id"] == args.dataset:
            print(path.stem)


def command_inspect_cifar100(args, config):
    """Print the digests and channel statistics a CIFAR-100 study file needs."""
    from polynomial_cl.data.cifar100 import inspect_archive

    report = inspect_archive(args.archive)
    print(json.dumps(report, indent=2))
    if not report["official_md5_match"]:
        raise SystemExit(
            "error: this is not the official CIFAR-100 python archive (MD5 differs)"
        )


def command_verify_data(args, config):
    data = load_study_data(
        config, _data_dir(args, config), download=not args.no_download
    )
    print(f"dataset files match the study: {sorted(data.sha256)}")


def command_run_cell(args, config):
    data = load_study_data(
        config, _data_dir(args, config), download=not args.no_download
    )
    bundle = run_cell(
        config, args.cell, args.output, data, allow_local=args.allow_local
    )
    print(f"wrote and validated {bundle}")


def command_check(args, config):
    problems = validate_bundle(
        args.bundle, check_directory_name=args.check_directory_name
    )
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        raise SystemExit(f"{len(problems)} problem(s) in {args.bundle}")
    print(f"{args.bundle}: valid")


def command_check_collection(args, config):
    problems = check_collection(config, args.root, expected_core_sha=args.core_sha)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        raise SystemExit(f"{len(problems)} problem(s) in the collection")
    index = collection_index(config, args.root)
    if args.index_output:
        args.index_output.write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )
    print(f"collection complete: {index['cells']} cells, core {index['core_sha'][:12]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, handler, *, config=True, **options):
        p = sub.add_parser(name, **options)
        p.set_defaults(handler=handler)
        if config:
            p.add_argument("--config", type=Path, required=True)
        return p

    p = command("plan", command_plan)
    p.add_argument("--github-output", action="store_true")
    p = command("verify-data", command_verify_data)
    _add_data(p)
    p = command("run-cell", command_run_cell)
    _add_data(p)
    p.add_argument("--cell", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--allow-local",
        action="store_true",
        help="outside GitHub Actions: label the bundle local (run id 0)",
    )
    p = command("list-studies", command_list_studies, config=False)
    p.add_argument("--dataset", choices=["all", *sorted(SPECS)], default="all")
    p = command("inspect-cifar100", command_inspect_cifar100, config=False)
    p.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="the downloaded cifar-100-python.tar.gz",
    )
    p = command("check", command_check, config=False)
    p.add_argument("bundle", type=Path)
    p.add_argument("--check-directory-name", action="store_true")
    p = command("check-collection", command_check_collection)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--core-sha")
    p.add_argument("--index-output", type=Path)

    args = parser.parse_args(argv)
    try:
        config = load_config(args.config) if hasattr(args, "config") else None
        args.handler(args, config)
    except (ConfigError, DatasetError, ProvenanceError) as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    main()
