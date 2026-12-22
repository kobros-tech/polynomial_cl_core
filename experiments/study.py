# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Run a study seed by seed and check the result bundles (the CLI behind ``experiments.yml``).

    plan              the cell ids and the seed jobs of a study (one workflow job per seed)
    verify-data       download the dataset and check its files against the study's checksums
    run-seed          run one seed of one cell and write its seed record
    assemble          assemble the bundles of the cells whose seed records are all present
    run-cell          run one cell over all its seeds in one process and write its bundle
    list-studies      the shipped studies of a dataset (what dispatch-studies.yml runs)
    environments      how the environments of downloaded seed records differ, field by field
    inspect-cifar100  print the checksums and channel statistics a CIFAR-100 study file needs
    check             validate one bundle
    check-collection  check a folder of downloaded bundles against their study
    make-config       complete a CIFAR-100 template with measured values
    summarize         one summary of complete collections (selection on validation only)

Every subcommand stops with a non-zero status and a message on the first kind of failure;
only ``summarize`` selects (on validation runs) and aggregates results.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from polynomial_cl.artifacts import parse_json, schema, validate_bundle
from polynomial_cl.data.registry import SPECS, get_spec
from polynomial_cl.study import (
    ConfigError,
    DatasetError,
    IncompleteCell,
    ProvenanceError,
    SeedRecordError,
    assemble_cell,
    check_collection,
    chunk_jobs,
    collection_index,
    load_config,
    load_study_data,
    run_cell,
    run_seed,
    seed_jobs,
    write_seed_record,
)
from polynomial_cl.study.generate import fill_template, study_text
from polynomial_cl.study.summary import SummaryError, build_summary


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
        jobs = seed_jobs(config)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write(f"cells={json.dumps(cells)}\n")
            handle.write(f"count={len(cells)}\n")
            handle.write(f"seeds={len(jobs)}\n")
            for index, chunk in enumerate(chunk_jobs(jobs)):
                handle.write(f"chunk{index}={json.dumps(chunk)}\n")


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


def command_environments(args, config):
    """Report how the environments of the seed records under a folder differ (read-only).

    Prints, for every field of the complete environment record and for every field of the
    compatibility identity that the assembly compares, each distinct value and how many records
    carry it. Exits non-zero if the identity differs, i.e. if assembly would refuse the records.
    Nothing is read but ``execution.json`` and nothing is written.
    """
    from polynomial_cl.study import provenance

    root = args.seeds
    folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    environments = {}
    for folder in folders:
        path = folder / "execution.json"
        if not path.is_file():
            continue
        try:
            execution = parse_json(path.read_bytes())
        except ValueError as error:
            raise SystemExit(f"error: {folder.name}: {error}") from None
        environments[folder.name] = (execution or {}).get("environment")
    if not environments:
        raise SystemExit(f"error: no seed records under {root}")

    def tally(rows):
        counts = {}
        for value in rows:
            key = json.dumps(value)
            counts[key] = counts.get(key, 0) + 1
        return {"distinct": len(counts), "values": counts}

    identities = {
        n: provenance.environment_identity(e) for n, e in environments.items()
    }
    complete = {
        field: tally((e or {}).get(field) for e in environments.values())
        for field in schema.ENVIRONMENT_KEYS
    }
    compared = {
        field: tally(i.get(field) for i in identities.values())
        for field in sorted({f for i in identities.values() for f in i})
    }
    differing = sorted(f for f, v in compared.items() if v["distinct"] > 1)
    # the platform string is machine metadata only if nothing derived from it differs
    platform_parts = {"platform", "system", "machine", "libc"}
    descriptive = (
        ["platform"]
        if complete["platform"]["distinct"] > 1 and not platform_parts & set(differing)
        else []
    )
    print(
        json.dumps(
            {
                "records": len(environments),
                "complete_record": complete,
                "compatibility_identity": compared,
                "identity_differs_in": differing,
                "differs_only_as_machine_metadata": descriptive,
                "compatible": not differing,
            },
            indent=2,
        )
    )
    if differing:
        raise SystemExit(
            f"error: the environments differ in {differing}: assembly refuses these records"
        )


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


def command_run_seed(args, config):
    data = load_study_data(
        config,
        _data_dir(args, config),
        download=not args.no_download,
        roles=(args.role,),
    )
    record = run_seed(
        config,
        config.cell(args.cell),
        data,
        args.role,
        args.seed,
        allow_local=args.allow_local,
    )
    write_seed_record(record, args.output)
    print(f"wrote the seed record of {args.cell} {args.role} seed {args.seed}")


def command_assemble(args, config):
    incomplete, failed, written = [], [], []
    for cell_id in config.cell_ids:
        try:
            written.append(
                assemble_cell(
                    config,
                    cell_id,
                    args.seeds,
                    args.output,
                    allow_local=args.allow_local,
                    name_with_cell=True,
                )
            )
        except IncompleteCell as error:
            incomplete.append(error)
        except SeedRecordError as error:
            failed.append(f"cell {cell_id}: {error}")
    for error in incomplete:
        print(str(error), file=sys.stderr)
    for message in failed:
        print(message, file=sys.stderr)
    print(f"assembled {len(written)} of {len(config.cell_ids)} cells")
    if incomplete or failed:
        raise SystemExit(
            f"{len(incomplete)} cell(s) incomplete, {len(failed)} inconsistent: "
            "re-run the failed jobs and assemble again"
        )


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


def command_make_config(args, config):
    template = json.loads(args.template.read_text(encoding="utf-8"))
    report = json.loads(args.report.read_text(encoding="utf-8"))
    summary = None
    if args.selection is not None:
        summary = json.loads(args.selection.read_text(encoding="utf-8"))
    study = fill_template(template, report, summary)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{study['name']}.json"
    path.write_text(study_text(study), encoding="utf-8")
    print(f"wrote {path}")


def command_summarize(args, config):
    build_summary(
        [load_config(path) for path in args.configs],
        args.collections,
        args.summary_output,
        args.evidence_output,
    )
    print((args.summary_output / "report.md").read_text(encoding="utf-8"))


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
    p = command("run-seed", command_run_seed)
    _add_data(p)
    p.add_argument("--cell", required=True)
    p.add_argument("--role", required=True, choices=["selection", "test"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument(
        "--output", type=Path, required=True, help="the seed record directory"
    )
    p.add_argument("--allow-local", action="store_true")
    p = command("assemble", command_assemble)
    p.add_argument(
        "--seeds", type=Path, required=True, help="folder of downloaded seed records"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-local", action="store_true")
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
    p = command("environments", command_environments, config=False)
    p.add_argument(
        "--seeds", type=Path, required=True, help="folder of downloaded seed records"
    )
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

    p = command("make-config", command_make_config, config=False)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument(
        "--report", type=Path, required=True, help="output of inspect-cifar100"
    )
    p.add_argument(
        "--selection", type=Path, help="summary.json of the primary comparison"
    )
    p.add_argument("--output", type=Path, required=True, help="folder for the study")
    p = command("summarize", command_summarize, config=False)
    p.add_argument("--study", dest="configs", type=Path, action="append", required=True)
    p.add_argument("--collections", type=Path, required=True)
    p.add_argument("--summary-output", type=Path, required=True)
    p.add_argument("--evidence-output", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        config = load_config(args.config) if hasattr(args, "config") else None
        args.handler(args, config)
    except (
        ConfigError,
        DatasetError,
        ProvenanceError,
        SeedRecordError,
        SummaryError,
    ) as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    main()
