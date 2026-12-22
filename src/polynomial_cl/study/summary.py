# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""One compact summary of complete study collections.

Every collection is first checked with ``check_collection`` (every planned cell, every seed,
valid bundles, one revision); an incomplete or invalid one is refused and nothing is written.
All metrics are recomputed from the accuracy matrices of the bundles.

**Selection reads validation (``selection`` role) runs only.** ``select`` is given nothing
else; the test runs are summarised afterwards, for the selected cells and the baselines. The
rules are the ones the repository already uses, fixed before any result is seen:

* a rate grid (primary comparison): per method, the highest mean validation accuracy, as in
  ``experiments/rate_selection.py``; ties go to less forgetting, then to the earlier cell;
* fixed rates with degree controls (degree control): ``degree_control.choose_feasible``: the
  acquisition floor on arrival accuracy, the accuracy/forgetting Pareto front, then the
  largest accuracy - forgetting. No feasible candidate means no selection.
"""

import json
import shutil
from pathlib import Path

import numpy as np

from ..artifacts import parse_json, schema
from ..continual.degree_control import (
    ACQUISITION_FLOOR,
    choose_feasible,
    mean_metrics,
    paired_difference,
)
from ..metrics import forgetting
from .collection import cell_of_manifest, check_collection

SUMMARY_FORMAT = "polynomial-cl-study-summary/1"
ONES = (1.0, 1.0, 1.0, 1.0)


class SummaryError(ValueError):
    """The collections cannot be summarised; the message says what is wrong."""


def run_metrics(entry):
    """The metrics of one bundle run entry, from its accuracy matrix (lower triangle)."""
    matrix = np.array(
        [
            [np.nan if v is None else float(v) for v in row]
            for row in entry["accuracy_matrix"]
        ]
    )
    last = len(matrix) - 1
    lost = forgetting(matrix, last)
    return {
        "seed": entry["seed"],
        "accuracy_matrix": entry["accuracy_matrix"],
        "final_mean_accuracy": float(np.mean(matrix[last])),
        "final_current_accuracy": float(matrix[last, last]),
        "mean_forgetting": float(np.mean(lost[:-1])),
    }


def select(validation_runs, kind, floor=ACQUISITION_FLOOR):
    """``{method label: chosen cell id or None}`` from ``{label: {cell id: runs}}``.

    ``validation_runs`` must hold selection-role runs only; there is no other input.
    """
    chosen = {}
    for label, cells in validation_runs.items():
        metrics = {cell: mean_metrics(runs) for cell, runs in cells.items()}
        if kind == "grid":
            chosen[label] = max(
                metrics,
                key=lambda c: (
                    metrics[c]["final_mean_accuracy"],
                    -metrics[c]["mean_forgetting"],
                ),
            )
        else:
            chosen[label] = choose_feasible(metrics, floor)
    return chosen


def _stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def _measure(runs):
    matrices = [r["accuracy_matrix"] for r in runs]
    n = len(matrices[0])
    return {
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "accuracy": _stats([r["final_mean_accuracy"] for r in runs]),
        "forgetting": _stats([r["mean_forgetting"] for r in runs]),
        # accuracy on each experience right after it was learned (initial learning)
        "arrival_accuracy_by_experience": [
            _stats([m[t][t] for m in matrices]) for t in range(n)
        ],
        # mean accuracy over every experience seen so far, after each experience
        "seen_accuracy_after_experience": [
            _stats([np.mean(m[t][: t + 1]) for m in matrices]) for t in range(n)
        ],
        # accuracy on each experience at the end
        "final_accuracy_by_experience": [
            _stats([m[n - 1][t] for m in matrices]) for t in range(n)
        ],
    }


def _label(method, beta):
    return method if method == "ordinary" else f"{method} (beta {beta:g})"


def find_bundles(root):
    """``{study name: [bundle folders]}`` under ``root``, however artifacts were unpacked."""
    found = {}
    for manifest in sorted(Path(root).rglob(schema.MANIFEST_FILE)):
        folder = manifest.parent
        names = set()
        for record in sorted(folder.glob(f"{schema.LOGS_DIR}/seeds/*.execution.json")):
            try:
                names.add(parse_json(record.read_bytes())["study"])
            except (ValueError, KeyError, TypeError) as error:
                raise SummaryError(
                    f"invalid execution record {record}: {error}"
                ) from None
        if len(names) != 1:
            raise SummaryError(
                f"{folder.name}: cannot tell which study the bundle belongs to"
            )
        found.setdefault(names.pop(), []).append(folder)
    return found


def _gather(config, folders, destination):
    """Copy one study's bundles together, check them, and return their manifests."""
    destination.mkdir(parents=True)
    for folder in folders:
        target = destination / folder.name
        if target.exists():
            raise SummaryError(f"{config.name}: {folder.name} is present twice")
        shutil.copytree(folder, target)
    problems = check_collection(config, destination)
    if problems:
        raise SummaryError(
            f"{config.name}: the collection is incomplete or invalid:\n  "
            + "\n  ".join(problems)
        )
    return [
        parse_json((p / schema.MANIFEST_FILE).read_bytes())
        for p in sorted(destination.iterdir())
    ]


def summarize_study(config, manifests, floor=ACQUISITION_FLOOR):
    """``(summary of one study, per-seed records)`` from its checked manifests."""
    by_cell = {cell_of_manifest(config, m).id: m for m in manifests}
    runs = {
        cell.id: {
            role: sorted(
                (run_metrics(e) for e in by_cell[cell.id]["runs"] if e["role"] == role),
                key=lambda r: r["seed"],
            )
            for role in schema.ROLES
        }
        for cell in config.cells
    }
    kind = config.rates["kind"]
    methods = {
        _label(name, beta): [
            c for c in config.cells if (c.method, c.beta) == (name, beta)
        ]
        for name, beta in config.methods
    }
    validation = {
        label: {c.id: runs[c.id]["selection"] for c in cells}
        for label, cells in methods.items()
    }
    chosen = select(validation, kind, floor)

    # Selection is finished. Test runs are read from here on.
    def row(label, cells, cell_id, role):
        cell = next((c for c in cells if c.id == cell_id), None)
        first = cells[0]
        out = {
            "role": role,
            "method": first.method,
            "beta": first.beta,
            "label": label,
            "cell": cell_id,
            "base_rates": None,
            "degree_control": None,
            "effective_rates": None,
            "at_grid_edge": None,
            "validation": None,
            "test": None,
        }
        if cell is None:
            return out
        out.update(
            base_rates=list(cell.base_rates),
            degree_control=list(cell.control),
            effective_rates=[r * m for r, m in zip(cell.base_rates, cell.control)],
            validation=_measure(runs[cell.id]["selection"]),
            test=_measure(runs[cell.id]["test"]),
        )
        if kind == "grid":
            grid = config.rates["values"]
            out["at_grid_edge"] = cell.base_rates[0] in (grid[0], grid[-1])
        return out

    rows, comparisons, baselines = [], [], {}
    for label, cells in methods.items():
        rows.append(row(label, cells, chosen[label], "selected"))
        if kind == "per_method":
            ones = [c.id for c in cells if c.control == ONES]
            if ones:
                baselines[label] = ones[0]
                rows.append(row(label, cells, ones[0], "baseline"))

    def compare(what, cell_id, baseline_id):
        if cell_id is None or baseline_id is None:
            comparisons.append({"comparison": what, "available": False})
            return
        a, b = runs[cell_id]["test"], runs[baseline_id]["test"]
        comparisons.append(
            {
                "comparison": what,
                "available": True,
                "accuracy_difference": paired_difference(a, b, "final_mean_accuracy"),
                "forgetting_difference": paired_difference(a, b, "mean_forgetting"),
            }
        )

    if kind == "grid":
        labels = list(methods)
        if "ordinary" in labels:
            for label in labels:
                if label != "ordinary":
                    compare(
                        f"{label} minus ordinary", chosen[label], chosen["ordinary"]
                    )
        rule = "per method: highest mean validation accuracy (ties: less forgetting)"
    else:
        for label, baseline in baselines.items():
            compare(
                f"{label}: selected control minus all-ones control",
                chosen[label],
                baseline,
            )
        rule = (
            f"per method: arrival accuracy of every experience >= {floor:g} (seed means), "
            "then Pareto front of accuracy and forgetting, then largest accuracy - "
            "forgetting; no feasible candidate: no selection"
        )

    candidates = []
    for label, cells in validation.items():
        for cell_id, cell_runs in cells.items():
            m = mean_metrics(cell_runs)
            candidates.append(
                {
                    "label": label,
                    "cell": cell_id,
                    "accuracy": m["final_mean_accuracy"],
                    "forgetting": m["mean_forgetting"],
                    "min_arrival_accuracy": m["min_mean_immediate_accuracy"],
                    "feasible": None
                    if kind == "grid"
                    else m["min_mean_immediate_accuracy"] >= floor,
                }
            )

    first = manifests[0]
    summary = {
        "study": config.name,
        "dataset": dict(config.dataset),
        "protocol": dict(config.protocol),
        "protocol_fingerprint": first["protocol"]["fingerprint"],
        "seeds": dict(config.seeds),
        "training": dict(config.training),
        "replay": dict(config.replay),
        "n_ref_per_class": config.n_ref_per_class,
        "n_cells": len(config.cells),
        "runs_per_cell": config.runs_per_cell,
        "core_sha": first["core_sha"],
        "stable_sha": first["stable_sha"],
        "workflow": first["workflow"],
        "selection_rule": rule,
        "rows": rows,
        "baseline_comparisons": comparisons,
        "validation_candidates": candidates,
    }
    records = {
        cell.id: {
            "method": cell.method,
            "beta": cell.beta,
            "base_rates": list(cell.base_rates),
            "degree_control": list(cell.control),
            "runs": runs[cell.id],
        }
        for cell in config.cells
    }
    return summary, records


def _pct(stats):
    return f"{100 * stats['mean']:.2f} ± {100 * stats['std']:.2f}"


def _curve(stats):
    return " | ".join(f"{100 * s['mean']:.1f}" for s in stats)


def render_markdown(summary):
    lines = ["# Study summary", ""]
    lines += [
        "Accuracy and forgetting in percent, mean ± sample standard deviation over seeds.",
        "Configurations were selected on validation runs only.",
        "",
    ]
    for s in summary["studies"]:
        local = s["workflow"].get("run_id") == 0
        lines += [f"## {s['study']} ({s['dataset']['id']})", ""]
        if local:
            lines += [
                "**Local run, not a GitHub Actions result** (bundle run id 0).",
                "",
            ]
        else:
            lines += [f"Run: {s['workflow'].get('url', s['workflow'].get('run_id'))}"]
        lines += [
            f"Core `{s['core_sha'][:12]}`, stable `{s['stable_sha'][:12]}`. "
            f"{s['n_cells']} cells; validation seeds {s['seeds']['selection']}, test seeds "
            f"{s['seeds']['test']}; {s['training']['epochs']} epochs, batch "
            f"{s['training']['batch_size']}, {s['replay']['memory_per_class']} stored "
            f"examples per class ({s['replay']['sampling']}), "
            f"{s['n_ref_per_class']} reference examples per class.",
            "",
            f"Selection rule: {s['selection_rule']}.",
            "",
            "| method | role | rates | degree control | val accuracy | val forgetting "
            "| test accuracy | test forgetting | test seeds |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in s["rows"]:
            if r["cell"] is None:
                lines.append(
                    f"| {r['label']} | {r['role']} | none feasible | – | – | – | – | – | – |"
                )
                continue
            edge = " (grid edge)" if r["at_grid_edge"] else ""
            lines.append(
                f"| {r['label']} | {r['role']} | {r['base_rates']}{edge} | "
                f"{r['degree_control']} | {_pct(r['validation']['accuracy'])} | "
                f"{_pct(r['validation']['forgetting'])} | {_pct(r['test']['accuracy'])} | "
                f"{_pct(r['test']['forgetting'])} | {r['test']['n_seeds']} |"
            )
        lines += [
            "",
            "Baseline comparison (test, paired by seed, percentage points):",
            "",
        ]
        for c in s["baseline_comparisons"]:
            if not c["available"]:
                lines.append(f"- {c['comparison']}: not available (no selection).")
                continue
            a, f = c["accuracy_difference"], c["forgetting_difference"]
            lines.append(
                f"- {c['comparison']}: accuracy {100 * a['mean_diff']:+.2f} ± "
                f"{100 * a['std_diff']:.2f}, forgetting {100 * f['mean_diff']:+.2f} ± "
                f"{100 * f['std_diff']:.2f} (n = {a['n']})."
            )
        measured = [r for r in s["rows"] if r["cell"] is not None]
        if not measured:
            lines.append("")
            continue
        n = len(measured[0]["test"]["arrival_accuracy_by_experience"])
        head = " | ".join(str(t + 1) for t in range(n))
        for title, key in (
            ("Test accuracy on each experience right after learning it", "arrival"),
            ("Test accuracy over all experiences seen, after each experience", "seen"),
        ):
            field = (
                "arrival_accuracy_by_experience"
                if key == "arrival"
                else "seen_accuracy_after_experience"
            )
            lines += [
                "",
                f"{title}:",
                "",
                f"| method, role | {head} |",
                "| --- |" + " --- |" * n,
            ]
            lines += [
                f"| {r['label']}, {r['role']} | {_curve(r['test'][field])} |"
                for r in measured
            ]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_summary(
    configs, collections, summary_dir, evidence_dir, floor=ACQUISITION_FLOOR
):
    """Write ``summary.json``/``report.md`` and the evidence; refuse anything incomplete."""
    names = [c.name for c in configs]
    if len(set(names)) != len(names) or not names:
        raise SummaryError("give each study once")
    found = find_bundles(collections)
    missing = sorted(set(names) - set(found))
    extra = sorted(set(found) - set(names))
    if missing or extra:
        raise SummaryError(
            f"studies without bundles: {missing}; bundles of other studies: {extra}"
        )
    evidence_dir = Path(evidence_dir)
    studies, records = [], {}
    for config in configs:
        manifests = _gather(
            config, found[config.name], evidence_dir / "collections" / config.name
        )
        study, records[config.name] = summarize_study(config, manifests, floor)
        studies.append(study)
    for key in ("core_sha", "stable_sha"):
        if len({s[key] for s in studies}) > 1:
            raise SummaryError(f"the studies were run at different {key}")
    summary = {"format": SUMMARY_FORMAT, "studies": studies}
    summary_dir = Path(summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    for path, text in (
        (summary_dir / "summary.json", json.dumps(summary, indent=2, allow_nan=False)),
        (summary_dir / "report.md", render_markdown(summary)),
        (evidence_dir / "records.json", json.dumps(records, allow_nan=False)),
        (evidence_dir / "summary.json", json.dumps(summary, indent=2, allow_nan=False)),
    ):
        path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    return summary
