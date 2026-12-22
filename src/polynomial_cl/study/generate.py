# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Complete a CIFAR-100 study template with measured values, never typed ones.

The archive's SHA-256 and channel statistics come from the report of
``data.cifar100.inspect_archive``, which parses only a file with the official MD5. The
degree-control study also needs one rate vector per method: the rates a validated
primary-comparison summary selected (on validation runs only, see ``summary``). The result is
validated by ``parse_config``, so an unfinished file cannot be written.
"""

import copy
import json

from ..data import cifar100
from .config import ConfigError, parse_config


def _unfilled(value, where="study"):
    if isinstance(value, str):
        return [where] if "FILL-IN" in value else []
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _unfilled(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _unfilled(v, f"{where}[{i}]")]
    return []


def selected_rates(summary, report, study="primary-comparison-cifar100"):
    """``{method: rate vector}`` selected by ``study`` in a summary of the same archive."""
    found = [s for s in summary.get("studies", []) if s.get("study") == study]
    if len(found) != 1:
        raise ConfigError(f"the summary has no single study {study!r}")
    if found[0]["dataset"]["sha256"] != report["study_file"]["dataset.sha256"]:
        raise ConfigError("the summary was computed on another archive than the report")
    vectors = {}
    for row in found[0]["rows"]:
        if row["role"] != "selected":
            continue
        if row["method"] in vectors:
            raise ConfigError(f"two selected rows for method {row['method']!r}")
        if row["base_rates"] is None:
            raise ConfigError(f"no rate was selected for method {row['method']!r}")
        vectors[row["method"]] = list(row["base_rates"])
    return vectors


def fill_template(template, report, summary=None):
    """The completed study (a dict) from a template, an archive report and a selection."""
    if not (
        report.get("official_md5_match") is True
        and report.get("md5") == cifar100.OFFICIAL_MD5
        and "study_file" in report
    ):
        raise ConfigError("the report is not that of the official CIFAR-100 archive")
    study = copy.deepcopy(template)
    study["dataset"]["sha256"] = dict(report["study_file"]["dataset.sha256"])
    study["dataset"]["normalization"] = copy.deepcopy(
        report["study_file"]["dataset.normalization"]
    )
    if study["rates"]["kind"] == "per_method":
        if summary is None:
            raise ConfigError(
                "rates.vectors need the summary of the CIFAR-100 primary-comparison"
            )
        study["rates"]["vectors"] = selected_rates(summary, report)
    left = _unfilled(study)
    if left:
        raise ConfigError(f"unresolved placeholders: {', '.join(left)}")
    parse_config(study)
    return study


def study_text(study):
    return json.dumps(study, indent=2) + "\n"
