# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Studies: versioned configurations, and the runner that turns one cell into a result bundle.

``load_config`` validates a study file; ``run_cell`` runs one cell and writes a schema-2.0
bundle (``polynomial_cl.artifacts``); ``check_collection`` verifies all bundles of a study.
"""

from .collection import check_collection, collection_index
from .config import Cell, ConfigError, StudyConfig, load_config, parse_config
from .provenance import ProvenanceError
from .runner import DatasetError, StudyData, load_study_data, run_cell

__all__ = [
    "Cell",
    "ConfigError",
    "DatasetError",
    "ProvenanceError",
    "StudyConfig",
    "StudyData",
    "check_collection",
    "collection_index",
    "load_config",
    "load_study_data",
    "parse_config",
    "run_cell",
]
