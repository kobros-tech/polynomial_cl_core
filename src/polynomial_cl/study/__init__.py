# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Studies: versioned configurations, and the runner that turns one cell into a result bundle.

``load_config`` validates a study file; ``run_cell`` runs one cell and writes a schema-2.0
bundle (``polynomial_cl.artifacts``); ``check_collection`` verifies all bundles of a study.
"""

from .collection import check_collection, collection_index
from .config import Cell, ConfigError, StudyConfig, load_config, parse_config
from .plan import chunk_jobs, seed_jobs
from .provenance import ProvenanceError
from .runner import (
    DatasetError,
    IncompleteCell,
    SeedRecord,
    SeedRecordError,
    StudyData,
    assemble_cell,
    load_study_data,
    read_seed_record,
    run_cell,
    run_seed,
    write_seed_record,
)

__all__ = [
    "Cell",
    "ConfigError",
    "DatasetError",
    "IncompleteCell",
    "ProvenanceError",
    "SeedRecord",
    "SeedRecordError",
    "StudyConfig",
    "StudyData",
    "assemble_cell",
    "check_collection",
    "chunk_jobs",
    "collection_index",
    "load_config",
    "load_study_data",
    "parse_config",
    "read_seed_record",
    "run_cell",
    "run_seed",
    "seed_jobs",
    "write_seed_record",
]
