# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Result bundles: schema 2.0 and the core-side validator.

``validate_bundle(path)`` lists every defect of a bundle directory; ``check_bundle(path)``
raises ``BundleError`` instead. The package reads files and writes nothing. It is
independent of the models, protocols and experiments, and imports only the standard library.
"""

from .schema import API_GENERATION, SCHEMA_VERSION
from .validator import BundleError, check_bundle, parse_json, validate_bundle

__all__ = [
    "API_GENERATION",
    "SCHEMA_VERSION",
    "BundleError",
    "check_bundle",
    "parse_json",
    "validate_bundle",
]
