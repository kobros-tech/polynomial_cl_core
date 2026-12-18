# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""CI layout: a fast ``tests`` workflow and a separate ``notebooks`` workflow, both automatic.

Static text checks on the workflow files (no YAML dependency, nothing is run).
"""

import re
from pathlib import Path

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"


def _without_comments(text):
    return "\n".join(
        line.split(" #", 1)[0]
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
    )


def _triggers(name):
    """The part of a workflow file before ``jobs:`` (name, triggers, permissions)."""
    text = _without_comments((WORKFLOWS / name).read_text(encoding="utf-8"))
    return text.split("\njobs:", 1)[0]


def test_fast_tests_workflow_does_not_execute_notebooks():
    text = _without_comments((WORKFLOWS / "tests.yml").read_text(encoding="utf-8"))
    assert not re.search(r"-m\s+['\"]?slow|nbconvert|\.ipynb|notebook", text, re.I)


def test_fast_tests_workflow_covers_python_3_11_and_3_12():
    text = (WORKFLOWS / "tests.yml").read_text(encoding="utf-8")
    assert re.search(r'python-version:\s*\[\s*"3\.11"\s*,\s*"3\.12"\s*\]', text)


def test_notebook_workflow_is_automatic_like_tests_and_lint():
    for name in ("tests.yml", "lint.yml", "notebooks.yml"):
        triggers = _triggers(name)
        for required in ("push", "pull_request"):
            assert re.search(rf"^\s*{required}:", triggers, re.M), (name, required)


def test_notebook_workflow_runs_the_slow_notebook_tests():
    text = (WORKFLOWS / "notebooks.yml").read_text(encoding="utf-8")
    assert "python -m pytest -m slow" in text
