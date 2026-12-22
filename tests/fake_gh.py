# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""A stand-in for the ``gh`` CLI that serves a made-up run's artifacts from a JSON fixture.

Only what ``experiments/fetch_run_artifacts.py`` calls: ``gh api [--paginate] <url> [--jq ..]``.
Pages are 100 artifacts, newest first, as GitHub's list is. The fixture
``{"artifacts": [{"id", "name", "expired", "zip": "<path>"}...], "drop_last_page": bool,
"fail": bool}`` is read from ``$FAKE_GH_FIXTURE``.
"""

import json
import os
import re
import sys

fixture = json.load(open(os.environ["FAKE_GH_FIXTURE"], encoding="utf-8"))
args = sys.argv[1:]
if fixture.get("fail"):
    print("HTTP 403: Resource not accessible by integration", file=sys.stderr)
    sys.exit(1)
assert args[0] == "api"
paginate = "--paginate" in args
url = next(a for a in args[1:] if not a.startswith("--") and "." not in a[:1])
artifacts = fixture["artifacts"]
if re.search(r"/actions/runs/\d+/artifacts", url):
    if "--jq" in args and args[args.index("--jq") + 1] == ".total_count":
        print(len(artifacts))
    else:
        assert paginate and "per_page=100" in url
        pages = [artifacts[i : i + 100] for i in range(0, len(artifacts), 100)]
        if fixture.get("drop_last_page"):
            pages = pages[:-1]
        for page in pages:
            for artifact in page:
                shown = {k: artifact[k] for k in ("id", "name", "expired")}
                print(json.dumps(shown, indent=2 if fixture.get("pretty") else None))
    sys.exit(0)
match = re.fullmatch(r"repos/[^/]+/[^/]+/actions/artifacts/(\d+)/zip", url)
assert match, url
artifact = next(a for a in artifacts if a["id"] == int(match.group(1)))
sys.stdout.buffer.write(open(artifact["zip"], "rb").read())
