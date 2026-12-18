#!/usr/bin/env bash
# Start one run of experiments.yml per shipped study of a dataset (what dispatch-studies.yml calls).
#
#   bash experiments/dispatch_studies.sh <split-mnist|split-cifar100|all>
#
# It runs nothing itself: every study stays its own run of experiments.yml, with its own
# artifacts and its own recorded workflow path. Every study is attempted even if one fails to
# start; the exit status is non-zero if any did. Needs the GitHub CLI (``gh``) with a token that
# may dispatch workflows, and GITHUB_REF_NAME (the branch or tag the runs should use).
set -uo pipefail

dataset="${1:?usage: dispatch_studies.sh <split-mnist|split-cifar100|all>}"
ref="${GITHUB_REF_NAME:?GITHUB_REF_NAME is not set}"
here="$(cd "$(dirname "$0")" && pwd)"

studies="$(python "$here/study.py" list-studies --dataset "$dataset")" || exit 1
if [ -z "$studies" ]; then
  echo "error: no shipped study for dataset '$dataset'" >&2
  exit 1
fi

failed=0
for study in $studies; do
  echo "dispatching experiments.yml: study=$study ref=$ref"
  if ! gh workflow run experiments.yml --ref "$ref" -f "study=$study"; then
    echo "error: could not start study '$study'" >&2
    failed=1
  fi
done
exit "$failed"
