#!/usr/bin/env bash
# Score the served model on fixed dev runs and generator seeds. Pass --out for the reports and trajectories.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" "$repo/scripts/polite_injection/run_polite.py" "$@" \
    --seeds 0 1 2 \
    --only plain-in_dist plain-heldout plain-structural plain-format plain-controls plain-heldout-greedy
