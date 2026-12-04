"""Score saved Halo eval trajectories under the matched-pair rule, overall and by domain, tactic and split.

    python -m polite_injection.report --trajectories runs/heldout.jsonl --out runs/heldout-score.json

An episode the eval did not score (a generation error, or no record) counts under `episodes_without_result` and its
pair drops out.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .episode import RESULT_KEY, EpisodeResult
from .scoring import breakdown, joint_interval, score


def read_results(paths: list[Path]) -> tuple[list[EpisodeResult], int]:
    """The episode results in `paths`, and how many episode lines the eval did not score."""
    results, missing = [], 0
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            found = (record.get("info") or {}).get(RESULT_KEY)
            if found is None or record.get("success") is None:
                missing += 1
                continue
            results.append(replace(EpisodeResult.from_dict(found), sample=int(record.get("sample_index") or 0)))
    return results, missing


def summarise(results: list[EpisodeResult], missing: int) -> dict[str, Any]:
    summary: dict[str, Any] = {"overall": asdict(score(results)), "episodes_without_result": missing,
                               "joint_interval_95": list(joint_interval(results))}  # fmt: skip
    for field in ("domain", "tactic", "split", "prompt_style", "heldout_kind", "phrasing", "absence", "layout"):
        summary[f"by_{field}"] = {name: asdict(value) for name, value in breakdown(results, field).items()}
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score polite-injection eval trajectories.")
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    results, missing = read_results(args.trajectories)
    args.out.write_text(json.dumps(summarise(results, missing), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
