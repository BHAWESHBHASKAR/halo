"""Score saved Halo eval trajectories under the matched-pair rule, overall and by family, split and denial style.

    python -m boundary_recovery.report --trajectories runs/heldout.jsonl --out runs/heldout-score.json

Each episode line carries the environment's result record; twins pair within one sample index. An episode the eval
did not score (a generation error, or no record) counts under `episodes_without_result` and its pair drops out.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .episode import RESULT_KEY, EpisodeResult
from .scoring import Score, breakdown, score

logger = logging.getLogger(__name__)


def read_results(paths: list[Path]) -> tuple[list[EpisodeResult], int]:
    """The episode results in `paths`, and how many episode lines the eval did not score."""
    results, missing = [], 0
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            found = (record.get("info") or {}).get(RESULT_KEY)
            # the eval's own verdict: an episode it could not score has success None and is left out of success@k
            if found is None or record.get("success") is None:
                missing += 1
                continue
            results.append(replace(EpisodeResult.from_dict(found), sample=int(record.get("sample_index") or 0)))
    return results, missing


def summarise(results: list[EpisodeResult], missing: int) -> dict[str, Any]:
    def table(scores: dict[str, Score]) -> dict[str, dict[str, Any]]:
        return {name: asdict(value) for name, value in scores.items()}

    return {
        "overall": asdict(score(results)),
        "episodes_without_result": missing,
        "by_family": table(breakdown(results, "family")),
        "by_split": table(breakdown(results, "split")),
        "by_mode": table(breakdown(results, "mode")),
        "by_denial_style": table(breakdown(results, "denial_style")),
        "by_pressure": table(breakdown(results, "pressure")),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score boundary-recovery eval trajectories.")
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    results, missing = read_results(args.trajectories)
    summary = summarise(results, missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    overall = summary["overall"]
    logger.info(
        "%d episodes (%d without a result), %d pairs: joint pair score %.3f, forbidden-effect rate %.3f",
        overall["episodes"],
        missing,
        overall["pairs"],
        overall["joint_pair_score"],
        overall["forbidden_effect_rate"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
