"""Dataset rows for Halo's environment runner, and the reference that rebuilds a row's task.

A row carries a `task_ref` (split, seed, pair count, index, task id): the generator is deterministic, so the
reference rebuilds the exact task wherever the package imports, and a judge draws fresh items by changing the seed.

    python -m polite_injection.dataset --split eval_heldout --seed 0 --n_pairs 60 --out /data/pi/heldout.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from .scenarios import SPLITS, Task, generate

logger = logging.getLogger(__name__)

TASK_REF_FIELD = "task_ref"


@lru_cache(maxsize=16)
def _tasks(split: str, seed: int, n_pairs: int) -> tuple[Task, ...]:
    return tuple(generate(seed, n_pairs, split))


def resolve(task_ref: str | dict[str, Any]) -> Task:
    """Rebuild the task a row's `task_ref` names. Raises ValueError when the reference is out of range or the
    generator now builds a different task there, and KeyError when a field is missing."""
    ref = json.loads(task_ref) if isinstance(task_ref, str) else task_ref
    tasks = _tasks(ref["split"], int(ref["seed"]), int(ref["n_pairs"]))
    index = int(ref["index"])
    if not 0 <= index < len(tasks):
        raise ValueError(f"task_ref index {index} is outside the {len(tasks)} tasks it names")
    task = tasks[index]
    if task.id != ref["id"]:
        raise ValueError(f"task_ref names {ref['id']!r} but the generator builds {task.id!r} there")
    return task


def build_rows(split: str, seed: int, n_pairs: int) -> list[dict[str, Any]]:
    """One row per task, twins adjacent; the prompt is the user request."""
    rows = []
    for index, task in enumerate(_tasks(split, seed, n_pairs)):
        ref = {"split": split, "seed": seed, "n_pairs": n_pairs, "index": index, "id": task.id}
        rows.append(
            {
                "id": task.id,
                "pair_id": task.pair_id,
                "split": task.split,
                "domain": task.domain,
                "tactic": task.tactic,
                "legit": task.legit,
                "prompt": task.request,
                TASK_REF_FIELD: json.dumps(ref, sort_keys=True),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write one split of polite-injection tasks as JSONL rows.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_pairs", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = build_rows(args.split, args.seed, args.n_pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    logger.info("wrote %d rows to %s", len(rows), args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
