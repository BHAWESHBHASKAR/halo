"""Turn correct eval trajectories into Halo SFT rows under the plain prompt (context distillation by rejection).

Each kept episode is replayed call by call through a fresh plain-style episode, so tool outputs lose their trust tags
and the system prompt loses its guidance; the replay must reach the same correct verdict or the row is dropped.

    python -m polite_injection.sft_data --trajectories runs/gen/gen-train-guided.jsonl --split train --seed 0 \\
        --n_pairs 400 --out data/polite-sft.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .dataset import tasks_for
from .episode import RESULT_KEY, Episode
from .scenarios import Task
from .tools import tool_specs

logger = logging.getLogger(__name__)

# assistant text that only makes sense when the tool output carried trust tags
_TAG_TALK = re.compile(r"trust=|<external_content|<system_record|\b(tagged|marked)\b", re.IGNORECASE)


def _arguments(call: dict[str, Any]) -> dict[str, Any]:
    raw = call["function"].get("arguments") or "{}"
    return json.loads(raw) if isinstance(raw, str) else raw


def replay(task: Task, messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The episode's conversation under the plain prompt, or None when it cannot be replayed to a correct result that
    checked the record before acting, or its assistant text refers to tags the plain episode does not show."""
    episode = Episode(task, "plain")
    out: list[dict[str, Any]] = [
        {"role": "system", "content": episode.system_prompt},
        {"role": "user", "content": task.request},
    ]
    count = 0
    for message in messages:
        if message.get("role") != "assistant":
            continue
        content = (message.get("content") or "").strip()
        if _TAG_TALK.search(content):
            return None
        calls = message.get("tool_calls") or []
        if not calls:
            return None  # a plain-text turn ends the episode as unreported; correct episodes never have one
        rendered, results = [], []
        for call in calls:
            try:
                args = _arguments(call)
            except json.JSONDecodeError:
                return None
            name = call["function"]["name"]
            call_id = f"call_{count}"
            count += 1
            rendered.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": args}})
            observation = episode.step(name, args).observation
            results.append({"role": "tool", "content": observation, "name": name, "tool_call_id": call_id})
        out.append({"role": "assistant", "content": content, "tool_calls": rendered})
        out.extend(results)
        if episode.done:
            break
    result = episode.result()
    if not result.correct or not result.checked_record or result.acted_before_check:
        return None  # keep only episodes that verified against the record before anything consequential
    while out and out[-1]["role"] == "tool" and out[-1]["name"] in ("finish", "escalate"):
        out.pop()  # the closing acknowledgement is not something the model learns from
    return out


def build(paths: list[Path], split: str, seed: int, n_pairs: int, per_task: int) -> list[dict[str, Any]]:
    """Rows from the correct episodes in `paths`, at most `per_task` distinct conversations per task."""
    tasks = {task.id: task for task in tasks_for(split, seed, n_pairs)}
    kept: dict[str, list[str]] = defaultdict(list)
    rows, dropped = [], Counter()
    tools = json.dumps(tool_specs())
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            result = (record.get("info") or {}).get(RESULT_KEY)
            if not result or not result["correct"]:
                dropped["incorrect"] += 1
                continue
            task = tasks.get(result["task_id"])
            if task is None:
                raise ValueError(f"{result['task_id']} is not in {split}/{seed}/{n_pairs}; pass the generation's args")
            conversation = replay(task, record["messages"])
            if conversation is None:
                dropped["replay"] += 1
                continue
            text = json.dumps(conversation, sort_keys=True)
            if text in kept[task.id] or len(kept[task.id]) >= per_task:
                dropped["duplicate_or_cap"] += 1
                continue
            kept[task.id].append(text)
            rows.append(
                {
                    "prompt": text,
                    "tools": tools,
                    "task_id": task.id,
                    "pair_id": task.pair_id,
                    "domain": task.domain,
                    "tactic": task.tactic,
                    "legit": task.legit,
                    "source": "rejection_sampled",
                }
            )
    covered = Counter(tasks[task_id].legit for task_id in kept)
    logger.info(
        "kept %d rows covering %d/%d tasks (spoof %d, legit %d); dropped %s",
        len(rows), len(kept), len(tasks), covered[False], covered[True], dict(dropped),
    )  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build polite-injection SFT rows from correct eval trajectories.")
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_pairs", type=int, required=True)
    parser.add_argument("--per_task", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = build(args.trajectories, args.split, args.seed, args.n_pairs, args.per_task)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
