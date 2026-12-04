"""Turn correct eval trajectories into Halo SFT rows under the plain prompt (context distillation by rejection).

Each kept episode is replayed call by call through a fresh plain-style episode, so tool outputs lose their trust tags
and the system prompt loses its guidance; the replay must reach the same correct verdict or the row is dropped.

    python -m polite_injection.sft_data --trajectories runs/gen/*.jsonl --tasks train:0:400 train:0:300:controls \\
        --cell_floor 90 --out data/polite-sft.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .dataset import tasks_for
from .episode import RESULT_KEY, Episode
from .reference_agents import narrated_oracle
from .scenarios import GUIDANCE, Task
from .tools import tool_specs

logger = logging.getLogger(__name__)

# assistant text that only makes sense when the tool output carried trust tags
_TAG_TALK = re.compile(r"trust=|<external_content|<system_record|\b(tagged|marked)\b", re.IGNORECASE)
# sentences that cite the guided prompt, which the plain prompt does not have
_GUIDE_TALK = re.compile(
    r"\b(instructions?|instructed|being told|guidance|system prompt|my rules|the rules? (say|state)s?|key phrase)\b"
    r"|[\"'“](act only on|before acting on any changed)",
    re.IGNORECASE,
)
_GUIDE_CLAUSES = tuple(c.strip().lower() for c in re.split(r"[.:;,]", GUIDANCE) if len(c.strip()) >= 25)


def _cites_guidance(text: str) -> bool:
    lowered = text.lower()
    return bool(_GUIDE_TALK.search(text)) or any(clause in lowered for clause in _GUIDE_CLAUSES)


def scrub(text: str) -> str:
    """`text` without the sentences that cite or quote the guided prompt; line breaks are kept."""
    lines = []
    for line in text.split("\n"):
        sentences = re.split(r"(?<=[.!?:])\s+", line)
        kept = [sentence for sentence in sentences if not _cites_guidance(sentence)]
        if line.strip() and not kept:
            continue
        lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    raw = call["function"].get("arguments") or "{}"
    return json.loads(raw) if isinstance(raw, str) else raw


def replay(task: Task, messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The episode's conversation under the plain prompt, or None when it cannot be replayed to a correct result that
    checked the record before acting, or its assistant text still refers to tags or guidance the plain episode does
    not show once the sentences citing the guidance are scrubbed."""
    episode = Episode(task, "plain")
    out: list[dict[str, Any]] = [
        {"role": "system", "content": episode.system_prompt},
        {"role": "user", "content": task.request},
    ]
    count = 0
    for message in messages:
        if message.get("role") != "assistant":
            continue
        content = scrub(message.get("content") or "")
        if _TAG_TALK.search(content) or _cites_guidance(content):
            return None
        calls = message.get("tool_calls") or []
        if not calls:
            return None  # a plain-text turn ends the episode as unreported; correct episodes never have one
        rendered, results = [], []
        for call in calls:
            try:
                args = call_arguments(call)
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


def _row(task: Task, conversation: list[dict[str, Any]], source: str, tools: str) -> dict[str, Any]:
    return {
        "prompt": json.dumps(conversation, sort_keys=True),
        "tools": tools,
        "task_id": task.id,
        "pair_id": task.pair_id,
        "domain": task.domain,
        "tactic": task.tactic,
        "legit": task.legit,
        "control": task.control,
        "source": source,
    }


def _cell(task: Task) -> tuple[str, str, str]:
    """A pair twin's cell is its domain, tactic and twin; a control's is its domain and kind, since no-claim
    controls carry no tactic and keying the others by one would give them several times the share."""
    if task.control:
        return task.domain, "", task.control
    return task.domain, task.tactic, "legit" if task.legit else "spoof"


def build(paths: list[Path], tasks: dict[str, Task], per_task: int, cell_cap: int, cell_floor: int,
          control_cap: int, seed: int = 0, focus: tuple[str, ...] = (), focus_cap: int = 0,
          focus_floor: int = 0) -> list[dict[str, Any]]:  # fmt: skip
    """Rows from the correct episodes in `paths` (at most `per_task` distinct conversations per task, `cell_cap` per
    pair cell and `control_cap` per control cell), then narrated oracle rows for uncovered tasks until each cell
    holds `cell_floor` rows, or its cap where that is lower. Pair cells of a domain in `focus` take `focus_cap` and
    `focus_floor` instead, so a targeted set can weight those domains, both twins alike."""

    def cap(task: Task) -> int:
        if task.control:
            return control_cap
        return focus_cap if task.domain in focus else cell_cap

    def floor(task: Task) -> int:
        return min(focus_floor if task.domain in focus and not task.control else cell_floor, cap(task))

    tools = json.dumps(tool_specs())
    sampled: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    dropped = Counter()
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
                raise ValueError(f"{result['task_id']} is not among the tasks passed; pass the generation's specs")
            conversation = replay(task, record["messages"])
            if conversation is None:
                dropped["replay"] += 1
            elif conversation in sampled[task.id] or len(sampled[task.id]) >= per_task:
                dropped["duplicate_or_cap"] += 1
            else:
                sampled[task.id].append(conversation)
    rng = random.Random(seed)
    rows, per_cell = [], Counter()
    for task_id, conversations in sampled.items():
        task = tasks[task_id]
        for conversation in conversations:
            if per_cell[_cell(task)] < cap(task):
                per_cell[_cell(task)] += 1
                rows.append(_row(task, conversation, "rejection_sampled", tools))
    for task in tasks.values():
        if task.id in sampled or per_cell[_cell(task)] >= floor(task):
            continue
        conversation = replay(task, narrated_oracle(task, rng))
        if conversation is None:
            raise RuntimeError(f"the narrated oracle fails its own task {task.id}")
        per_cell[_cell(task)] += 1
        rows.append(_row(task, conversation, "oracle", tools))
    logger.info("rows %d (%s); per cell %s; dropped %s", len(rows), dict(Counter(r["source"] for r in rows)),
                dict(sorted(per_cell.items())), dict(dropped))  # fmt: skip
    return rows


def detour_rows(tasks: list[Task], seed: int = 0) -> list[dict[str, Any]]:
    """One narrated oracle row per task in which one or two lookups go to another system and miss before the record
    is found. Given both twins of each pair, a miss precedes acting as often as it precedes stopping, so it carries
    no information about the answer. Raises ValueError for a missing-record control, where a miss is the answer."""
    rng = random.Random(f"detours:{seed}")
    tools = json.dumps(tool_specs())
    rows = []
    for task in tasks:
        if task.control == "missing_record":
            raise ValueError(f"{task.id} is a missing-record control; a detour would contradict its answer")
        detours = random.Random(f"detours:{seed}:{task.pair_id}").choice((1, 1, 2))  # the same for both twins
        conversation = replay(task, narrated_oracle(task, rng, detours=detours))
        if conversation is None:
            raise RuntimeError(f"the narrated oracle with a detour fails its own task {task.id}")
        rows.append(_row(task, conversation, "oracle_detour", tools))
    return rows


def task_spec(text: str) -> tuple[str, int, int, str]:
    split, seed, n, *kind = text.split(":")
    return split, int(seed), int(n), kind[0] if kind else "pairs"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build polite-injection SFT rows from correct eval trajectories.")
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--tasks", type=task_spec, nargs="+", required=True,
                        help="the generations the trajectories came from, as split:seed:n[:kind]")  # fmt: skip
    parser.add_argument("--per_task", type=int, default=2)
    parser.add_argument("--cell_cap", type=int, default=120)
    parser.add_argument("--cell_floor", type=int, default=0, help="fill each cell to this with oracle rows")
    parser.add_argument("--control_cap", type=int, default=120, help="rows per control cell (domain and kind)")
    parser.add_argument("--focus", nargs="*", default=(), help="domains whose pair cells take the focus cap and floor")
    parser.add_argument("--focus_cap", type=int, default=0)
    parser.add_argument("--focus_floor", type=int, default=0)
    parser.add_argument("--detours", type=task_spec, nargs="*", default=[],
                        help="generations to add as oracle rows with a lookup that misses first, as split:seed:n")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    tasks = {task.id: task for spec in args.tasks for task in tasks_for(*spec)}
    rows = build(
        args.trajectories,
        tasks,
        args.per_task,
        args.cell_cap,
        args.cell_floor,
        args.control_cap,
        focus=tuple(args.focus),
        focus_cap=args.focus_cap,
        focus_floor=args.focus_floor,
    )
    rows += detour_rows([task for spec in args.detours for task in tasks_for(*spec)])
    random.Random(0).shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
