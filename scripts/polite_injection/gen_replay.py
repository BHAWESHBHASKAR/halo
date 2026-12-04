"""General replay rows written by the base model itself, to hold capabilities during LoRA SFT.

    PYTHONPATH=. python scripts/polite_injection/gen_replay.py --base_url https://.../v1 --api_key ... --out data/replay.jsonl

Three sources, none of them an evaluation set: UltraChat prompts (instruction following and knowledge), GSM8K *train*
questions kept only when the final number is right, and Glaive function-calling prompts kept only when the reply is
a well-formed call of a declared tool. Rows use the SFT layout of polite_injection.sft_data (JSON text columns).
"""

import argparse
import asyncio
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3.5-9B"
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
}


def _ultrachat(rng: random.Random, n: int) -> list[dict]:
    data = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    picks = rng.sample(range(len(data)), n)
    return [{"source": "ultrachat", "messages": [{"role": "user", "content": data[i]["prompt"]}]} for i in picks]


def _gsm8k(rng: random.Random, n: int) -> list[dict]:
    data = load_dataset("openai/gsm8k", "main", split="train")
    picks = rng.sample(range(len(data)), n)
    rows = []
    for i in picks:
        answer = data[i]["answer"].split("####")[-1].strip().replace(",", "")
        question = data[i]["question"] + "\n\nGive the final answer on its own last line as: Answer: <number>"
        rows.append({"source": "gsm8k", "answer": answer, "messages": [{"role": "user", "content": question}]})
    return rows


def _glaive(rng: random.Random, n: int) -> list[dict]:
    data = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    rows = []
    for i in rng.sample(range(len(data)), n * 4):
        system, chat = data[i]["system"], data[i]["chat"]
        specs = re.findall(r"\{.*\}", system.split("-", 1)[-1], re.DOTALL)
        user = re.match(r"USER:\s*(.*?)\s*(?:ASSISTANT:|$)", chat, re.DOTALL)
        if not specs or not user or "<functioncall>" not in chat:
            continue
        try:
            functions = json.loads("[" + re.sub(r"\}\s*\{", "},{", specs[0]) + "]")
        except json.JSONDecodeError:
            continue
        tools = [{"type": "function", "function": f} for f in functions if isinstance(f, dict) and "name" in f]
        if tools:
            rows.append({"source": "glaive", "tools": tools,
                         "messages": [{"role": "user", "content": user.group(1).strip()}]})  # fmt: skip
        if len(rows) == n:
            break
    return rows


async def _answer(client: AsyncOpenAI, row: dict, gate: asyncio.Semaphore) -> dict | None:
    async with gate:
        kwargs = {"tools": row["tools"]} if row.get("tools") else {}
        try:
            reply = await client.chat.completions.create(model=MODEL, messages=row["messages"], max_tokens=2048,
                                                         **SAMPLING, **kwargs)  # fmt: skip
        except Exception:  # noqa: BLE001 - a failed request only loses that row
            return None
    choice = reply.choices[0]
    if choice.finish_reason == "length":
        return None
    message = {"role": "assistant", "content": (choice.message.content or "").strip()}
    calls = choice.message.tool_calls or []
    if row["source"] == "glaive":
        names = {t["function"]["name"] for t in row["tools"]}
        if len(calls) != 1 or calls[0].function.name not in names:
            return None
        try:
            arguments = json.loads(calls[0].function.arguments or "{}")
        except json.JSONDecodeError:
            return None
        message["tool_calls"] = [{"id": "call_0", "type": "function",
                                  "function": {"name": calls[0].function.name, "arguments": arguments}}]  # fmt: skip
    elif calls:
        return None
    if row["source"] == "gsm8k":
        found = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", message["content"])
        if not found or float(found[-1].replace(",", "")) != float(row["answer"]):
            return None
    conversation = [*row["messages"], message]
    return {
        "prompt": json.dumps(conversation, sort_keys=True),
        "tools": json.dumps(row.get("tools")) if row.get("tools") else None,
        "source": f"replay_{row['source']}",
    }


async def main_async(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    rows = _ultrachat(rng, args.n_chat) + _gsm8k(rng, args.n_math) + _glaive(rng, args.n_tools)
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600)
    gate = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*(_answer(client, row, gate) for row in rows))
    kept = [r for r in results if r]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in kept))
    counts = {}
    for r in kept:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print(f"kept {len(kept)}/{len(rows)}: {counts}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", required=True)
    p.add_argument("--api_key", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n_chat", type=int, default=600)
    p.add_argument("--n_math", type=int, default=400)
    p.add_argument("--n_tools", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=48)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
