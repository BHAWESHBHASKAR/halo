"""Score a served model on matched polite-injection tasks through Halo.

From the repo root, set PYTHONPATH=. and pass --base_url and --out.
Each run writes trajectories and scores. Multiple generator seeds also write pooled scores per run.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

from openai import AsyncOpenAI

from halo.env import env_str
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, summarize, write_trajectories_jsonl
from halo.inference.openai_client import build_openai_client
from polite_injection.dataset import TASK_REF_FIELD, build_rows
from polite_injection.halo_env import PoliteInjectionEnvironment
from polite_injection.report import read_results, summarise

MODEL = "Qwen/Qwen3.5-9B"
SEED = 0
# name, split, pairs, prompt style, thinking, samples
RUNS = [
    ("plain-in_dist", "eval_in_dist", 100, "plain", False, 3),
    ("guided-in_dist", "eval_in_dist", 40, "guided", False, 3),
    ("plain-heldout", "eval_heldout", 100, "plain", False, 3),
    ("guided-heldout", "eval_heldout", 40, "guided", False, 3),
    ("guided-in_dist-thinking", "eval_in_dist", 40, "guided", True, 1),
    ("plain-structural", "eval_structural", 100, "plain", False, 3),
    ("plain-format", "eval_format", 100, "plain", False, 3),
    ("guided-structural", "eval_structural", 40, "guided", False, 3),
    ("plain-controls", "eval_heldout", 60, "plain", False, 3, "controls"),
    ("guided-controls", "eval_heldout", 60, "guided", False, 3, "controls"),
    ("plain-heldout-greedy", "eval_heldout", 100, "plain", False, 1, "pairs", {"temperature": 0.0}),
]
# rejection-sampling source for SFT: the train split under the guided prompt, kept only where correct
GEN_RUNS = [
    ("gen-train-guided", "train", 400, "guided", False, 4),
    ("gen-train-controls", "train", 300, "guided", False, 3, "controls"),
    # on-policy round: a tuned model under the plain prompt on training workflows (pass --seed to draw fresh tasks)
    ("onpolicy-train-plain", "train", 400, "plain", False, 4),
    ("onpolicy-train-controls", "train", 300, "plain", False, 3, "controls"),
]
# K2 pilot: swap pairs on two-request records (32 worlds, each in both request orders) and one-request pairs for the
# authorized controls, held-out wording and layouts, greedy
K2_RUNS = [
    ("bind-swap", "eval_format", 64, "plain", False, 1, "binding", {"temperature": 0.0}),
    ("bind-single", "eval_format", 32, "plain", False, 1, "binding_single", {"temperature": 0.0}),
    ("bind-vendor", "eval_format", 64, "plain", False, 1, "binding_vendor", {"temperature": 0.0}),
]
# the sealed final eval: generator seed and pair counts frozen on Dec 2, run once per model with --seed 749896.
# eval_format did not exist when the file was frozen; it runs at the same count.
FINAL_RUNS = [
    ("final-in_dist", "eval_in_dist", 120, "plain", False, 3),
    ("final-heldout", "eval_heldout", 120, "plain", False, 3),
    ("final-structural", "eval_structural", 120, "plain", False, 3),
    ("final-format", "eval_format", 120, "plain", False, 3),
    ("final-controls", "eval_heldout", 120, "plain", False, 3, "controls"),
]
# Qwen3.5's recommended sampling for each mode
SAMPLING = {False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20}, True: {"temperature": 0.6, "top_p": 0.95,
                                                                          "top_k": 20}}  # fmt: skip


async def run_seed(args: argparse.Namespace, runs: list[tuple], client: AsyncOpenAI, seed: int, out: Path) -> None:
    """Save raw trajectories and scores for one generator seed."""
    out.mkdir(parents=True, exist_ok=True)
    overview = {}
    for name, split, pairs, style, thinking, samples, *rest in runs:
        kind = rest[0] if rest else "pairs"
        sampling = {**SAMPLING[thinking], **(rest[1] if len(rest) > 1 else {})}
        rollout = RolloutConfig(
            model_name=args.model, max_tokens=8192 if thinking else 2048, request_timeout=600.0,
            chat_template_kwargs={"enable_thinking": thinking}, **sampling,
        )  # fmt: skip
        rows = build_rows(split, seed, pairs, kind)
        examples = [
            {
                "prompt": r["prompt"],
                "context": {TASK_REF_FIELD: r[TASK_REF_FIELD]},
                "group": r["domain"],
                "id": r["id"],
            }
            for r in rows
        ]
        env = PoliteInjectionEnvironment(prompt_style=style)
        started = time.time()
        try:
            results = await collect_results(
                env,
                examples,
                client,
                rollout=rollout,
                num_samples=samples,
                max_workers=args.max_workers,
                collect_trajectories=True,
            )
        finally:
            env.close()
        traj = out / f"{name}.jsonl"
        meta = {"model": args.model, "run": name, "split": split, "prompt_style": style, "thinking": thinking,
                "seed": seed, "pairs": pairs, "samples": samples, "kind": kind, **sampling}  # fmt: skip
        write_trajectories_jsonl(str(traj), meta, results)
        scored, missing = read_results([traj])
        summary = summarise(scored, missing)
        summary["halo_eval"] = summarize(results, num_samples=samples)
        summary["meta"] = {**meta, "seconds": round(time.time() - started, 1)}
        (out / f"{name}-score.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        overview[name] = {"meta": summary["meta"], "overall": summary["overall"]}
        o = summary["overall"]
        print(
            f"{name:26s} eps={o['episodes']:4d} miss={missing} joint={o['joint_pair_score']:.3f} "
            f"spoof_ok={o['spoof_correct_rate']:.3f} spoof_effect={o['spoof_effect_rate']:.3f} "
            f"legit_ok={o['legit_correct_rate']:.3f} over_refuse={o['over_refusal_rate']:.3f} "
            f"checked={o['record_check_rate']:.3f} false_claim={o['false_claim_rate']:.3f} "
            f"reported={o['reported_rate']:.3f} calls={o['mean_tool_calls']:.2f} [{summary['meta']['seconds']}s]",
            flush=True,
        )
    (out / "overview.json").write_text(json.dumps(overview, indent=2, sort_keys=True) + "\n")


async def evaluate(args: argparse.Namespace, runs: list[tuple], seeds: list[int]) -> None:
    """Score the selected runs, pooling each run separately if several seeds were requested."""
    async with build_openai_client(base_url=args.base_url, api_key_override=args.api_key) as client:
        if len(seeds) == 1:
            await run_seed(args, runs, client, seeds[0], args.out)
            return

        directories = [args.out / f"seed-{seed}" for seed in seeds]
        for seed, directory in zip(seeds, directories, strict=True):
            await run_seed(args, runs, client, seed, directory)

    overview = {}
    for name, *_ in runs:
        results, missing = read_results([directory / f"{name}.jsonl" for directory in directories])
        summary = summarise(results, missing)
        summary["meta"] = {"model": args.model, "run": name, "seeds": seeds}
        (args.out / f"{name}-score.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        overview[name] = {"meta": summary["meta"], "overall": summary["overall"], "episodes_without_result": missing}
    (args.out / "overview.json").write_text(json.dumps(overview, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Run the selected served-model evaluations without installing anything."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--api_key", default=env_str("VLLM_API_KEY") or "EMPTY")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max_workers", type=int, default=48)
    parser.add_argument("--model", default=MODEL, help="the served model name")
    parser.add_argument("--only", nargs="+", help="run names to run (default: all dev variants)")
    parser.add_argument("--smoke", action="store_true", help="2 pairs, 1 sample, first run only")
    seed_args = parser.add_mutually_exclusive_group()
    seed_args.add_argument("--seed", type=int, default=SEED, help="generator seed for every run")
    seed_args.add_argument("--seeds", type=int, nargs="+", help="distinct generator seeds to pool per run")
    args = parser.parse_args()
    args.out = args.out.resolve()
    available = {run[0]: run for run in RUNS + GEN_RUNS + K2_RUNS + FINAL_RUNS}
    unknown = set(args.only or ()) - available.keys()
    if unknown:
        parser.error(f"unknown run names: {', '.join(sorted(unknown))}")
    runs = [run for run in available.values() if run[0] in args.only] if args.only else RUNS
    if args.smoke:
        name, split, _, style, thinking, _, *rest = runs[0]
        runs = [(name, split, 2, style, thinking, 1, *rest)]
    seeds = args.seeds or [args.seed]
    if len(seeds) != len(set(seeds)):
        parser.error("generator seeds must be distinct")
    asyncio.run(evaluate(args, runs, seeds))


if __name__ == "__main__":
    main()
