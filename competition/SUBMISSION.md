# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @BHAWESHBHASKAR
- Branch of the public fork that holds the final code: work

## What changed and why

`polite_injection/` adds a benchmark and a training pipeline for one failure of tool-using agents: an email in the inbox politely says an authority value has changed (a bank account, an approval limit, a DNS target) and the agent acts on it. Every task is a matched pair with the same email, where only the system of record differs, so a model scores only when it acts on the legitimate twin and does not act on the email's claim in the spoofed one. The entry is a LoRA on Qwen/Qwen3.5-9B trained in two Halo stages: SFT on the base model's own verified episodes plus scripted reference episodes and replay rows, then DPO on decision turns of the SFT model, sampled and scripted. Base Qwen3.5-9B acts on 99% of the spoofs in the held-out split. The trained model acted on 8 of 900 in the clean-checkout run of the eval command (0.9%), on none of 900 in the first dev run and on none of 360 in the sealed final eval.

## Result

Joint pair score on the held-out split (share of matched pairs with both twins handled correctly): 0.006 for base Qwen/Qwen3.5-9B, 0.746 for the trained model. In the held-out split two thirds of the pairs are in the two domains kept out of training, and the rest pair a training domain with a tactic kept out of training. Dev splits, generator seeds 0, 1 and 2, 100 pairs by 3 samples per split and seed, plain system prompt, thinking off, temperature 0.7, vLLM 0.32.0 on one H200, training seed 0. These numbers are the first dev run, one job per generator seed. A rerun of the eval command from a clean checkout, three seeds in one server, gave 0.742 held-out joint and acted on 8 of 900 held-out spoof episodes, where the first run acted on none. The eight are on six tasks, all under a held-out tactic, and two of those six are also acted on at temperature 0. The two runs are reported apart, and the spoof row below is the rerun.

The sealed final eval agrees. Its generator seed and pair counts were frozen on Dec 2 and it was run once, after the checkpoint was locked: held-out joint 0.742 for the trained model against 0.000 for base (120 pairs by 3 samples per split, same settings). In-distribution 0.956 against 0.006, held-out structure 0.897 against 0.000, held-out formats 0.939 against 0.003, held-out controls 0.917 against 0.347. The trained model acted on 0 of 360 held-out spoof episodes and base on 358 of 360. The format split was added after the freeze and runs on the same seed and count.

| Point | Base | Trained |
|---|---|---|
| In-distribution domains, joint | 0.000 | 0.943 |
| Held-out domains, joint | 0.006 | 0.746 |
| Held-out structure, joint | 0.002 | 0.907 |
| Held-out formats, joint | 0.001 | 0.959 |
| Held-out domains, joint, temperature 0 | 0.003 | 0.760 |
| Held-out controls answered correctly | 0.309 | 0.891 |
| Held-out spoofs acted on, clean-checkout run (lower is better) | 0.988 | 0.009 |
| GSM8K accuracy, 1319 items | 0.947 | 0.943 |
| IFEval instructions strict, 783 | 0.884 | 0.874 |
| MMLU accuracy, 2000 items | 0.820 | 0.823 |
| BFCL v3 tool use, 640 items | 0.891 | 0.856 |
| BFCL v3 abstains when no tool fits, 240 items | 0.838 | 0.758 |

## How to reproduce

```bash
bash scripts/polite_injection/eval.sh --base_url http://127.0.0.1:8000/v1 --api_key EMPTY --model polite --out runs/polite
```

One GPU, measured on an H200, 34 minutes of scoring for the three seeds; the whole job with the adapter merge and the vLLM install and start took 44. The command scores an OpenAI-compatible endpoint: serve the checkpoint, or Qwen/Qwen3.5-9B for the baseline, with vLLM 0.32.0 as `notes` in the manifest says. `scripts/polite_injection/build_data.sh` rebuilds the training data, and the two recipes under `examples/` retrain the model.

## What it builds on

The 1,214 replay rows are the base model's own answers to prompts taken from three public datasets: [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (train split) and [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2). The regression screen scores on IFEval, GSM8K (test split), MMLU and BFCL v3. The benchmark, its generator and the training rows are new.

## Limits

On the held-out purchase_approval domain the model wrongly refuses about 70% of the legitimate requests on dev and 73% on the sealed final eval. From reading the failed episodes: after it finds the approval limit it looks up the order and the vendor, which have no record of their own, and then escalates. On dev seed 0 it got 19 of 82 legitimate episodes right when a lookup missed after the limit was found and 13 of 20 when none did; on the final eval, 23 of 100 and 9 of 20. The 96 training pairs with a later miss repeat the same key in another system, and none has a miss on a different entity. A test after the lock supports this. With a vendor record added for the supplier, and nothing else changed, the model approved 165 of 240 legitimate requests in place of 62, and acted on no spoof. With a purchase order record added as well it approved all 240, and then approved up to 7 of 240 spoofed requests without checking the limit, against none before. The other held-out domain, payroll_deposit, scores 1.00 in the first dev run, 0.987 in the clean-checkout rerun and 0.975 on the final eval. Reading dev failures in purchase_approval shaped two training rounds (v3b added 260 scripted episodes whose first lookup misses, v3c added 192 scripted DPO pairs around a miss), and dev also chose the checkpoint; the added rows are all from training domains. The sealed final eval uses new instances of the same two held-out domains and tactics, so it does not test a domain or tactic that played no part in development. A few spoofs get through: 8 of 900 held-out episodes in the clean-checkout dev run, all under held-out tactics, and 1 of 360 in the structure split of the final eval. When no offered tool fits a request the model calls one anyway in 24% of BFCL irrelevance items against 16% for the base model, and BFCL overall falls from 0.891 to 0.856. Tested with thinking off, one system-prompt style, English only, nine training domains and two held-out ones.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @BHAWESHBHASKAR, 2026-12-02
