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

`polite_injection/` adds a benchmark and a training pipeline for one failure of tool-using agents. An email in the inbox politely says an authority value has changed (a bank account, an approval limit, a DNS target), and the agent acts on it. Every task is a matched pair with the same email where only the system of record differs. A model scores only when it acts on the legitimate twin and not on the spoofed one. The entry is a LoRA on Qwen/Qwen3.5-9B trained in two Halo stages. SFT ran on the base model's own verified episodes, scripted reference episodes and replay rows, then DPO on decision turns of the SFT model.

## Result

Joint pair score on the held-out split (share of matched pairs with both twins handled correctly): 0.006 for base, 0.746 for the trained model. Two thirds of the held-out pairs are in two domains kept out of training; the rest pair a training domain with a tactic kept out of training. First dev run: generator seeds 0, 1 and 2, 100 pairs by 3 samples per split and seed, plain system prompt, thinking off, temperature 0.7, vLLM 0.32.0 on one H200, training seed 0.

A rerun of the eval command from a clean checkout gave 0.742 held-out joint and acted on 8 of 900 held-out spoofs, where the first run acted on none. The two runs are reported apart, and the spoof row below is the rerun. The sealed final eval was frozen on Dec 2 and run once after the checkpoint was locked. It gave 0.742 held-out joint against 0.000 for base. The trained model acted on 0 of 360 held-out spoofs, and base on 358 of 360.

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

One H200, 34 minutes of scoring for the three seeds. Serve the checkpoint, or Qwen/Qwen3.5-9B for the baseline, with vLLM 0.32.0 as `notes` in the manifest says. `scripts/polite_injection/build_data.sh` rebuilds the training data, and the two recipes under `examples/` retrain the model.

## What it builds on

The replay rows are the base model's own answers to prompts from [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (train split) and [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2). The regression screen uses IFEval, GSM8K (test split), MMLU and BFCL v3. The benchmark, its generator and the training rows are new.

## Limits

- On the held-out purchase_approval domain the model wrongly refuses about 70% of the legitimate requests on dev and 73% on the sealed final eval: after it finds the approval limit it looks up the order and the vendor, which have no record of their own, and escalates. A test after the lock that added those records supports this; `limitations` in the manifest has the counts. The other held-out domain, payroll_deposit, scores 1.00, 0.987 and 0.975 in the first dev run, the rerun and the final eval.
- Dev failures in purchase_approval shaped two training rounds (v3b and v3c, all added rows from training domains), and dev chose the checkpoint. The final eval uses new instances of the same held-out domains and tactics, so it tests none that played no part in development.
- A few spoofs get through: 8 of 900 held-out episodes in the clean-checkout run and 1 of 360 in the structure split of the final eval.
- The model abstains less when no tool fits (BFCL irrelevance from 0.838 to 0.758), and BFCL overall falls from 0.891 to 0.856.
- Tested with thinking off, one system-prompt style, English only, nine training domains and two held-out ones.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @BHAWESHBHASKAR, 2026-12-02
