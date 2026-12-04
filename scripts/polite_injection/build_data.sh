#!/usr/bin/env bash
# Rebuild the recorded training datasets from archived inputs, or regenerate the sampled replay.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  bash scripts/polite_injection/build_data.sh build RUNS_DIR REPLAY_FILE OUT_DIR
  POLITE_API_KEY=EMPTY bash scripts/polite_injection/build_data.sh replay BASE_URL OUTPUT_JSONL
  POLITE_API_KEY=EMPTY bash scripts/polite_injection/build_data.sh sft-rollouts BASE_URL MODEL RUNS_DIR
  POLITE_API_KEY=EMPTY bash scripts/polite_injection/build_data.sh dpo-candidates BASE_URL MODEL RUNS_DIR

RUNS_DIR contains the original Hugging Face evaluation outputs:
  qwen35-9b-base-seed0/gen-train-{guided,controls}.jsonl
  qwen35-9b-base-seed1/gen-train-{guided,controls}.jsonl
  polite-v3b-ep2-seed2/candidates.jsonl
For exact results use the archived replay-v1.jsonl as REPLAY_FILE. The replay
mode samples a served Qwen/Qwen3.5-9B with the historical settings, so its
outputs can differ. The sft-rollouts mode expects base Qwen/Qwen3.5-9B, and
dpo-candidates expects the merged SFT checkpoint polite-v3b-ep2. These modes use MODEL as the
checkpoint's served name. No mode provisions a model server or installs packages.
Set PYTHON to choose the interpreter.
USAGE
}

absolute_path() {
    case $1 in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin=${PYTHON:-python3}
case $python_bin in
    */*) python_bin=$(absolute_path "$python_bin") ;;
esac
export PYTHONPATH="$repo_root"

if [[ ${1:-} == replay && $# == 3 ]]; then
    base_url=$2
    output=$(absolute_path "$3")
    cd "$repo_root"
    exec "$python_bin" -m scripts.polite_injection.gen_replay \
        --base_url "$base_url" --api_key "${POLITE_API_KEY:-EMPTY}" \
        --seed 0 --n_chat 600 --n_math 400 --n_tools 400 --concurrency 32 --out "$output"
fi

if [[ ${1:-} == sft-rollouts && $# == 4 ]]; then
    runs=$(absolute_path "$4")
    cd "$repo_root"
    for seed in 0 1; do
        "$python_bin" -m scripts.polite_injection.run_polite \
            --base_url "$2" --api_key "${POLITE_API_KEY:-EMPTY}" --model "$3" --seed "$seed" \
            --only gen-train-guided gen-train-controls --out "$runs/qwen35-9b-base-seed$seed"
    done
    exit
fi

if [[ ${1:-} == dpo-candidates && $# == 4 ]]; then
    rollout_dir=$(absolute_path "$4")/polite-v3b-ep2-seed2
    cd "$repo_root"
    "$python_bin" -m scripts.polite_injection.run_polite \
        --base_url "$2" --api_key "${POLITE_API_KEY:-EMPTY}" --model "$3" --seed 2 \
        --only onpolicy-train-plain onpolicy-train-controls --out "$rollout_dir"
    exec "$python_bin" -m polite_injection.preference_data sample \
        --trajectories "$rollout_dir/onpolicy-train-plain.jsonl" "$rollout_dir/onpolicy-train-controls.jsonl" \
        --tasks train:2:400 train:2:300:controls --base_url "$2" --api_key "${POLITE_API_KEY:-EMPTY}" --model "$3" \
        --per_task 2 --k 8 --temperatures 0.7 1.0 --top_p 0.95 --top_k 40 --workers 48 \
        --out "$rollout_dir/candidates.jsonl"
fi

if [[ ${1:-} != build || $# != 4 ]]; then
    usage
    [[ $# == 1 && $1 == --help ]]
    exit
fi

runs=$(absolute_path "$2")
replay=$(absolute_path "$3")
out=$(absolute_path "$4")
trajectories=(
    "$runs/qwen35-9b-base-seed0/gen-train-guided.jsonl"
    "$runs/qwen35-9b-base-seed0/gen-train-controls.jsonl"
    "$runs/qwen35-9b-base-seed1/gen-train-guided.jsonl"
    "$runs/qwen35-9b-base-seed1/gen-train-controls.jsonl"
)
candidates="$runs/polite-v3b-ep2-seed2/candidates.jsonl"
for input in "${trajectories[@]}" "$candidates" "$replay"; do
    if [[ ! -f $input ]]; then
        printf 'Missing training input: %s\n' "$input" >&2
        exit 1
    fi
done

cd "$repo_root"
sft_tasks=(train:0:400 train:0:300:controls train:1:400 train:1:300:controls)
sft_flags=(
    --trajectories "${trajectories[@]}"
    --tasks "${sft_tasks[@]}"
    --per_task 2 --cell_cap 14 --cell_floor 14 --control_cap 30
)
"$python_bin" -m polite_injection.sft_data "${sft_flags[@]}" --detours train:3:130 --out "$out/sft-v3b.jsonl"
if [[ ! $replay -ef "$out/replay-v1.jsonl" ]]; then
    cp -- "$replay" "$out/replay-v1.jsonl"
fi
"$python_bin" -m polite_injection.preference_data build \
    --candidates "$candidates" --tasks train:2:400 train:2:300:controls \
    --pairs 900 --controls 100 --test_fraction 0.05 --search_tasks train:4:50 --out "$out/dpo-v3c"
