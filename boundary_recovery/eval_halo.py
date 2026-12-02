"""Halo's environment eval with `boundary_recovery` registered in the process, which `halo run eval-env` cannot do.

Takes the flags of `scripts/environments/inference/eval_env.py`; run inside the Halo image from the checkout root:

    python -m boundary_recovery.eval_halo --env_type boundary_recovery --dataset /data/br/heldout.jsonl \\
        --context_fields task_ref --group_by family --num_examples 0 --num_samples 3 \\
        --base_url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 --save_trajectories
"""

from scripts.environments.inference.eval_env import main

from . import halo_env  # noqa: F401  registers the environment

if __name__ == "__main__":
    main()
