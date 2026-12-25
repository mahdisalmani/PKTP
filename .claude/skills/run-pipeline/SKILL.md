---
name: run-pipeline
description: Generate rollouts with vLLM, grade them with the LLM judge and extract hidden-state embeddings for PKTP. Use when embeddings are missing, or when asked to regenerate rollouts, rerun the judge or re-extract embeddings.
---

# Run the GPU pipeline

Needs `pip install -e ".[pipeline]"`. Confirm with the user which GPUs to use and that the cost of a
full run is acceptable before anything beyond the smoke test.

## Smoke test (minutes)

```bash
export CUDA_VISIBLE_DEVICES=...              # GPUs the user agreed to
python -m pktp.pipeline.problems aime2024
python -m pktp.pipeline.generate qwen3-0.6b aime2024 --limit 2 --rollouts 32 --max-tokens 2048
```

Read a rollout or two in `data/rollouts/qwen3-0.6b/aime2024.trial.jsonl`. Trials with non-default
sampling always go to that separate file, so they cannot mix with the real rollouts.

## Full run, per model and benchmark

```bash
python -m pktp.pipeline.problems
python -m pktp.pipeline.generate MODEL BENCHMARK     # resumes; or --shard i/n per GPU, then --merge
python -m pktp.pipeline.judge MODEL                  # Qwen3-32B; skips graded files
python -m pktp.pipeline.embed MODEL                  # skips existing files
pktp status
```

## Watch out

- Download each model once before starting parallel jobs. Concurrent first downloads can corrupt the
  Hugging Face cache.
- Killing the driver can leave vLLM engine processes holding the GPU. Check
  `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`, and only stop your own.
- Keep `--chunk` well below the number of rollouts: nothing is written until a chunk ends.
- Keep `TEMPERATURE` at 1.0, the value behind the stored results.
- Check accuracy per benchmark after judging. A benchmark near 0% usually means a prompt or template
  problem, not a weak model.
- `embed` must build the same prompt as `generate`. Both use `prompts.py`; change it only there.
