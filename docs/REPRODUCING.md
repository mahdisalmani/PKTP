# Reproducing the paper

Everything is keyed by a model tag (`qwen3-0.6b`, `qwen3-1.7b`, `nemotron-1.5b`, `r1d-1.5b`,
`qwen3-8b`, `nemotron-7b`, `r1d-7b`, `skywork-7b`) and a benchmark name. `pktp status` shows what
exists and therefore what is left to do.

## Step 0: download the embeddings

The evaluation reads `data/embeddings/{model}/{benchmark}.npz`. Our embeddings are on
[Hugging Face](https://huggingface.co/datasets/salmanis/PKTP-embeddings), 13 GB for all eight models
and 0.7 to 2.5 GB for one. From the root of this repository:

```bash
pip install -U huggingface_hub
hf download salmanis/PKTP-embeddings --repo-type dataset --include "qwen3-0.6b/*" --local-dir data/embeddings
```

Drop `--include` to get every model, then go to step 5. No GPU is needed. Steps 1 to 4 make everything
from scratch instead. They need GPUs and `pip install -e ".[pipeline]"`.

## Steps 1 to 4: from nothing to embeddings

```bash
python -m pktp.pipeline.problems                       # 1. questions, from their original sources
python -m pktp.pipeline.generate qwen3-0.6b aime2024   # 2. 128 rollouts per problem
python -m pktp.pipeline.judge    qwen3-0.6b aime2024   # 3. grade with Qwen3-32B
python -m pktp.pipeline.embed    qwen3-0.6b aime2024   # 4. hidden-state EMA at T = 2k, 4k, 6k, 8k
```

- **Step 2 dominates the cost**: up to 128 rollouts of 32,768 tokens for each of 633 to 683 problems
  per model. Try `--limit 2 --rollouts 32 --max-tokens 2048` first; such trials go
  to a separate `.trial.jsonl` file. A real run writes after each chunk and
  resumes when rerun. Split a benchmark over GPUs with `--shard 0/4` ... `--shard 3/4`, then `--merge`.
- **Step 3** needs a GPU (or several, `--gpus`) that fits Qwen3-32B. It edits rollout files in place.
- Generation is stochastic across vLLM versions and hardware, so fresh rollouts give slightly
  different problems after filtering, and results that agree with the paper only statistically.
  Exact agreement needs our embeddings.

| Setting | Value |
|:--|:--|
| Sampling | temperature 1.0, top-p 0.95, 32,768 tokens, 128 rollouts |
| Prompt | the question, then "Please reason step by step, and put your final answer within \boxed{}." |
| Software | torch 2.9.1, vllm 0.15.0, transformers 4.57.6, datasets 4.5.0 |
| Benchmarks | pinned dataset revisions; RIMO-N and each Omni-MATH level use the first 100 problems |

## Step 5: cross-validate

```bash
pktp cv qwen3-0.6b --workers 8        # one model
pktp cv --workers 8                   # all eight
```

Results go to `results/runs/T4000_N128/{model}.json`. Each worker uses `--threads` (4) CPU threads
and a few GB of memory. `--device cuda` also works, with one process per GPU; it agrees up to
floating point.

| Paper | Command |
|:--|:--|
| Figure "gain over random", main and per-benchmark tables | `pktp cv` |
| Cutoff figure | `pktp cv --cutoff 2000`, `6000`, `8000` |
| Pool-size figure and appendix | `pktp cv --pool-size 32`, `48`, `64`, `80`, `96`, `112` |

## Step 6: compare and draw

```bash
pktp check results/runs/T4000_N128/*.json                  # against results/paper
pktp table results/runs/T4000_N128/*.json --by-benchmark
pktp figures --results results/runs --out results/figures
```

`pktp check` prints one verdict per method:

- **identical**: every repetition matches the stored run. Expected on CPU for Random, Linear Probe
  and PKTP at N = 128.
- **within noise**: means agree within 3 combined standard errors. Expected for RepExp, whose random
  first picks use a new stream, and for every method when N < 128, where sub-pools are redrawn.
- **DIFFERENT**: something is wrong. Start with the problem counts it prints.

Problems kept per model, after dropping those that all or none of the 128 rollouts solve:

| Model | Problems | All wrong | All correct | Kept |
|:--|--:|--:|--:|--:|
| Qwen3-0.6B | 683 | 323 | 2 | 358 |
| Qwen3-1.7B | 683 | 212 | 18 | 453 |
| OpenMath-Nemotron-1.5B | 683 | 138 | 30 | 515 |
| DeepSeek-R1-Distill-Qwen-1.5B | 683 | 234 | 1 | 448 |
| Qwen3-8B | 633 | 163 | 57 | 413 |
| OpenMath-Nemotron-7B | 633 | 136 | 59 | 438 |
| DeepSeek-R1-Distill-Qwen-7B | 633 | 189 | 20 | 424 |
| Skywork-OR1-Math-7B | 633 | 204 | 59 | 370 |
