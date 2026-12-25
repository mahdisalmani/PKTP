# Instructions for coding agents

PKTP decides which `k` of `N` partial reasoning rollouts to finish, by maximizing pass@k under a
latent Gaussian model. Paper: https://arxiv.org/abs/2610.31667. Notation in code follows the paper
(`q`, `h`, `c`, `kappa`, `Sigma`); reuse it instead of inventing symbols.

## Start here

1. `pip install -e ".[dev]"`, then `pytest -q`. No data or GPU needed.
2. `pktp status` shows which pipeline outputs exist, so which step is next.
3. Pick the skill for the task, in `.claude/skills/` (also linked at `.agents/skills/`):

| Task | Skill |
|:--|:--|
| Reproduce tables or figures from embeddings | `reproduce-paper` |
| Generate rollouts, judge, embed (GPUs) | `run-pipeline` |
| Apply PKTP to another model or dataset | `prune-your-model` |
| Add a baseline or an ablation | `extend-experiments` |

4. Read `docs/memory/MEMORY.md`. It has practical notes on labels, evaluation and generation.

## Rules that protect the results

- **Never edit `results/paper/`.** It is the reference for `pktp check`. New runs go to `results/runs/`.
- **`surrogate="moment"` (the default) produced the paper's tables.** `"taylor"` is an alternative that
  gives different numbers. Do not change the default.
- **Do not change the seeds, fold assignment or default hyperparameters** in `crossval.py` and
  `model.py`. CPU runs match the paper repetition by repetition, and that is the best regression test
  we have.
- **Everything learned is refit inside each fold**, the standardizer included.
- **Never average over models or cutoffs.** Base rates differ by tens of points. Report one table per
  model, as `mean (SE)`, with the SE taken over repetitions, never over folds.
- Report what `pktp check` prints, including failures. If a step was skipped, say so.

## Ask the user first

- Rollout generation or judging beyond a smoke test: it takes many GPU-hours.
- Which GPUs to use on a shared machine. Set `CUDA_VISIBLE_DEVICES` explicitly, and never stop
  processes you did not start.
- Deleting anything in `data/`: rollouts are expensive to recreate.

## Before you commit

```bash
ruff check . && pytest -q
node tests/check_demo.js        # if you touched selection.py or docs/algorithms.js
```

If you touched `surrogate.py`, `selection.py`, `model.py` or `crossval.py` and have the embeddings,
also run `pktp cv qwen3-0.6b --repeats 2 --out /tmp/pktp` and
`pktp check /tmp/pktp/T4000_N128/qwen3-0.6b.json`. Linear Probe and PKTP must say `identical`.
