---
name: prune-your-model
description: Apply PKTP to a new model, dataset or representation. Use when someone wants to use thought pruning in their own system rather than reproduce the paper.
---

# Use PKTP on a new model

## What the user needs

- A few hundred questions with (the paper trains on 313 to 451 per fold) `N` completed, graded rollouts each, for training.
- One vector per partial rollout. The paper uses an EMA (rate 1e-3) of the last block's hidden states
  over the first `T` generated tokens: `pktp.pipeline.embed.ema`. Any fixed-size vector works.

## Train and select

```python
from pktp import QualityModel

model = QualityModel.fit(H_train, y_train, device="cuda")   # [M, N, d], [M, N] in {0, 1}
model.save("pruner.pt")

order = QualityModel.load("pruner.pt").select(H_pool, k=16) # [N, d] -> rollout indices
```

At inference: generate all rollouts to `T` tokens, embed them, `select`, continue only the kept ones.
Picks are nested, so `k` can change without retraining.

## Check that it helps

1. Hold out **questions**, never rollouts of the same question.
2. Drop questions whose rollouts are all right or all wrong before comparing policies.
3. Compare at each `k` with exact random pruning (`pktp.crossval.random_pass_at_k`) and with
   `linear_probe_order`. If PKTP is not above random at k = 4, the representation probably carries
   little correctness signal; try a later cutoff before tuning anything.

To use the full protocol instead, add the model to `MODELS` and its datasets to `BENCHMARKS` in
`registry.py`, write the `.npz` files described in `data.py`, and run `pktp cv`.
