---
name: extend-experiments
description: Add a pruning baseline, an ablation or a new setting to the PKTP evaluation without breaking comparability with the paper. Use when asked to compare against another method or change part of PKTP.
---

# Extend the experiments

A policy is a function from a pool to a pick **order**.

1. Write it in `selection.py`, batched: `[P, N]` scores and/or `[P, N, N]` Gram matrices in, `[P, k]`
   indices out. If its answer for `k` is not a prefix of its answer for `2k`, score each `k` separately.
2. Test it in `tests/test_method.py` against a slow version written from its definition.
3. Add its name to `METHODS` in `registry.py`, and a block for it in `repetition()` in `crossval.py`.
   Fit anything it learns on `h_train` only, and give it its own seed base so that existing methods
   keep their random streams.
4. `pktp check` and the tables read the paper's files, which lack the new method. Skip methods missing
   from a record there; do not add numbers to `results/paper/`.
5. Confirm nothing moved: `pktp cv qwen3-0.6b --repeats 2 --out /tmp/pktp`, then `pktp check`. The
   existing methods must still be `identical`.

## Fair comparisons

- Tune any hyperparameter on training folds only, never on the reported test scores.
- Compare policies within a repetition (paired differences); the folds are shared.
- Repetitions reuse the same problems, so the SE covers split and training noise, not new problems.
- Report every model, including those where the change hurts.
