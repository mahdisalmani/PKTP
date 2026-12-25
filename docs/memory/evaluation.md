# Evaluation

- **Never average over models.** Random pass@1 ranges from 24% to 47%, so a cross-model mean hides
  where an effect lives. The cutoff T defines a different representation; do not average over it.
- **Two valid summaries per model**: pooled over problems (the paper's main table), and per benchmark.
- **The standard error is over repetitions.** Each repetition scores every problem once. Folds
  partition one repetition and are not replicates.
- **Drop all-wrong and all-correct pools before splitting.** Every policy ties on them, so they only
  dilute differences. Report how many were dropped.
- **Judge a probe within problems.** AUC pooled over problems mostly measures how hard each problem is.
- **The two tiers use different benchmarks**, so small and large models are not comparable.
