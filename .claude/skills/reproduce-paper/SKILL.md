---
name: reproduce-paper
description: Reproduce the PKTP paper's tables and figures and check them against the stored runs. Use when asked to reproduce, verify, rerun or regenerate any result, table or figure of the paper, for one model or all of them.
---

# Reproduce the paper

## 1. Decide how much is needed

- **Only the numbers or figures**: they are stored, so no computation is needed.
  `pktp table results/paper/T4000_N128/qwen3-8b.json --by-benchmark`, `pktp figures`.
- **An independent rerun**: needs `data/embeddings/{model}/*.npz`. Run `pktp status`. If the
  "embedded" column is short of 11/11 for the model, download it (0.7 to 2.5 GB per model):
  `hf download salmanis/PKTP-embeddings --repo-type dataset --include "MODEL/*" --local-dir data/embeddings`.
  Regenerating with the `run-pipeline` skill is not needed and takes many GPU-hours.

## 2. Smoke test, then run

```bash
pktp cv qwen3-0.6b --repeats 2 --out /tmp/pktp
pktp check /tmp/pktp/T4000_N128/qwen3-0.6b.json
```

Linear Probe and PKTP should say `identical`. If so, run in the background, since the 7B and 8B models
take much longer than the 0.6B one:

```bash
pktp cv MODEL --workers 8 --threads 4        # about workers x threads CPU cores
```

Choose workers from the free cores (`nproc`, `uptime`) and memory. Finished models are skipped on
rerun; an interrupted model starts over.

| Asked for | Flags |
|:--|:--|
| main and per-benchmark tables, gains figure | none |
| cutoff figure | `--cutoff 2000`, `6000`, `8000` |
| pool-size figure, appendix figures | `--pool-size 32`, `48`, `64`, `80`, `96`, `112` |
| the Taylor surrogate | `--surrogate taylor --out results/taylor` |

## 3. Check and report

```bash
pktp check results/runs/T4000_N128/*.json
```

- `identical` is expected on CPU for Random, Linear Probe and PKTP at N = 128.
- `within noise` is expected for RepExp, for N < 128 and for fewer repetitions.
- `DIFFERENT`: compare the problem counts with the table in `docs/REPRODUCING.md`, then the surrogate
  (must be `moment`), then whether the embeddings are the released ones or regenerated.

Give the user the `pktp table` output and the verdicts. Do not average over models.
