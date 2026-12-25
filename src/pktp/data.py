"""Loading rollout pools.

One file per (model, benchmark), written by `pktp.pipeline.embed`:

    data/embeddings/{model}/{benchmark}.npz
        problem_id   [R]      one row per rollout
        rollout_idx  [R]
        correct      [R]      0 / 1, from the judge
        T2000 ...    [R, d]   float16 EMA representation of the first T generated tokens
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pktp.registry import ROLLOUTS, benchmarks_for


@dataclass
class Pools:
    H: np.ndarray            # [M, N, d] float32
    y: np.ndarray            # [M, N]    float32 in {0, 1}
    dataset: np.ndarray      # [M] benchmark of each problem
    problem_id: np.ndarray   # [M]
    all_wrong: int           # problems dropped because no rollout is correct
    all_correct: int         # problems dropped because every rollout is correct


def load_pools(tag: str, cutoff: int = 4000, root="data/embeddings") -> Pools:
    """All pools of one model. A missing benchmark raises rather than shrinking the evaluation.

    Problems whose rollouts are all wrong or all correct are dropped, as in the paper: every
    pruning policy scores the same on them.
    """
    H, y, dataset, problem_id = [], [], [], []
    for benchmark in benchmarks_for(tag):
        path = Path(root) / tag / f"{benchmark}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. See docs/REPRODUCING.md, step 0.")
        with np.load(path) as stored:
            ids, correct = stored["problem_id"].astype(str), stored["correct"]
            features = stored[f"T{cutoff}"]
        for problem in dict.fromkeys(ids.tolist()):
            rows = np.flatnonzero(ids == problem)
            if len(rows) != ROLLOUTS:
                raise ValueError(f"{path}: {problem} has {len(rows)} rollouts, not {ROLLOUTS}")
            H.append(features[rows].astype(np.float32))
            y.append(correct[rows].astype(np.float32))
            dataset.append(benchmark)
            problem_id.append(problem)
    y = np.stack(y)
    wins = y.sum(1)
    keep = (wins > 0) & (wins < ROLLOUTS)
    return Pools(np.stack([h for h, k in zip(H, keep) if k]), y[keep],
                 np.array(dataset)[keep], np.array(problem_id)[keep],
                 int((wins == 0).sum()), int((wins == ROLLOUTS).sum()))
