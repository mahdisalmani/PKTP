"""Repeated, benchmark-stratified 8-fold cross-validation (Section 4.1).

One repetition scores every problem exactly once, with a model that never saw it. The
standardizer, the probe and PKTP are all refit on the training problems of each fold.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from math import comb
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from pktp.data import Pools
from pktp.model import cosine_gram, fit_joint, fit_probe
from pktp.registry import KS, METHODS
from pktp.selection import linear_probe_order, pktp_order, repexp_order

# Base seeds of the paper's runs; each repetition / fold offsets them.
FOLD_SEED, PROBE_SEED, JOINT_SEED, DRAW_SEED = 1234, 500, 700, 20000


def random_pass_at_k(num_correct: int, n: int, k: int) -> float:
    """Exact pass@k of k rollouts drawn without replacement: 1 - C(n - c, k) / C(n, k)."""
    return 1.0 - comb(n - num_correct, k) / comb(n, k)


def assign_folds(dataset: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Shuffle each benchmark, then deal its problems round-robin over the folds."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(dataset), dtype=int)
    for name in sorted(set(dataset)):
        members = np.flatnonzero(dataset == name)
        rng.shuffle(members)
        fold[members] = np.arange(len(members)) % folds
    return fold


def hits(y: torch.Tensor, order: torch.Tensor) -> np.ndarray:
    """[P, len(KS)]: 1 where one of the first k picks is correct."""
    best = y.gather(-1, order).cummax(-1).values
    return best[..., [k - 1 for k in KS]].double().cpu().numpy()


def repetition(pools: Pools, rep: int, *, folds=8, pool_size=None, draws=16,
               surrogate="moment", device="cpu", methods=tuple(METHODS)) -> dict:
    """One full pass over the problems. Returns {method: [M, len(KS)] pass@k per problem}.

    Depends only on `rep` and the arguments, so repetitions can run in any order or in parallel.
    """
    problems, generated = pools.y.shape
    n = pool_size or generated
    if not max(KS) <= n <= generated:
        raise ValueError(f"pool_size must be in [{max(KS)}, {generated}], got {n}")
    H, y = torch.from_numpy(pools.H).to(device), torch.from_numpy(pools.y).to(device)
    rng = np.random.default_rng(DRAW_SEED + rep)
    if n < generated:                                   # a fresh random sub-pool per repetition
        keep = np.sort(rng.permuted(np.tile(np.arange(generated), (problems, 1)), axis=1)[:, :n])
        keep = torch.as_tensor(keep, device=device)
        y = y.gather(1, keep)
        H = H.gather(1, keep.unsqueeze(-1).expand(-1, -1, H.shape[-1]))
    first = torch.as_tensor(rng.integers(n, size=(draws, problems)), device=device)

    score = {m: np.zeros((problems, len(KS))) for m in methods}
    if "random" in score:
        score["random"][:] = [[random_pass_at_k(c, n, k) for k in KS]
                              for c in y.sum(1).long().tolist()]
    fold_of = assign_folds(pools.dataset, folds, FOLD_SEED + rep)
    for fold in range(folds):
        train = torch.as_tensor(np.flatnonzero(fold_of != fold), device=device)
        test = np.flatnonzero(fold_of == fold)
        at = torch.as_tensor(test, device=device)
        offset, k = rep * folds + fold, max(KS)

        h_train = H[train]
        mean = h_train.flatten(0, 1).mean(0)
        std = h_train.flatten(0, 1).std(0).clamp_min(1e-6)
        h_train = (h_train - mean) / std
        h_test, y_test = (H[at] - mean) / std, y[at]

        if "linear_probe" in score:
            net = fit_probe(h_train, y[train], seed=PROBE_SEED + offset)
            with torch.no_grad():
                q = net(h_test).squeeze(-1).double()
            score["linear_probe"][test] = hits(y_test, linear_probe_order(q, k))
        if "pktp" in score:
            net = fit_joint(h_train, y[train], surrogate=surrogate, seed=JOINT_SEED + offset)
            with torch.no_grad():
                q = net(h_test).squeeze(-1).double()
            order = pktp_order(q, cosine_gram(h_test), k, surrogate)
            score["pktp"][test] = hits(y_test, order)
        if "repexp" in score:
            raw = h_test.double()                       # RepExp uses the unnormalized features
            gram = raw @ raw.transpose(-1, -2)
            score["repexp"][test] = np.mean(
                [hits(y_test, repexp_order(gram, k, start[at])) for start in first], axis=0)
    return score


_SHARED: dict = {}                                      # inherited by forked workers, not pickled


def _worker(rep: int) -> dict:
    torch.set_num_threads(_SHARED["threads"])
    return repetition(_SHARED["pools"], rep, **_SHARED["options"])


def cross_validate(pools: Pools, *, repeats=20, workers=1, threads=4, log=print, **options) -> dict:
    """Returns {dataset: {method: {k: [pass@k per repetition]}}}.

    workers > 1 runs repetitions in parallel CPU processes with `threads` threads each.
    """
    if workers > 1:
        if options.get("device", "cpu") != "cpu":
            raise ValueError("workers > 1 is for CPU runs; use one process per GPU")
        _SHARED.update(pools=pools, options=options, threads=threads)
        pool = ProcessPoolExecutor(workers, mp_context=get_context("fork"))
        scores = pool.map(_worker, range(repeats))
    else:
        scores = (repetition(pools, rep, **options) for rep in range(repeats))

    names = sorted(set(pools.dataset.tolist()))
    out: dict = {name: {} for name in names}
    for rep, score in enumerate(scores):
        for name in names:
            rows = pools.dataset == name
            for method, values in score.items():
                cells = out[name].setdefault(method, {str(k): [] for k in KS})
                for i, k in enumerate(KS):
                    cells[str(k)].append(float(values[rows, i].mean()))
        log(f"  repetition {rep + 1}/{repeats} done", flush=True)
    return out


def run(tag, pools, out_path, *, cutoff, **options) -> dict:
    """Cross-validate and write the result file that `pktp table` and `pktp check` read."""
    results = cross_validate(pools, **options)
    record = {"model": tag, "cutoff": cutoff,
              "pool_size": options.get("pool_size") or pools.y.shape[1],
              "folds": options.get("folds", 8), "repeats": options.get("repeats", 20),
              "surrogate": options.get("surrogate", "moment"),
              "problems": {name: int((pools.dataset == name).sum()) for name in results},
              "dropped": {"all_wrong": pools.all_wrong, "all_correct": pools.all_correct},
              "pass_at_k": results}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(record))
    return record
