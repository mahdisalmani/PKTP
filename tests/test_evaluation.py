"""The protocol, on tiny synthetic data, and the stored paper results."""
import itertools

import numpy as np
import pytest

from pktp.cli import main
from pktp.crossval import assign_folds, cross_validate, random_pass_at_k
from pktp.data import Pools
from pktp.pipeline.judge import final_answer, last_boxed, verdict
from pktp.registry import KS, METHODS, MODELS
from pktp.report import PAPER, check, load, mean_se, per_repetition


def tiny_pools(problems=24, n=32, d=6):
    rng = np.random.default_rng(0)
    H = rng.normal(size=(problems, n, d)).astype(np.float32)
    y = (H[..., 0] + rng.normal(size=(problems, n)) > 0.5).astype(np.float32)
    dataset = np.array(["a", "b"] * (problems // 2))
    return Pools(H, y, dataset, np.arange(problems).astype(str), 0, 0)


def test_random_pass_at_k_by_enumeration():
    labels = [1, 0, 0, 1, 0, 0]
    subsets = list(itertools.combinations(labels, 3))
    assert random_pass_at_k(2, 6, 3) == pytest.approx(np.mean([max(s) for s in subsets]))


def test_folds_are_balanced_within_each_benchmark():
    dataset = np.array(["a"] * 20 + ["b"] * 9)
    fold = assign_folds(dataset, 8, seed=0)
    for name in "ab":
        counts = np.bincount(fold[dataset == name], minlength=8)
        assert counts.max() - counts.min() <= 1


def test_parallel_and_serial_cross_validation_agree():
    options = dict(repeats=2, folds=3, draws=2, log=lambda *a, **k: None)
    parallel = cross_validate(tiny_pools(), workers=2, threads=1, **options)
    assert set(parallel["a"]) == set(METHODS)
    assert parallel == cross_validate(tiny_pools(), **options)


def test_sub_pools_run():
    out = cross_validate(tiny_pools(), repeats=1, folds=3, draws=1, pool_size=20,
                         log=lambda *a, **k: None)
    assert 0 <= out["a"]["pktp"]["16"][0] <= 1


def test_answer_extraction():
    assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert final_answer(r"\boxed{1} </think> it is \boxed{2}") == "2"
    assert last_boxed(r"\boxed{unclosed") is None
    assert verdict(r"Same value. \boxed{YES}") and not verdict(r"No. \boxed{NO}")


def test_paper_results_are_complete_and_match_table_1():
    for tag in MODELS:
        record = load(PAPER / "T4000_N128" / f"{tag}.json")
        assert per_repetition(record, "pktp").shape == (len(KS), 20)
        assert check(PAPER / "T4000_N128" / f"{tag}.json")
    mean, se = mean_se(per_repetition(load(PAPER / "T4000_N128/qwen3-0.6b.json"), "pktp"))
    assert mean.round(1).tolist() == [25.6, 36.3, 47.2, 58.4, 69.3]
    assert se.round(2).tolist() == [0.29, 0.22, 0.29, 0.31, 0.28]


def test_table_and_figures_commands(tmp_path, capsys):
    main(["table", str(PAPER / "T4000_N128/r1d-7b.json"), "--by-benchmark"])
    assert "AMO-Bench" in capsys.readouterr().out
    main(["figures", "--out", str(tmp_path)])
    assert (tmp_path / "gains_T4000_N128.png").exists() and (tmp_path / "pool.png").exists()
