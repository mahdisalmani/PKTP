"""Tables, figures and the reproduction check, all read from result JSON files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pktp.registry import FAMILIES, KS, METHODS, MODELS

PAPER = Path("results/paper")               # relative to the repository root, like data/


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def per_repetition(record: dict, method: str, datasets=None) -> np.ndarray:
    """[len(KS), repeats] pass@k in percent, pooled over the problems of `datasets`."""
    datasets = datasets or list(record["problems"])
    weight = np.array([record["problems"][d] for d in datasets], float)
    values = np.array([[record["pass_at_k"][d][method][str(k)] for k in KS] for d in datasets])
    return 100.0 * np.tensordot(weight / weight.sum(), values, axes=1)


def mean_se(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over repetitions and its standard error."""
    repeats = values.shape[1]
    se = values.std(1, ddof=1) / np.sqrt(repeats) if repeats > 1 else np.full(len(values), np.nan)
    return values.mean(1), se


def markdown_table(record: dict, datasets=None) -> str:
    lines = ["| | " + " | ".join(f"@{k}" for k in KS) + " |", "|:--|" + "--:|" * len(KS)]
    for method, name in METHODS.items():
        mean, se = mean_se(per_repetition(record, method, datasets))
        cells = " | ".join(f"{m:.1f} ({s:.2f})" for m, s in zip(mean, se))
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)


def print_tables(paths, by_benchmark=False) -> None:
    for path in paths:
        record = load(path)
        print(f"\n### {MODELS[record['model']].name}  "
              f"(N = {record['pool_size']}, T = {record['cutoff']})\n")
        print(markdown_table(record))
        if by_benchmark:
            for family, members in FAMILIES.items():
                present = [d for d in members if d in record["problems"]]
                if present:
                    print(f"\n**{family}**\n\n{markdown_table(record, present)}")


def check(path, reference=None, tolerance=3.0) -> bool:
    """Compare a run with the paper's stored run of the same model, N and T.

    A cell passes when the means differ by at most `tolerance` combined standard errors (0.05
    points is always accepted: it is the rounding of the printed tables). On CPU, Random, Linear
    Probe and PKTP normally match repetition by repetition, which is reported as "identical".
    """
    run = load(path)
    setting = f"T{run['cutoff']}_N{run['pool_size']}"
    paper = load(reference or PAPER / setting / f"{run['model']}.json")
    print(f"\n{MODELS[run['model']].name}  {setting}  surrogate={run['surrogate']}  "
          f"{run['repeats']} repetitions")
    if run["problems"] != paper["problems"]:
        print("  FAIL  the evaluated problems differ from the paper's:", run["problems"])
        return False
    ok = True
    for method, name in METHODS.items():
        ours, theirs = per_repetition(run, method), per_repetition(paper, method)
        shared = min(ours.shape[1], theirs.shape[1])
        (mean, se), (ref, ref_se) = mean_se(ours), mean_se(theirs)
        limit = np.maximum(tolerance * np.hypot(np.nan_to_num(se), ref_se * np.sqrt(
            theirs.shape[1] / ours.shape[1]) if ours.shape[1] < theirs.shape[1] else ref_se), 0.05)
        if np.abs(ours[:, :shared] - theirs[:, :shared]).max() < 1e-3:
            verdict = "identical"
            mean, ref = ours[:, :shared].mean(1), theirs[:, :shared].mean(1)   # same repetitions
        elif (np.abs(mean - ref) <= limit).all():
            verdict = "within noise"
        else:
            verdict, ok = "DIFFERENT", False
        cells = "  ".join(f"@{k} {m:.1f}/{r:.1f}" for k, m, r in zip(KS, mean, ref))
        print(f"  {name:16s} {verdict:13s} run/paper: {cells}")
    return ok
