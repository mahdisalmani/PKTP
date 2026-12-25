"""The paper's result figures, drawn from result JSON files."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pktp.registry import CUTOFFS, KS, METHODS, MODELS
from pktp.report import load, mean_se, per_repetition

STYLE = {"linear_probe": ("#2a6fb8", "s"), "repexp": ("#c8497c", "^"), "pktp": ("#a8842f", "o")}
POOL_SIZES = (32, 48, 64, 80, 96, 112, 128)
INK, MUTED = "#22262e", "#6a6f7a"


def _axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9ccd3")
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color="#eceef2", linewidth=0.8)
    ax.set_axisbelow(True)


def _line(ax, x, mean, se, method):
    color, marker = STYLE[method]
    ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, mean, color=color, marker=marker, markersize=5, linewidth=2,
            markeredgecolor="white", markeredgewidth=0.7, label=METHODS[method])


def _legend(fig, ax, columns=None):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=columns or len(labels), frameon=False,
               fontsize=9, labelcolor=INK)


def gains(folder: Path, out: Path, narrow=False):
    """Pass@k minus Random for each model; bands are one SE of the paired difference.

    `narrow` draws two models per row, for phone screens.
    """
    records = {t: load(folder / f"{t}.json") for t in MODELS if (folder / f"{t}.json").exists()}
    columns = min(2 if narrow else 4, len(records))
    width, height = (1.95, 1.75) if narrow else (2.75, 2.35)
    rows = -(-len(records) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows + 0.4),
                             squeeze=False, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.94 if narrow else 0.93))
    for ax in axes.flat[len(records):]:
        ax.axis("off")
    x = np.arange(len(KS))
    for ax, (tag, record) in zip(axes.flat, records.items()):
        baseline = per_repetition(record, "random")
        ax.axhline(0, color=MUTED, linewidth=1.2, label="Random (Pass@k)")
        for method in STYLE:
            _line(ax, x, *mean_se(per_repetition(record, method) - baseline), method)
        ax.set_title(MODELS[tag].name, fontsize=7.5 if narrow else 9, color=INK)
        ax.set_xticks(x, [str(k) for k in KS])
        _axes(ax)
    for ax in axes[-1]:
        ax.set_xlabel("k", fontsize=9, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gain over Random (pts)", fontsize=8, color=MUTED)
    _legend(fig, axes.flat[0], columns=2 if narrow else None)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def ablation(root: Path, out: Path, axis: str, tags=("qwen3-1.7b", "r1d-7b"), k=4):
    """Pass@k against the cutoff T ("cutoff") or the pool size N ("pool")."""
    grid = CUTOFFS if axis == "cutoff" else POOL_SIZES
    folder = "T{}_N128" if axis == "cutoff" else "T4000_N{}"
    fig, axes = plt.subplots(1, len(tags), figsize=(3.6 * len(tags), 2.9), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    row = KS.index(k)
    for ax, tag in zip(axes.flat, tags):
        records = [load(root / folder.format(value) / f"{tag}.json") for value in grid]
        for method in ("random", *STYLE):
            stats = [mean_se(per_repetition(r, method)) for r in records]
            mean, se = (np.array([s[i][row] for s in stats]) for i in (0, 1))
            if method == "random":
                ax.plot(grid, mean, color=MUTED, linewidth=1.2, label=METHODS[method])
            else:
                _line(ax, grid, mean, se, method)
        ax.set_title(MODELS[tag].name, fontsize=9, color=INK)
        ax.set_xticks(grid)
        ax.set_xlabel("Cutoff T (tokens)" if axis == "cutoff" else "Pool size N",
                      fontsize=9, color=MUTED)
        _axes(ax)
    axes[0, 0].set_ylabel(f"Pass@{k} (%)", fontsize=9, color=MUTED)
    _legend(fig, axes.flat[0])
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
