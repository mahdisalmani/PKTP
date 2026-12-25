"""Build docs/demo-data.js (the project page's pools) and the README hero images.

    python scripts/make_demo.py      # needs data/embeddings of r1d-1.5b and qwen3-1.7b

EXAMPLES are illustrative, picked for how clearly they show the policies' behavior: the Linear Probe
keeps a cluster, RepExp spreads to the edges, and PKTP recovers from a wrong first pick. RepExp's
first pick is random; `first` is one of those from which it misses at k = 4 (75% and 89% of all
first picks). The other pools are the first held-out problem of each benchmark family in fold 0.
"""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from pktp.crossval import FOLD_SEED, JOINT_SEED, PROBE_SEED, assign_folds
from pktp.data import load_pools
from pktp.model import cosine_gram, fit_joint, fit_probe
from pktp.registry import FAMILIES, MODELS
from pktp.selection import linear_probe_order, pktp_order, repexp_order

TAG = "r1d-1.5b"
EXAMPLES = [  # label, model, repetition, problem, RepExp's first pick
    ("Example 1 (RIMO-N)", "qwen3-1.7b", 1, "rimo_n-2", 1),
    ("Example 2 (AIME 2025)", "r1d-1.5b", 1, "aime2025-8", 2)]
HERO = "aime2025-8"
DOCS = Path(__file__).resolve().parents[1] / "docs"
THEMES = {"light": dict(ink="#22262e", muted="#6a6f7a", card="#fbfaf7", edge="#dcd9d0",
                        right="#2f8f5b", wrong="#c9ccd3", on_right="#ffffff",
                        ring=("#2a6fb8", "#c8497c", "#a8842f")),
          "dark": dict(ink="#eef0f4", muted="#9aa1ae", card="#141a28", edge="#2a3347",
                       right="#43b57a", wrong="#465066", on_right="#0f1420",
                       ring=("#4a94e0", "#e0608f", "#b8902f"))}


def encode(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode()


def fold_pools(pools, rep, k, wanted, first=0):
    """Demo records of each (label, row) in `wanted`, with models trained without fold k."""
    fold = assign_folds(pools.dataset, 8, FOLD_SEED + rep)
    H, y = torch.from_numpy(pools.H), torch.from_numpy(pools.y)
    train = torch.from_numpy(np.flatnonzero(fold != k))
    mean, std = H[train].flatten(0, 1).mean(0), H[train].flatten(0, 1).std(0).clamp_min(1e-6)
    h_train = (H[train] - mean) / std
    probe = fit_probe(h_train, y[train], seed=PROBE_SEED + rep * 8 + k)
    joint = fit_joint(h_train, y[train], seed=JOINT_SEED + rep * 8 + k)
    for label, i in wanted:
        h = (H[i] - mean) / std
        with torch.no_grad():
            q_probe, q_joint = (net(h).squeeze(-1).double() for net in (probe, joint))
        gram, norm = cosine_gram(h), h.double().norm(dim=1)
        raw = gram * norm[:, None] * norm[None]
        # The map: first two principal components of the standardized representations.
        left, scale, _ = torch.linalg.svd(
            raw - raw.mean(0) - raw.mean(1)[:, None] + raw.mean())
        xy = (left[:, :2] * scale[:2].sqrt()).numpy()
        low, high = xy.min(0), xy.max(0)
        orders = [linear_probe_order(q_probe[None], 16)[0].tolist(),
                  repexp_order(raw[None], 16, torch.tensor([first]))[0].tolist(),
                  pktp_order(q_joint[None], gram[None], 16)[0].tolist()]
        yield dict(label=label, first=first, id=str(pools.problem_id[i]), y=y[i].int().tolist(),
                   xy=(2 * (xy - low) / (high - low) - 1).round(3).tolist(), orders=orders,
                   qProbe=encode(q_probe, "<f8"), qJoint=encode(q_joint, "<f8"),
                   norm=encode(norm, "<f8"),
                   gram=encode(gram[np.triu_indices(128)], "<f4"))


def pools_for_demo():
    for label, tag, rep, problem, first in EXAMPLES:
        pools = load_pools(tag)
        row = int(np.flatnonzero(pools.problem_id == problem)[0])
        k = assign_folds(pools.dataset, 8, FOLD_SEED + rep)[row]
        for record in fold_pools(pools, rep, k, [(label, row)], first):
            yield record | {"model": MODELS[tag].name}
    pools = load_pools(TAG)
    fold = assign_folds(pools.dataset, 8, FOLD_SEED)
    firsts = [(family, np.flatnonzero((fold == 0) & np.isin(pools.dataset, members)))
              for family, members in FAMILIES.items()]
    for record in fold_pools(pools, 0, 0, [(f, rows[0]) for f, rows in firsts if len(rows)]):
        yield record | {"model": MODELS[TAG].name}


def hero(problem, theme):
    """Three maps; the picks appear one after another, numbered, then the outcome."""
    t, k = THEMES[theme], 4
    names = ("Linear Probe", "RepExp", "PKTP (ours)")
    notes = ("keeps a cluster", "keeps outliers", "optimizes pass@k")
    steps = "".join(f"@keyframes s{i}{{0%,{8 + 10 * i}%{{opacity:0}}"
                    f"{10 + 10 * i}%,96%{{opacity:1}}100%{{opacity:0}}}}"
                    f".s{i}{{animation:s{i} 11s infinite}}" for i in range(k + 1))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 380" role="img" '
           'aria-label="The 4 of 128 partial rollouts that each pruning policy keeps, in order">',
           f'<style>text{{font-family:Georgia,"Times New Roman",serif}}{steps}'
           '@media(prefers-reduced-motion:reduce){g{animation:none!important}}</style>']
    for panel, (name, note, order) in enumerate(zip(names, notes, problem["orders"])):
        x0, color, kept = 20 + panel * 313, t["ring"][panel], order[:k]
        out.append(f'<rect x="{x0}" y="16" width="294" height="318" rx="14" fill="{t["card"]}" '
                   f'stroke="{color if panel == 2 else t["edge"]}" '
                   f'stroke-width="{2.5 if panel == 2 else 1.2}"/>'
                   f'<text x="{x0 + 18}" y="46" font-size="19" font-weight="bold" '
                   f'fill="{t["ink"]}">{name}</text>'
                   f'<text x="{x0 + 276}" y="46" font-size="13" text-anchor="end" '
                   f'font-style="italic" fill="{t["muted"]}">{note}</text>')
        at = [(x0 + 147 + 122 * x, 178 - 106 * y) for x, y in problem["xy"]]
        for i in sorted(range(128), key=lambda i: problem["y"][i]):
            out.append(f'<circle cx="{at[i][0]:.1f}" cy="{at[i][1]:.1f}" r="4" '
                       f'fill="{t["right"] if problem["y"][i] else t["wrong"]}"/>')
        for step, i in enumerate(kept):
            x, y = at[i]
            fill, ink = (t["right"], t["on_right"]) if problem["y"][i] else (t["wrong"], t["ink"])
            out.append(f'<g class="s{step}"><circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{fill}" '
                       f'stroke="{color}" stroke-width="3"/><text x="{x:.1f}" y="{y + 4.5:.1f}" '
                       f'font-size="12.5" font-weight="bold" text-anchor="middle" fill="{ink}">'
                       f'{step + 1}</text></g>')
        wins = sum(problem["y"][i] for i in kept)
        out.append(f'<g class="s{k}"><text x="{x0 + 147}" y="320" font-size="14" '
                   f'text-anchor="middle" fill="{t["ink"]}">{"Solved" if wins else "Missed"}: '
                   f'{wins} of {k} kept rollouts correct</text></g>')
    out.append(f'<circle cx="236" cy="358" r="5" fill="{t["right"]}"/><text x="248" y="363" '
               f'font-size="14" fill="{t["muted"]}">will be correct</text>'
               f'<circle cx="376" cy="358" r="5" fill="{t["wrong"]}"/><text x="388" y="363" '
               f'font-size="14" fill="{t["muted"]}">will be wrong</text>'
               f'<circle cx="514" cy="358" r="8" fill="none" stroke="{t["ink"]}" '
               f'stroke-width="2.5"/><text x="530" y="363" font-size="14" '
               f'fill="{t["muted"]}">kept, numbered in pick order</text></svg>')
    return "\n".join(out)


def main():
    problems = list(pools_for_demo())
    (DOCS / "demo-data.js").write_text("const DEMO = " + json.dumps(problems) + ";\n")
    for p in problems:
        wins = [sum(p["y"][i] for i in order[:4]) for order in p["orders"]]
        print(f"{p['id']}: {sum(p['y'])}/128 correct; correct among 4 kept by probe, repexp, "
              f"pktp: {wins}")
    example = next(p for p in problems if p["id"] == HERO)
    for theme in THEMES:
        (DOCS / "assets" / f"hero-{theme}.svg").write_text(hero(example, theme))


if __name__ == "__main__":
    main()
