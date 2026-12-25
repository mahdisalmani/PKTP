"""Command line: `pktp cv | table | check | figures | status`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pktp.registry import CUTOFFS, MODELS, benchmarks_for
from pktp.surrogate import SURROGATES


def cmd_cv(args):
    from pktp.crossval import run
    from pktp.data import load_pools

    for tag in args.models or MODELS:
        out = Path(args.out) / f"T{args.cutoff}_N{args.pool_size}" / f"{tag}.json"
        if out.exists() and not args.force:
            print(f"{out} exists, skipped (--force to redo)")
            continue
        pools = load_pools(tag, args.cutoff, args.data)
        print(f"{MODELS[tag].name}: {len(pools.y)} problems (dropped {pools.all_wrong} all wrong, "
              f"{pools.all_correct} all correct) -> {out}", flush=True)
        run(tag, pools, out, cutoff=args.cutoff, pool_size=args.pool_size, repeats=args.repeats,
            surrogate=args.surrogate, device=args.device, workers=args.workers,
            threads=args.threads)


def cmd_table(args):
    from pktp.report import print_tables
    print_tables(args.results, args.by_benchmark)


def cmd_check(args):
    from pktp.report import check
    if not all([check(path, args.reference) for path in args.results]):
        sys.exit("\nAt least one result does not reproduce the paper.")


def cmd_figures(args):
    from pktp import figures
    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for folder in sorted(root.glob("T*_N*")):
        figures.gains(folder, out / f"gains_{folder.name}.png")
        figures.gains(folder, out / f"gains_{folder.name}_narrow.png", narrow=True)
    for axis in ("cutoff", "pool"):
        try:
            figures.ablation(root, out / f"{axis}.png", axis)
        except FileNotFoundError as missing:
            print(f"{axis}.png skipped: {missing.filename} not found")
    print(f"figures in {out}")


def cmd_status(args):
    """What exists for each model, and therefore which step comes next."""
    from pktp.pipeline import embeddings_path, problems_path, rollouts_path
    print(f"{'model':15s} {'problems':>9s} {'rollouts':>9s} {'embedded':>9s}   cross-validated")
    for tag in MODELS:
        names = benchmarks_for(tag)
        have = [sum(path.exists() for path in paths) for paths in (
            [problems_path(n) for n in names], [rollouts_path(tag, n) for n in names],
            [embeddings_path(tag, n) for n in names])]
        runs = sorted(p.parent.name for p in Path("results/runs").glob(f"T*_N*/{tag}.json"))
        print(f"{tag:15s} " + " ".join(f"{h:>6d}/{len(names)}" for h in have)
              + f"   {', '.join(runs) or '-'}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pktp", description="Pass@k Thought Pruning")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    p = commands.add_parser("cv", help="run the paper's cross-validation")
    p.add_argument("models", nargs="*", metavar="MODEL",
                   help=f"default: all of {', '.join(MODELS)}")
    p.add_argument("--cutoff", type=int, default=4000, choices=CUTOFFS, help="T")
    p.add_argument("--pool-size", type=int, default=128, help="N")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--surrogate", choices=SURROGATES, default="moment")
    p.add_argument("--workers", type=int, default=1, help="parallel CPU processes")
    p.add_argument("--threads", type=int, default=4, help="threads per worker")
    p.add_argument("--device", default="cpu", help="cpu (exact match with the paper) or cuda")
    p.add_argument("--data", default="data/embeddings")
    p.add_argument("--out", default="results/runs")
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=cmd_cv)

    p = commands.add_parser("table", help="print result tables as Markdown")
    p.add_argument("results", nargs="+")
    p.add_argument("--by-benchmark", action="store_true")
    p.set_defaults(run=cmd_table)

    p = commands.add_parser("check", help="compare runs with the paper's numbers")
    p.add_argument("results", nargs="+")
    p.add_argument("--reference", help="default: results/paper, same model, N and T")
    p.set_defaults(run=cmd_check)

    p = commands.add_parser("figures", help="draw the result figures")
    p.add_argument("--results", default="results/paper")
    p.add_argument("--out", default="results/figures")
    p.set_defaults(run=cmd_figures)

    p = commands.add_parser("status", help="show which pipeline outputs exist")
    p.set_defaults(run=cmd_status)

    args = parser.parse_args(argv)
    if any(m not in MODELS for m in getattr(args, "models", None) or []):
        parser.error(f"unknown model in {args.models}; choose from {', '.join(MODELS)}")
    args.run(args)


if __name__ == "__main__":
    main()
