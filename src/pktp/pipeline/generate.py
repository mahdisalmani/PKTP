"""Step 2: sample 128 full rollouts per problem with vLLM.

    CUDA_VISIBLE_DEVICES=0 python -m pktp.pipeline.generate qwen3-0.6b aime2024

This is the expensive step: up to 128 x 32,768 tokens per problem. It writes after every chunk
and continues where it stopped when rerun. To split one benchmark over several GPUs, give each
process its own --shard i/n; shards are separate files that `--merge` joins.

A run with non-default sampling (--limit, --rollouts, --max-tokens, --temperature) is a trial: it
goes to {benchmark}.trial.jsonl, is made afresh every time, and never touches the real rollouts.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from pktp.pipeline import problems_path, rollouts_path
from pktp.pipeline.prompts import solve_prompt
from pktp.registry import MODELS, ROLLOUTS, benchmarks_for

# The sampling behind the stored results.
TEMPERATURE, TOP_P, MAX_TOKENS = 1.0, 0.95, 32768


def read_jsonl(path: Path) -> list[dict]:
    """Records of a jsonl file; a line truncated by a crash is dropped."""
    records = []
    if path.exists():
        for line in path.open():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def write_jsonl(path: Path, records) -> None:
    """Atomic rewrite, so an interrupted job never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("w") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
    partial.replace(path)


def merge(model: str, benchmark: str) -> None:
    final = rollouts_path(model, benchmark)
    unique = {}
    for shard in sorted(final.parent.glob(f"{benchmark}.shard*.jsonl")):
        for record in read_jsonl(shard):
            unique[record["problem_id"], record["rollout_idx"]] = record
    position = {p["problem_id"]: i for i, p in enumerate(read_jsonl(problems_path(benchmark)))}
    records = sorted(unique.values(),
                     key=lambda r: (position[r["problem_id"]], r["rollout_idx"]))
    counts = Counter(r["problem_id"] for r in records)
    short = [p for p in position if counts[p] != ROLLOUTS]
    if short:
        raise SystemExit(f"not merging: {len(short)} problems lack {ROLLOUTS} rollouts, "
                         f"e.g. {short[:3]}")
    write_jsonl(final, records)
    print(f"merged {len(records)} rollouts -> {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("benchmark")
    parser.add_argument("--shard", default="0/1",
                        help="i/n: this process makes the i-th of n parts")
    parser.add_argument("--merge", action="store_true", help="join finished shards and exit")
    parser.add_argument("--chunk", type=int, default=32, help="rollouts per problem per write")
    parser.add_argument("--limit", type=int, help="only the first problems (smoke test)")
    parser.add_argument("--rollouts", type=int, default=ROLLOUTS)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--gpu-memory", type=float, default=0.9)
    args = parser.parse_args()
    if args.benchmark not in benchmarks_for(args.model):
        parser.error(f"{args.model} is evaluated on {benchmarks_for(args.model)}")
    if args.merge:
        return merge(args.model, args.benchmark)

    index, shards = map(int, args.shard.split("/"))
    starts = list(range(0, args.rollouts, args.chunk))[index::shards]
    out = rollouts_path(args.model, args.benchmark)
    trial = args.limit is not None or (args.rollouts, args.max_tokens, args.temperature) != (
        ROLLOUTS, MAX_TOKENS, TEMPERATURE)
    if trial:
        out = out.with_name(f"{args.benchmark}.trial.jsonl")
        out.unlink(missing_ok=True)
    elif shards > 1:
        out = out.with_name(f"{args.benchmark}.shard{index}of{shards}.jsonl")
    problems = read_jsonl(problems_path(args.benchmark))[: args.limit]
    if not problems:
        raise SystemExit(f"no problems at {problems_path(args.benchmark)}; run step 1 first")

    # Keep only chunks that are complete for every problem, then continue after them.
    records = read_jsonl(out)
    counts = Counter(r["rollout_idx"] // args.chunk for r in records)
    size = {s: min(args.chunk, args.rollouts - s) for s in starts}
    done = {s for s in starts if counts[s // args.chunk] == size[s] * len(problems)}
    if records:
        write_jsonl(out, [r for r in records
                          if r["rollout_idx"] // args.chunk * args.chunk in done])
    todo = [s for s in starts if s not in done]
    print(f"{args.model} / {args.benchmark}: {len(problems)} problems, "
          f"{len(done)} chunks done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    hf = MODELS[args.model].hf
    tokenizer = AutoTokenizer.from_pretrained(hf)
    prompts = [solve_prompt(tokenizer, p["question"]) for p in problems]
    llm = LLM(model=hf, max_model_len=args.max_tokens + 2048, enable_prefix_caching=True,
              gpu_memory_utilization=args.gpu_memory)
    out.parent.mkdir(parents=True, exist_ok=True)
    for start in todo:
        sampling = SamplingParams(n=size[start], temperature=args.temperature, top_p=TOP_P,
                                  max_tokens=args.max_tokens, seed=start)
        results = llm.generate(prompts, sampling)
        with out.open("a") as file:
            for problem, result in zip(problems, results):
                for i, sample in enumerate(result.outputs):
                    file.write(json.dumps({
                        "problem_id": problem["problem_id"], "dataset": args.benchmark,
                        "rollout_idx": start + i, "text": sample.text,
                        "num_tokens": len(sample.token_ids)}) + "\n")
        print(f"rollouts {start}..{start + size[start] - 1} written", flush=True)


if __name__ == "__main__":
    main()
