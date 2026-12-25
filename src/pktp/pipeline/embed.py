"""Step 4: replay the first tokens of each rollout and store its representation h_i.

    CUDA_VISIBLE_DEVICES=0 python -m pktp.pipeline.embed qwen3-0.6b aime2024

h_i is an exponential moving average (rate 1e-3) of the last transformer block's output over the
first T generated tokens, for T in 2000, 4000, 6000, 8000. A rollout that ends before T
contributes all of its tokens. Standardization and scaling to unit length happen later, inside
each cross-validation fold.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from pktp.pipeline import embeddings_path, problems_path, rollouts_path
from pktp.pipeline.generate import read_jsonl
from pktp.pipeline.prompts import solve_prompt
from pktp.registry import CUTOFFS, MODELS, benchmarks_for

RATE = 1e-3


def ema(hidden: torch.Tensor, cutoff: int, rate: float = RATE) -> torch.Tensor:
    """e_t = (1 - rate) e_{t-1} + rate x_t from e_0 = 0, after min(cutoff, len) tokens."""
    prefix = hidden[:cutoff].float()
    age = torch.arange(len(prefix) - 1, -1, -1, device=hidden.device, dtype=torch.float32)
    return (rate * torch.exp(age * math.log1p(-rate))) @ prefix


@torch.no_grad()
def embed_batch(model, sequences, prompt_lengths, pad_id: int) -> list[dict[int, np.ndarray]]:
    """Representations of a batch of prompt+rollout token lists, one {T: vector} each."""
    longest = max(map(len, sequences))
    device = next(model.parameters()).device
    ids = torch.full((len(sequences), longest), pad_id, device=device)
    mask = torch.zeros_like(ids)
    for row, tokens in enumerate(sequences):                     # left padding
        ids[row, longest - len(tokens):] = torch.tensor(tokens, device=device)
        mask[row, longest - len(tokens):] = 1
    # Hook the last block: its output is taken BEFORE the model's final layer norm.
    captured = []
    hook = model.layers[-1].register_forward_hook(
        lambda _m, _i, output: captured.append(output[0] if isinstance(output, tuple) else output))
    try:
        model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        hook.remove()
    result = []
    for row, tokens in enumerate(sequences):
        generated = captured[0][row, longest - len(tokens) + prompt_lengths[row]:]
        result.append({T: ema(generated, T).to(torch.float16).cpu().numpy() for T in CUTOFFS})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("benchmarks", nargs="*", help="default: all of the model's benchmarks")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from transformers import AutoModel, AutoTokenizer

    hf = MODELS[args.model].hf
    tokenizer = AutoTokenizer.from_pretrained(hf)
    model = AutoModel.from_pretrained(hf, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to(args.device).eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    for benchmark in args.benchmarks or benchmarks_for(args.model):
        path = embeddings_path(args.model, benchmark)
        if path.exists():
            print(f"{path} exists, skipped")
            continue
        records = read_jsonl(rollouts_path(args.model, benchmark))
        ungraded = sum("validation" not in r for r in records)
        if not records or ungraded:
            raise SystemExit(f"{benchmark}: {len(records)} rollouts, {ungraded} ungraded; "
                             "finish steps 2 and 3 first")
        prompt = {p["problem_id"]: tokenizer(solve_prompt(tokenizer, p["question"]),
                                             add_special_tokens=False)["input_ids"]
                  for p in read_jsonl(problems_path(benchmark))}
        vectors = []
        for start in range(0, len(records), args.batch):
            part = records[start:start + args.batch]
            heads = [prompt[r["problem_id"]] for r in part]
            tails = [tokenizer(r["text"], add_special_tokens=False)["input_ids"][:max(CUTOFFS)]
                     for r in part]
            vectors += embed_batch(model, [h + t for h, t in zip(heads, tails)],
                                   [len(h) for h in heads], pad)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez(partial,
                 problem_id=np.array([r["problem_id"] for r in records]),
                 rollout_idx=np.array([r["rollout_idx"] for r in records]),
                 correct=np.array([r["validation"]["valid"] for r in records], dtype=np.int8),
                 **{f"T{T}": np.stack([v[T] for v in vectors]) for T in CUTOFFS})
        partial.replace(path)
        print(f"{len(records)} rollouts -> {path}", flush=True)


if __name__ == "__main__":
    main()
