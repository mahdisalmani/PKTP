"""Step 3: grade every rollout with a Qwen3-32B judge.

    python -m pktp.pipeline.judge qwen3-0.6b aime2024 hmmt2024

Adds a "validation" record to each rollout, in place (atomic rewrite). Files already graded are
skipped. An LLM judge is used because symbolic checkers mark correct answers wrong over
formatting (\\dfrac vs \\frac) and cannot read AMO-Bench's descriptive answers.
"""
from __future__ import annotations

import argparse
import re

from pktp.pipeline import problems_path, rollouts_path
from pktp.pipeline.generate import read_jsonl, write_jsonl
from pktp.pipeline.prompts import chat
from pktp.registry import MODELS, benchmarks_for

# Kept word for word: the labels behind every number in the paper came from this prompt.
PROMPT = (
    "You are a strict grader for competition math answers.\n\n"
    "Problem:\n{q}\n\n"
    "Reference (correct) answer: {gold}\n\n"
    "Candidate's final answer: {pred}\n\n"
    "Decide if the candidate's answer is correct: mathematically equivalent to the "
    "reference (for descriptive/set answers, semantically equivalent). For solution-set "
    "or list-all problems, the candidate must give the COMPLETE set of solutions, not "
    "just one example or a subset: mark NO if it is incomplete. Give a brief ONE-sentence"
    " justification, then put your final verdict as a single word YES or NO inside "
    "\\boxed{{}} at the very end, e.g. \\boxed{{YES}} or \\boxed{{NO}}."
)


def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...}, brace-matched."""
    starts = [m.end() for m in re.finditer(r"\\boxed\s*{", text)]
    if not starts:
        return None
    depth = 1
    for position in range(starts[-1], len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            return text[starts[-1]:position].strip()
    return None


def final_answer(text: str) -> str:
    """The last boxed answer after </think>, else anywhere, else the end of the text."""
    tail = text.rsplit("</think>", 1)[-1]
    return last_boxed(tail) or last_boxed(text) or tail.strip()[-500:]


def verdict(reply: str) -> bool:
    return (last_boxed(reply) or reply.strip()[-10:]).strip().upper().startswith("YES")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("benchmarks", nargs="*", help="default: all of the model's benchmarks")
    parser.add_argument("--judge", default="Qwen/Qwen3-32B")
    parser.add_argument("--gpus", type=int, default=1, help="tensor-parallel size")
    parser.add_argument("--gpu-memory", type=float, default=0.9)
    args = parser.parse_args()

    todo = []
    for benchmark in args.benchmarks or benchmarks_for(args.model):
        records = read_jsonl(rollouts_path(args.model, benchmark))
        if not records:
            print(f"{benchmark}: no rollouts, skipped")
        elif all("validation" in r for r in records):
            print(f"{benchmark}: already graded")
        else:
            todo.append((benchmark, records))
    if not todo:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.judge)
    llm = LLM(model=args.judge, tensor_parallel_size=args.gpus, max_model_len=8192,
              gpu_memory_utilization=args.gpu_memory, enable_prefix_caching=True)
    for benchmark, records in todo:
        problems = {p["problem_id"]: p for p in read_jsonl(problems_path(benchmark))}
        answers = [final_answer(r["text"]) for r in records]
        prompts = [chat(tokenizer, PROMPT.format(
            q=problems[r["problem_id"]]["question"][:4000],
            gold=problems[r["problem_id"]]["gold_answer"], pred=answer[:1500]), thinking=False)
            for r, answer in zip(records, answers)]
        replies = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024))
        for record, answer, reply in zip(records, answers, replies):
            text = reply.outputs[0].text.strip()
            record["validation"] = {"valid": verdict(text), "answer": answer, "reply": text,
                                    "judge": args.judge}
        write_jsonl(rollouts_path(args.model, benchmark), records)
        correct = sum(r["validation"]["valid"] for r in records)
        print(f"{benchmark}: {correct}/{len(records)} correct", flush=True)


if __name__ == "__main__":
    main()
