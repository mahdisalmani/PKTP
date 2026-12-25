"""Step 1: download the benchmarks and write data/problems/{benchmark}.jsonl.

    python -m pktp.pipeline.problems                 # all of them
    python -m pktp.pipeline.problems aime2024 rimo_n

Questions are downloaded from their original sources, not redistributed here; each keeps its own
license. Problem order defines `problem_id`, so do not shuffle.
"""
from __future__ import annotations

import argparse
import json

from pktp.pipeline import problems_path

# source: HF dataset, split, question column, answer column; plus how the subset was chosen.
SOURCES = {
    "aime2024": dict(hf="Maxwell-Jia/AIME_2024", q="Problem", a="Answer"),
    "aime2025": dict(hf="opencompass/AIME2025", split="test", q="question", a="answer",
                     configs=["AIME2025-I", "AIME2025-II"]),
    "aime2026": dict(hf="MathArena/aime_2026"),
    "hmmt2024": dict(hf="MathArena/hmmt_feb_2024"),
    "hmmt2025": dict(hf="MathArena/hmmt_feb_2025"),
    "hmmt2026": dict(hf="MathArena/hmmt_feb_2026"),
    "beyondaime": dict(hf="ByteDance-Seed/BeyondAIME", split="test"),
    "amo_bench": dict(hf="meituan-longcat/AMO-Bench", split="test", q="prompt"),
    "olymmath_easy": dict(hf="RUC-AIBOX/OlymMATH", split="test", configs=["en-easy"]),
    "olymmath_hard": dict(hf="RUC-AIBOX/OlymMATH", split="test", configs=["en-hard"]),
    "rimo_n": dict(hf="ziye2chen/RIMO", data_files="RIMO-N.jsonl", first=100),
    # Omni-MATH level L: the first 100 problems whose difficulty is exactly L.
    "omni_math_L7": dict(hf="KbsdJames/Omni-MATH", split="test", difficulty=7.0, first=100,
                         prefix="omniL7"),
    "omni_math_L8": dict(hf="KbsdJames/Omni-MATH", split="test", difficulty=8.0, first=100,
                         prefix="omniL8"),
    "omni_math_L9": dict(hf="KbsdJames/Omni-MATH", split="test", difficulty=9.0, first=100,
                         prefix="omniL9"),
}

# Pinned dataset revisions. They matter: MathArena reworded three 2026 questions after the paper's
# rollouts were generated.
REVISIONS = {
    "Maxwell-Jia/AIME_2024": "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
    "opencompass/AIME2025": "a6ad95f611d72cf628a80b58bd0432ef6638f958",
    "MathArena/aime_2026": "d2de22f3c656b4f56cf8981212186377d1e23bc3",
    "MathArena/hmmt_feb_2024": "b3cf7fb48814f76142d0847003a5aac0876f3bf4",
    "MathArena/hmmt_feb_2025": "6fdc4277120810ff75aa22d2d5489b91f7a262a1",
    "MathArena/hmmt_feb_2026": "02fba4f74d8e68e73e66a02d540fd979c05c274c",
    "ByteDance-Seed/BeyondAIME": "c705198ae1043810b1e1693bd879250b51a7a523",
    "meituan-longcat/AMO-Bench": "2f422616c25d862984408fbbfaed63a961e8e025",
    "RUC-AIBOX/OlymMATH": "2c6532ea2cf929ac1c421532af5951553eaee727",
    "ziye2chen/RIMO": "a6fb235c1eeb9592f66db5ac5fbbd2d0435fdb5e",
    "KbsdJames/Omni-MATH": "40ba231d8f16e29ecd40e6407e2c8640145a8f62",
}


def load_benchmark(name: str) -> list[dict]:
    from datasets import load_dataset

    source = SOURCES[name]
    options = {"split": source.get("split", "train"),
               "revision": REVISIONS[source["hf"]]}
    if "data_files" in source:
        options["data_files"] = source["data_files"]
    rows = []
    for config in source.get("configs", [None]):
        rows += list(load_dataset(source["hf"], **({"name": config} if config else {}), **options))
    if "difficulty" in source:
        rows = [row for row in rows if row["difficulty"] == source["difficulty"]]
    return [{"problem_id": f"{source.get('prefix', name)}-{i}", "dataset": name,
             "question": str(row[source.get("q", "problem")]).strip(),
             "gold_answer": str(row[source.get("a", "answer")]).strip()}
            for i, row in enumerate(rows[: source.get("first")])]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("benchmarks", nargs="*", default=list(SOURCES), metavar="BENCHMARK")
    for name in parser.parse_args().benchmarks:
        problems = load_benchmark(name)
        path = problems_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(p) + "\n" for p in problems))
        print(f"{name:14s} {len(problems):4d} problems -> {path}")


if __name__ == "__main__":
    main()
