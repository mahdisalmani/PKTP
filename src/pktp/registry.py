"""The models and benchmarks of the paper, in one place."""
from __future__ import annotations

from typing import NamedTuple

KS = (1, 2, 4, 8, 16)
CUTOFFS = (2000, 4000, 6000, 8000)
ROLLOUTS = 128


class Model(NamedTuple):
    name: str          # as printed in the paper
    hf: str            # Hugging Face id
    tier: str          # "small" | "large"
    dim: int           # hidden size d


MODELS = {
    "qwen3-0.6b": Model("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "small", 1024),
    "qwen3-1.7b": Model("Qwen3-1.7B", "Qwen/Qwen3-1.7B", "small", 2048),
    "nemotron-1.5b": Model("OpenMath-Nemotron-1.5B",
                           "nvidia/OpenMath-Nemotron-1.5B", "small", 1536),
    "r1d-1.5b": Model("DeepSeek-R1-Distill-Qwen-1.5B",
                      "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "small", 1536),
    "qwen3-8b": Model("Qwen3-8B", "Qwen/Qwen3-8B", "large", 4096),
    "nemotron-7b": Model("OpenMath-Nemotron-7B", "nvidia/OpenMath-Nemotron-7B", "large", 3584),
    "r1d-7b": Model("DeepSeek-R1-Distill-Qwen-7B",
                    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "large", 3584),
    "skywork-7b": Model("Skywork-OR1-Math-7B", "Skywork/Skywork-OR1-Math-7B", "large", 3584),
}

_SHARED = ["aime2024", "aime2025", "aime2026", "hmmt2024", "hmmt2025", "hmmt2026", "rimo_n"]
BENCHMARKS = {
    "small": sorted(_SHARED + ["beyondaime", "olymmath_easy", "omni_math_L7", "omni_math_L8"]),
    "large": sorted(_SHARED + ["amo_bench", "olymmath_hard", "omni_math_L8", "omni_math_L9"]),
}

# How the per-benchmark tables group datasets (Appendix D).
FAMILIES = {
    "AIME": ["aime2024", "aime2025", "aime2026"],
    "HMMT": ["hmmt2024", "hmmt2025", "hmmt2026"],
    "BeyondAIME": ["beyondaime"],
    "AMO-Bench": ["amo_bench"],
    "OlymMATH (Easy)": ["olymmath_easy"],
    "OlymMATH (Hard)": ["olymmath_hard"],
    "Omni-MATH": ["omni_math_L7", "omni_math_L8", "omni_math_L9"],
    "RIMO-N": ["rimo_n"],
}

METHODS = {"random": "Random (Pass@k)", "linear_probe": "Linear Probe",
           "repexp": "RepExp", "pktp": "PKTP"}


def benchmarks_for(tag: str) -> list[str]:
    if tag not in MODELS:
        raise KeyError(f"unknown model {tag!r}; choose from {list(MODELS)}")
    return BENCHMARKS[MODELS[tag].tier]
