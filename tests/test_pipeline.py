"""File handling of generate and judge, with a stand-in for vLLM."""
import json
import sys
from types import SimpleNamespace as NS

import pytest

from pktp.pipeline import generate, judge, problems_path, rollouts_path

MODEL, BENCHMARK = "qwen3-0.6b", "aime2024"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """Two problems in an empty working directory; `engine.calls` lists the seeds that were run."""
    calls = []

    class LLM:
        fail_after = None

        def __init__(self, **_):
            pass

        def generate(self, prompts, sampling):
            if LLM.fail_after is not None and len(calls) >= LLM.fail_after:
                raise RuntimeError("crash")
            calls.append(getattr(sampling, "seed", "judge"))
            return [NS(outputs=[NS(text="\\boxed{YES}", token_ids=[1])
                                for _ in range(getattr(sampling, "n", 1))]) for _ in prompts]

    tokenizer = NS(from_pretrained=lambda _: NS(
        apply_chat_template=lambda messages, **_: messages[-1]["content"]))
    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=LLM, SamplingParams=lambda **kw: NS(**kw)))
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=tokenizer))
    monkeypatch.chdir(tmp_path)
    generate.write_jsonl(problems_path(BENCHMARK), [
        {"problem_id": f"p{i}", "question": "1+1?", "gold_answer": "2"} for i in range(2)])
    return NS(calls=calls, LLM=LLM)


def run(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", ["x", MODEL, BENCHMARK, *args])
    module.main()


def keys():
    records = [json.loads(line) for line in rollouts_path(MODEL, BENCHMARK).open()]
    return sorted((r["problem_id"], r["rollout_idx"]) for r in records)


EVERYTHING = [(p, i) for p in ("p0", "p1") for i in range(128)]


def test_resumes_after_a_crash_without_repeating_work(engine, monkeypatch):
    engine.LLM.fail_after = 2
    with pytest.raises(RuntimeError):
        run(monkeypatch, generate)
    with rollouts_path(MODEL, BENCHMARK).open("a") as file:
        file.write('{"problem_id": "p0", "rollo')                      # a half-written line
    engine.LLM.fail_after = None
    run(monkeypatch, generate)
    assert engine.calls == [0, 32, 64, 96]
    assert keys() == EVERYTHING


def test_shards_merge_into_the_full_set(engine, monkeypatch):
    run(monkeypatch, generate, "--shard", "0/2")
    with pytest.raises(SystemExit, match="not merging"):
        run(monkeypatch, generate, "--merge")
    run(monkeypatch, generate, "--shard", "1/2")
    run(monkeypatch, generate, "--merge")
    assert sorted(engine.calls) == [0, 32, 64, 96]
    assert keys() == EVERYTHING


def test_a_trial_never_touches_finished_rollouts(engine, monkeypatch):
    run(monkeypatch, generate)
    before = rollouts_path(MODEL, BENCHMARK).read_bytes()
    run(monkeypatch, generate, "--limit", "1", "--rollouts", "32", "--max-tokens", "64")
    assert rollouts_path(MODEL, BENCHMARK).read_bytes() == before


def test_judge_grades_once(engine, monkeypatch):
    run(monkeypatch, generate)
    run(monkeypatch, judge)
    run(monkeypatch, judge)
    assert engine.calls.count("judge") == 1
    records = generate.read_jsonl(rollouts_path(MODEL, BENCHMARK))
    assert len(records) == 256 and all(r["validation"]["valid"] is True for r in records)


@pytest.mark.parametrize("text, answer", [
    ("so \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("\\boxed{1}</think> it is \\boxed{2}", "2"),
    ("\\boxed{3}</think> done", "3"),
    ("no box", "no box")])
def test_final_answer(text, answer):
    assert judge.final_answer(text) == answer
