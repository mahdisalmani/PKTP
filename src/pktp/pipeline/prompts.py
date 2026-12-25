"""The generation prompt, shared by generate.py and embed.py (they must agree exactly)."""

INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def chat(tokenizer, text: str, thinking: bool) -> str:
    # Templates without a thinking switch simply ignore the extra variable.
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


def solve_prompt(tokenizer, question: str) -> str:
    return chat(tokenizer, question + INSTRUCTION, thinking=True)
