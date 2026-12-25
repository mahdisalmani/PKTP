<div align="center">

# PKTP: Pass@k Thought Pruning

### ICLR 2027

Mahdi Salmani, Adel Javanmard, Devansh Gupta, and Meisam Razaviyayn

**University of Southern California**

**Stop most rollouts early. Keep the *k* that are most likely to solve the problem together.**

[![arXiv](https://img.shields.io/badge/arXiv-2610.31667-b31b1b)](https://arxiv.org/abs/2610.31667)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2a6fb8)](pyproject.toml)
[![Agent ready](https://img.shields.io/badge/agents-AGENTS.md-2f8f5b)](AGENTS.md)

[Paper](https://arxiv.org/abs/2610.31667) ·
[Interactive demo](https://mahdisalmani.github.io/PKTP/) ·
[Data](https://huggingface.co/datasets/salmanis/PKTP-embeddings) ·
[Results](docs/RESULTS.md) ·
[Reproduce](docs/REPRODUCING.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Three maps of the same 128 partial rollouts, showing which 4 are kept by Linear Probe, RepExp and PKTP" src="docs/assets/hero-light.svg" width="900">
</picture>

<sub>Example: a real held-out problem (AIME 2025, DeepSeek-R1-Distill-Qwen-1.5B).</sub>

</div>

Sampling many solutions and hoping one is right works, but finishing all of them is expensive. PKTP
reads only the first tokens of each rollout and decides which *k* to finish.

- **Ranking by quality** keeps near-copies, which are all wrong together when the probe is wrong.
- **Maximizing diversity** spends the budget on outliers.
- **PKTP optimizes pass@k itself**: the probability that at least one kept rollout is correct. One
  objective, trained once, and a single greedy pass answers every *k*.

## Quick start

```bash
git clone https://github.com/mahdisalmani/PKTP && cd PKTP
pip install -e .
python examples/quickstart.py                  # synthetic data, a few seconds on a laptop
pktp table results/paper/T4000_N128/*.json     # the paper's main table, no data needed
```

Use it on your own model:

```python
from pktp import QualityModel

# H_train: hidden states of N partial rollouts for each of M questions   [M, N, d]
# y_train: did each rollout end up correct?                              [M, N]
model = QualityModel.fit(H_train, y_train)

order = model.select(H_pool, k=16)     # which rollouts to finish, best first
keep = order[:4]                       # picks are nested: this is already the k = 4 answer
```

## Results

Gain in pass@k (points) over keeping *k* random rollouts, N = 128 rollouts cut at T = 4,000 tokens.
Bands are one standard error over 20 repetitions of 8-fold cross-validation.

![Gain in pass@k over random pruning on eight models](docs/assets/gains.png)

The advantage is largest at moderate *k*. Every number, by model and by benchmark, is in
[docs/RESULTS.md](docs/RESULTS.md).

## Reproduce the paper

```mermaid
flowchart LR
    A[problems] --> B[generate<br/>128 rollouts each] --> C[judge<br/>Qwen3-32B] --> D[embed<br/>EMA hidden states]
    D --> E[pktp cv] --> F[pktp check]
    subgraph GPUs
    B
    C
    D
    end
    subgraph CPU
    E
    F
    end
```

| You have | Run | You get |
|:--|:--|:--|
| nothing | `pktp table results/paper/T4000_N128/*.json --by-benchmark` | every table, from the stored runs |
| nothing | `pktp figures` | the result figures |
| the [embeddings](https://huggingface.co/datasets/salmanis/PKTP-embeddings) | `pktp cv --workers 8 && pktp check results/runs/T4000_N128/*.json` | a fresh run, compared cell by cell |
| GPUs | [docs/REPRODUCING.md](docs/REPRODUCING.md) | everything from scratch |

Random, Linear Probe and PKTP are deterministic on CPU and reproduce our stored runs.

## Let an agent do it

The repository ships instructions, skills and project memory for coding agents. Open it in Claude
Code, Codex or any tool that reads `AGENTS.md`, and ask:

> Reproduce the Qwen3-0.6B row of the main table and tell me whether it matches the paper.

| Skill | For |
|:--|:--|
| [`reproduce-paper`](.claude/skills/reproduce-paper/SKILL.md) | tables, figures and checks from embeddings |
| [`run-pipeline`](.claude/skills/run-pipeline/SKILL.md) | rollouts, judging and embeddings on GPUs |
| [`prune-your-model`](.claude/skills/prune-your-model/SKILL.md) | PKTP on a new model or dataset |
| [`extend-experiments`](.claude/skills/extend-experiments/SKILL.md) | new baselines and ablations, evaluated fairly |

Practical notes are in [docs/memory](docs/memory/MEMORY.md).

## Code map

| File | What is in it |
|:--|:--|
| [`surrogate.py`](src/pktp/surrogate.py) | the closed-form likelihood |
| [`selection.py`](src/pktp/selection.py) | PKTP, Linear Probe and RepExp, as pick orders |
| [`model.py`](src/pktp/model.py) | training, and the `QualityModel` you use |
| [`crossval.py`](src/pktp/crossval.py) | the evaluation protocol |
| [`pipeline/`](src/pktp/pipeline) | problems, generation, judging, embedding |
| [`registry.py`](src/pktp/registry.py) | models, benchmarks, constants |

## Citation

```bibtex
@inproceedings{salmani2027pktp,
  title     = {Direct Pass@$k$ Optimization for Thought Pruning: Balancing Quality and Diversity in Test-Time Reasoning},
  author    = {Salmani, Mahdi and Javanmard, Adel and Gupta, Devansh and Razaviyayn, Meisam},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  note      = {arXiv:2610.31667}
}
```

Code is under the [MIT license](LICENSE). Benchmarks and model weights keep their own licenses.
