"""The maths: closed forms against brute force, and fast greedy against the definition."""
import itertools

import pytest
import torch

from pktp import linear_probe_order, pktp_order, repexp_order
from pktp.model import QualityModel, cosine_gram
from pktp.surrogate import SURROGATES, log_prob


def pool(n=9, d=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    gram = cosine_gram(torch.randn(n, d, generator=g, dtype=torch.double))
    return torch.randn(n, generator=g, dtype=torch.double), gram


def log_fail(q, gram, chosen, surrogate):
    """log L~(S) straight from the definition."""
    index = torch.tensor(chosen)
    return log_prob(q[index], gram[index][:, index], -torch.ones(len(chosen)).double(), surrogate)


def test_moment_surrogate_is_exact_for_one_rollout():
    q = torch.linspace(-4, 4, 9).double()
    exact = torch.special.log_ndtr(-q / 2**0.5)
    ours = log_prob(q[:, None], torch.ones(9, 1, 1).double(), -torch.ones(9, 1).double(), "moment")
    assert torch.allclose(ours, exact, atol=1e-10)


@pytest.mark.parametrize("surrogate", SURROGATES)
def test_log_prob_matches_theorem_1_written_in_d_dimensions(surrogate):
    from pktp.surrogate import quadratic
    g = torch.Generator().manual_seed(1)
    H = torch.randn(6, 4, generator=g, dtype=torch.double) * 0.5
    q, c = torch.randn(6, generator=g).double(), torch.tensor([1, -1, -1, 1, 1, -1]).double()
    scale, slope, curvature = quadratic(q, c, (H**2).sum(1), surrogate)
    A = torch.eye(4).double() + H.T @ (curvature[:, None] * H)
    b = H.T @ slope
    expected = scale.sum() - 0.5 * torch.logdet(A) + 0.5 * b @ torch.linalg.solve(A, b)
    assert torch.allclose(log_prob(q, H @ H.T, c, surrogate), expected)


@pytest.mark.parametrize("surrogate,tolerance", [("moment", 0.02), ("taylor", 0.15)])
def test_surrogate_is_close_to_monte_carlo(surrogate, tolerance):
    g = torch.Generator().manual_seed(2)
    H = torch.randn(4, 6, generator=g, dtype=torch.double)
    H = H / H.norm(dim=1, keepdim=True)
    q = torch.randn(4, generator=g).double() * 0.5
    f = torch.randn(400_000, 6, generator=g, dtype=torch.double)
    exact = torch.special.log_ndtr(-(q + f @ H.T)).sum(1).exp().mean()
    ours = log_prob(q, H @ H.T, -torch.ones(4).double(), surrogate).exp()
    assert abs(ours - exact) < tolerance


@pytest.mark.parametrize("surrogate", SURROGATES)
@pytest.mark.parametrize("seed", range(5))
def test_fast_greedy_equals_greedy_by_definition(surrogate, seed):
    q, gram = pool(seed=seed)
    chosen = []
    for _ in range(6):
        rest = [j for j in range(len(q)) if j not in chosen]
        chosen.append(min(rest, key=lambda j: log_fail(q, gram, chosen + [j], surrogate).item()))
    assert pktp_order(q[None], gram[None], 6, surrogate)[0].tolist() == chosen


def test_taylor_greedy_meets_the_submodular_guarantee():
    """Theorem 2 of the paper: P~(greedy) >= (1 - 1/e) max P~."""
    for seed in range(5):
        q, gram = pool(seed=seed)
        fail = {s: log_fail(q, gram, list(s), "taylor").exp()
                for s in itertools.combinations(range(len(q)), 3)}
        greedy = tuple(sorted(pktp_order(q[None], gram[None], 3, "taylor")[0].tolist()))
        assert 1 - fail[greedy] >= (1 - 1 / 2.718281828) * (1 - min(fail.values()))


def test_uncorrelated_rollouts_reduce_to_the_linear_probe():
    q, _ = pool()
    eye = torch.eye(len(q)).double()[None]
    assert torch.equal(pktp_order(q[None], eye, 5), linear_probe_order(q[None], 5))


def test_a_duplicate_is_skipped():
    H = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]).double()
    q = torch.tensor([1.0, 0.99, 0.9]).double()
    assert linear_probe_order(q[None], 2)[0].tolist() == [0, 1]
    assert pktp_order(q[None], (H @ H.T)[None], 2)[0].tolist() == [0, 2]


def test_repexp_matches_its_definition():
    g = torch.Generator().manual_seed(3)
    H = torch.randn(10, 4, generator=g, dtype=torch.double)
    chosen = [2]
    for _ in range(5):
        A = torch.eye(4).double() + H[chosen].T @ H[chosen]
        bonus = (H * torch.linalg.solve(A, H.T).T).sum(1)
        bonus[chosen] = -1
        chosen.append(int(bonus.argmax()))
    assert repexp_order((H @ H.T)[None], 6, torch.tensor([2]))[0].tolist() == chosen


def test_model_learns_and_round_trips(tmp_path):
    g = torch.Generator().manual_seed(4)
    H = torch.randn(60, 16, 8, generator=g)
    y = (H[..., 0] + 0.3 * torch.randn(60, 16, generator=g) > 0).float()
    model = QualityModel.fit(H[:50], y[:50], epochs=60, lr=1e-2)
    assert y[50:].gather(1, model.select(H[50:], 1)).mean() > 0.8
    model.save(tmp_path / "m.pt")
    again = QualityModel.load(tmp_path / "m.pt")
    assert torch.equal(again.select(H[55], 5), model.select(H[55], 5))
    assert torch.equal(model.select(H[55], 5)[:3], model.select(H[55], 3))
