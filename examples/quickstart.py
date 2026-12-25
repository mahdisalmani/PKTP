"""PKTP on synthetic pools, in a few seconds on a CPU.

Each question has a few "approaches". Rollouts sharing an approach look alike and mostly succeed or
fail together, and a visible quality signal is only partly right. Ranking by quality then keeps many
copies of one approach; PKTP spreads its picks.
"""
import torch

from pktp import QualityModel, linear_probe_order

QUESTIONS, ROLLOUTS, DIM, APPROACHES = 500, 64, 32, 12


def make_pools(seed: int):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(QUESTIONS, APPROACHES, DIM, generator=g)
    approach = torch.randint(APPROACHES, (QUESTIONS, ROLLOUTS), generator=g)
    H = centers.gather(1, approach.unsqueeze(-1).expand(-1, -1, DIM))
    H = H + 0.3 * torch.randn(QUESTIONS, ROLLOUTS, DIM, generator=g)
    luck = torch.randn(QUESTIONS, APPROACHES, generator=g)              # invisible at pruning time
    score = 0.6 * centers[..., 0] + luck - 1.3
    return H, (score.gather(1, approach) > 0).float()


H, y = make_pools(seed=0)
model = QualityModel.fit(H, y)

H_test, y_test = make_pools(seed=1)
pktp = model.select(H_test, k=16)
by_quality = linear_probe_order(model.quality(H_test), 16)
random = torch.rand(y_test.shape, generator=torch.Generator().manual_seed(2)).argsort(1)

print("pass@k (%)       " + "".join(f"k={k:<6d}" for k in (1, 2, 4, 8, 16)))
for name, order in (("random", random), ("quality only", by_quality), ("PKTP", pktp)):
    solved = [100 * y_test.gather(1, order[:, :k]).amax(1).mean() for k in (1, 2, 4, 8, 16)]
    print(f"{name:16s} " + "".join(f"{s:<8.1f}" for s in solved))
