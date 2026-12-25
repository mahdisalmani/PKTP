"""PKTP: Pass@k Thought Pruning.

    from pktp import QualityModel

    model = QualityModel.fit(H_train, y_train)      # [M, N, d], [M, N]
    order = model.select(H_pool, k=16)              # nested: order[:4] is the k=4 answer
"""
from pktp.model import QualityModel
from pktp.selection import linear_probe_order, pktp_order, repexp_order

__version__ = "0.1.0"
__all__ = ["QualityModel", "pktp_order", "linear_probe_order", "repexp_order", "__version__"]
