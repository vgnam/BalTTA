"""Entropic optimal transport between captions (rows) and gallery images (columns)."""
import math

import torch

EPS = 0.05  # entropic regularisation used for the pseudo-labels and the rerank


@torch.no_grad()
def log_sinkhorn(S, eps=EPS, iters=200, image_marginal=None, uot=None):
    """Log-domain Sinkhorn on the similarities S (Q, G); returns log P.

    The caption marginal is uniform. The image marginal is uniform unless
    `image_marginal` is given. It is enforced exactly, or, with `uot` set, only
    softly through a KL penalty of that weight (unbalanced OT).
    """
    Q, G = S.shape
    K = S / eps
    if image_marginal is None:
        log_b = torch.full((G,), -math.log(G), device=S.device)
    else:
        log_b = torch.log(image_marginal)
    damping = 1.0 if uot is None else uot / (uot + eps)
    u, v = torch.zeros(Q, device=S.device), torch.zeros(G, device=S.device)
    for _ in range(iters):
        u = -math.log(Q) - torch.logsumexp(K + v[None], 1)
        v = damping * (log_b - torch.logsumexp(K + u[:, None], 0))
    return K + u[:, None] + v[None]


def sinkhorn(S, eps=EPS, iters=200, image_marginal=None, uot=None):
    """Transport plan P (Q, G); sums to 1 when the image marginal is exact."""
    return torch.exp(log_sinkhorn(S, eps, iters, image_marginal, uot))
