"""Retrieval and hubness metrics."""
import torch


@torch.no_grad()
def retrieval_metrics(scores, query_ids, gallery_ids, chunk=1024):
    """R1 / R5 / R10 / mAP / mINP (in %) of a (Q, G) score matrix.

    Same definitions as IRRA's `rank()`, computed in query chunks on the device
    of `gallery_ids`, so that the 19,848 x 19,848 ICFG-PEDES matrix fits.
    """
    device = gallery_ids.device
    cmc, ap, inp = [], [], []
    for s in range(0, len(scores), chunk):
        order = scores[s:s + chunk].to(device).argsort(1, descending=True)
        match = gallery_ids[order] == query_ids[s:s + chunk, None]
        hits = match.cumsum(1)
        cmc.append(hits[:, :10] > 0)
        rank = torch.arange(1, match.shape[1] + 1, device=device)
        ap.append(((hits / rank) * match).sum(1) / match.sum(1).clamp(min=1))
        last = match.shape[1] - 1 - match.flip(1).float().argmax(1)
        inp.append(hits.gather(1, last[:, None])[:, 0] / (last + 1.0))
    cmc = torch.cat(cmc).float().mean(0) * 100
    return dict(R1=cmc[0].item(), R5=cmc[4].item(), R10=cmc[9].item(),
                mAP=torch.cat(ap).mean().item() * 100, mINP=torch.cat(inp).mean().item() * 100)


@torch.no_grad()
def hubness(labels, num_images):
    """Hubness of a caption -> image assignment, from k = captions per image:
    share of images nobody picks (%), largest k, and skewness of k."""
    k = torch.bincount(labels, minlength=num_images).float()
    z = (k - k.mean()) / k.std().clamp(min=1e-8)
    return dict(unused=(k == 0).float().mean().item() * 100, max_k=int(k.max().item()),
                skew=z.pow(3).mean().item())
