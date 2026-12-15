"""Pseudo-label precision and hubness against the gallery size, greedy argmax vs
balanced OT, on saved zero-shot features (no training).

For each size n, n gallery images are drawn at random (3 draws) and only their
captions are kept, so the captions-per-image ratio does not change with n.

usage: python -m baltta.analysis.gallery_size ZEROSHOT_NPZ OUT_JSON
"""
import json
import sys

import numpy as np
import torch

from baltta.metrics import hubness
from baltta.ot import EPS, sinkhorn

KEEP = 0.6  # BalTTA's share of kept captions
SIZES = (500, 1000, 2000, 5000, 10000, 19848)
DRAWS = (0, 1, 2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def summary(confidence, labels, query_ids, gallery_ids):
    correct = (gallery_ids[labels] == query_ids).float()
    kept = confidence >= confidence.quantile(1 - KEEP)
    return dict(precision_all=correct.mean().item() * 100, precision_keep=correct[kept].mean().item() * 100,
                **hubness(labels, len(gallery_ids)))


@torch.no_grad()
def main():
    npz, out = sys.argv[1:]
    z = np.load(npz)
    text = torch.as_tensor(z["txt_feat"], dtype=torch.float32, device=DEVICE)
    gallery = torch.as_tensor(z["img_feat"], dtype=torch.float32, device=DEVICE)
    query_ids = torch.as_tensor(z["qid"], device=DEVICE)
    gallery_ids = torch.as_tensor(z["gid"], device=DEVICE)
    # captions are stored image by image; an equal number per image gives the
    # caption -> image map without reading the annotations
    assert len(text) % len(gallery) == 0, "needs an equal number of captions per image"
    caption_image = torch.arange(len(gallery), device=DEVICE).repeat_interleave(len(text) // len(gallery))

    results = []
    for n in (n for n in SIZES if n <= len(gallery)):
        for draw in DRAWS:
            images = torch.as_tensor(np.random.RandomState(draw).permutation(len(gallery))[:n], device=DEVICE)
            drawn = torch.zeros(len(gallery), dtype=torch.bool, device=DEVICE)
            drawn[images] = True
            captions = drawn[caption_image].nonzero()[:, 0]
            S = text[captions] @ gallery[images].T
            ids = query_ids[captions], gallery_ids[images]
            results.append(dict(n=n, draw=draw, captions=len(captions),
                                greedy=summary(*(S / EPS).softmax(1).max(1), *ids),
                                ot=summary(*sinkhorn(S).max(1), *ids)))
            print(json.dumps(results[-1]), flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
