"""Robustness of the balance assumption, on saved zero-shot features (no training).

Captions are dropped at random, so gallery images end up with unequal caption
counts (some with none). Compares the retrieval and the pseudo-label precision of
  - greedy argmax,
  - balanced OT (uniform image marginal, as in BalTTA),
  - unbalanced OT (the image marginal only softly enforced),
  - oracle OT (image marginal set to the true caption counts),
and the label precision under the confidence measures of TCR and UATTA. The
gallery always keeps all images; identities are used only by the metrics.

usage: python -m baltta.analysis.imbalance --data rstp --npz baltta_rstp_zeroshot.npz
"""
import argparse
import json

import numpy as np
import torch

from baltta.metrics import retrieval_metrics
from baltta.ot import EPS, log_sinkhorn

KEEP = 0.6  # BalTTA's share of kept captions
ITERS = 300
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def caption_to_image(data, num_captions, num_images, annotations):
    """Image index of each test caption; captions are stored image by image."""
    if data == "rstp":
        assert num_captions == 2 * num_images
        return torch.arange(num_captions, device=DEVICE) // 2
    with open(annotations) as f:
        counts = [len(a["captions"]) for a in json.load(f) if a["split"] == "test"]
    assert len(counts) == num_images and sum(counts) == num_captions, (len(counts), sum(counts))
    return torch.repeat_interleave(torch.arange(num_images, device=DEVICE), torch.as_tensor(counts, device=DEVICE))


def label_precision(labels, confidence, query_ids, gallery_ids):
    """Precision (%) of the KEEP share of labels with the highest confidence."""
    kept = confidence >= confidence.quantile(1 - KEEP)
    return (gallery_ids[labels[kept]] == query_ids[kept]).float().mean().item() * 100


def tcr_confidence(S, temperature=0.02):
    """TCR's reliability of a query: negative entropy of softmax(S / 0.02)."""
    logits = S / temperature
    return logits.softmax(1).mul(logits.log_softmax(1)).sum(1)


def uatta_confidence(S, data, k_select=5, k_test=128):
    """UATTA's reliability (IRRA_UATTA/tta/utils.py with its config per dataset):
    minus the uncertainty, and -inf for queries its selection leaves out.
    CUHK-PEDES selects all queries, RSTPReid those with a mutual top-5 match."""
    q = torch.arange(len(S), device=S.device)
    t2i, t2i_idx = S.topk(k_test, 1)
    i2t, i2t_idx = S.t().topk(k_test, 1)
    forward = t2i.softmax(1)[:, 0]
    top1 = t2i_idx[:, 0]
    backward = (i2t.softmax(1)[top1] * (i2t_idx[top1] == q[:, None])).sum(1)
    mean = (forward + backward) / 2
    if data == "cuhk":
        return -torch.exp(1 - mean)
    uncertainty = torch.exp((forward - backward).abs() / mean)
    mutual = (S.t().topk(k_select, 1)[1][S.topk(k_select, 1)[1]] == q[:, None, None]).any(2).any(1)
    return torch.where(mutual, -uncertainty, torch.full_like(uncertainty, -float("inf")))


def run(text, gallery, query_ids, gallery_ids, counts, args):
    S = text @ gallery.T
    counts = counts.float()
    methods = {"cosine (greedy)": (S / args.eps).log_softmax(1), "balanced OT": log_sinkhorn(S, args.eps, ITERS)}
    for uot in args.uot:
        methods[f"unbalanced OT {uot}"] = log_sinkhorn(S, args.eps, ITERS, uot=uot)
    oracle = (counts + 1e-6) / (counts + 1e-6).sum()
    methods["oracle OT (true counts)"] = log_sinkhorn(S, args.eps, ITERS, image_marginal=oracle)

    result = {"empty_images_%": (counts == 0).float().mean().item() * 100,
              "count_cv": (counts.std() / counts.mean()).item()}
    for name, scores in methods.items():
        metrics = retrieval_metrics(scores, query_ids, gallery_ids)
        confidence, labels = scores.max(1)
        result[name] = dict(R1=metrics["R1"], mAP=metrics["mAP"],
                            prec60=label_precision(labels, confidence, query_ids, gallery_ids))
    # TCR / UATTA: cosine ranking, with their own label reliability
    for name, confidence in (("TCR", tcr_confidence(S)), ("UATTA", uatta_confidence(S, args.data))):
        result[name] = dict(result["cosine (greedy)"],
                            prec60=label_precision(S.argmax(1), confidence, query_ids, gallery_ids))
    return result


def average(runs):
    def mean(values):
        return {k: mean([v[k] for v in values]) for k in values[0]} if isinstance(values[0], dict) \
            else float(np.mean(values))
    return mean(runs)


@torch.no_grad()
def main():
    def floats(s):
        return [float(x) for x in s.split(",")]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, choices=["rstp", "cuhk"])
    parser.add_argument("--npz", required=True, help="zero-shot features written by baltta.adapt")
    parser.add_argument("--annotations", default="data/CUHK-PEDES/reid_raw.json", help="only for --data cuhk")
    parser.add_argument("--drops", type=floats, default=[0.0, 0.3, 0.5])
    parser.add_argument("--seeds", type=int, default=3, help="number of random caption drops to average")
    parser.add_argument("--eps", type=float, default=EPS)
    parser.add_argument("--uot", type=floats, default=[0.01, 0.05, 0.2])
    parser.add_argument("--out")
    args = parser.parse_args()

    z = np.load(args.npz)
    text, gallery = (torch.nn.functional.normalize(torch.as_tensor(z[k], device=DEVICE).float(), dim=-1)
                     for k in ("txt_feat", "img_feat"))
    query_ids, gallery_ids = (torch.as_tensor(z[k], device=DEVICE).long() for k in ("qid", "gid"))
    caption_image = caption_to_image(args.data, len(text), len(gallery), args.annotations)
    results = {}
    for drop in args.drops:
        runs = []
        for seed in range(args.seeds):
            keep = (torch.rand(len(text), generator=torch.Generator().manual_seed(seed)) >= drop).to(DEVICE)
            counts = torch.bincount(caption_image[keep], minlength=len(gallery))
            runs.append(run(text[keep], gallery, query_ids[keep], gallery_ids, counts, args))
        results[str(drop)] = mean = average(runs)
        print(f"\n[{args.data}] drop={drop}: empty images {mean['empty_images_%']:.1f}%, "
              f"caption-count CV {mean['count_cv']:.2f}  (mean of {len(runs)} seeds)")
        for name, r in mean.items():
            if isinstance(r, dict):
                print(f"  {name:<26} R1 {r['R1']:6.2f}  mAP {r['mAP']:6.2f}  label prec@60% {r['prec60']:6.2f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
