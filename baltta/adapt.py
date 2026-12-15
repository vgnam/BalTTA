"""BalTTA: offline adaptation of the text encoder on unlabeled test captions.

Every epoch, with the gallery features frozen:
  E-step  encode all captions, solve a balanced Sinkhorn plan between captions
          and images, take each caption's best image as a hard pseudo-label and
          keep the most confident captions;
  M-step  one shuffled pass of cross-entropy over the captions that updates only
          the LayerNorms of the text transformer.
The last epoch is reported; no epoch is selected on the test set.

Run inside IRRA_UATTA/ (see the README):
    python -m baltta.adapt CFG OUT_JSON [--configs NAMES] [--seeds 42,43,44]
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from baltta.irra import Target, seed_all
from baltta.metrics import hubness, retrieval_metrics
from baltta.ot import EPS, sinkhorn

BATCH_SIZE, LR, WEIGHT_DECAY = 64, 3e-4, 1e-4

# target: ot_hard (argmax of the plan), ot (the plan itself, soft) or greedy_hard
#         (argmax of the similarities, i.e. no balancing)
# keep:   share of the captions, most confident first, that enter the loss
# tau:    temperature of the cross-entropy
# eps:    Sinkhorn regularisation, for the pseudo-labels and the OT rerank
# uot:    weight of the relaxed image marginal (unbalanced OT)
DEFAULT = "hard_keep0.6_tau0.05"
CONFIGS = {
    DEFAULT: dict(target="ot_hard", keep=0.6, tau=0.05),
    "greedy_hard_keep0.6_tau0.05": dict(target="greedy_hard", keep=0.6, tau=0.05),
    "soft_keep0.6_tau0.05": dict(target="ot", keep=0.6, tau=0.05),
    "hard_keep0.4_tau0.05": dict(target="ot_hard", keep=0.4, tau=0.05),
    "hard_keep0.8_tau0.05": dict(target="ot_hard", keep=0.8, tau=0.05),
    "hard_keep1.0_tau0.05": dict(target="ot_hard", keep=1.0, tau=0.05),
    "hard_keep0.6_tau0.02": dict(target="ot_hard", keep=0.6, tau=0.02),
    "hard_keep0.6_tau0.1": dict(target="ot_hard", keep=0.6, tau=0.1),
    "hard_eps0.02": dict(target="ot_hard", keep=0.6, tau=0.05, eps=0.02),
    "hard_eps0.1": dict(target="ot_hard", keep=0.6, tau=0.05, eps=0.1),
    "uot0.2": dict(target="ot_hard", keep=0.6, tau=0.05, uot=0.2),
}


@torch.no_grad()
def pseudo_labels(S, cfg):
    """E-step: targets (Q, G), a 0/1 weight per caption and the label indices."""
    eps = cfg.get("eps", EPS)
    if cfg["target"].startswith("greedy"):
        targets = (S / eps).softmax(1)
    else:
        targets = sinkhorn(S, eps, uot=cfg.get("uot")) * len(S)
    confidence, labels = targets.max(1)
    if cfg["target"].endswith("hard"):
        targets = F.one_hot(labels, S.shape[1]).float()
    if cfg["keep"] < 1:
        weights = (confidence >= confidence.quantile(1 - cfg["keep"])).float()
    else:
        weights = torch.ones_like(confidence)
    return targets, weights, labels


def adaptation_loss(text, gallery, targets, weights, tau):
    """M-step: cross-entropy to the pseudo-labels, averaged over the kept captions."""
    ce = -(targets * (text @ gallery.t() / tau).log_softmax(1)).sum(1)
    return (ce * weights).sum() / weights.sum().clamp(min=1)


def report(S, target, eps=EPS, uot=None, image_marginal=None):
    """Metrics of BalTTA-cos (ranking by S) and BalTTA-OT (ranking by the plan)."""
    torch.cuda.synchronize()
    start = time.time()
    P = sinkhorn(S, eps, uot=uot, image_marginal=image_marginal)
    torch.cuda.synchronize()
    seconds = time.time() - start
    ids = target.query_ids, target.gallery_ids
    labels = P.argmax(1)
    return dict(cos=retrieval_metrics(S, *ids), ot=retrieval_metrics(torch.log(P + 1e-30), *ids),
                ot_pair_precision=(ids[1][labels] == ids[0]).float().mean().item() * 100,
                hub_cos=hubness(S.argmax(1), S.shape[1]), hub_ot=hubness(labels, S.shape[1]),
                sinkhorn_seconds=seconds)


def adapt(target, S, cfg, seed, epochs, name=""):
    """One BalTTA run from the source model, whose similarities are S."""
    seed_all(seed)
    opt = torch.optim.AdamW(target.reset(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = target.caption_loader(BATCH_SIZE, seed)
    history, previous = [], None
    for epoch in range(1, epochs + 1):
        targets, weights, labels = pseudo_labels(S, cfg)
        # diagnostics only: neither value influences the adaptation
        kept = weights.bool()
        correct = target.gallery_ids[labels[kept]] == target.query_ids[kept]
        stats = dict(kept_precision=correct.float().mean().item() * 100)
        if previous is not None:
            stats["label_change"] = (labels != previous).float().mean().item() * 100
        previous = labels

        target.model.train()
        total = 0.0
        for idx, _, tokens in loader:
            idx = idx.to(S.device)
            loss = adaptation_loss(target.encode_text(tokens), target.gallery, targets[idx], weights[idx], cfg["tau"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        S = target.scores()
        history.append(dict(report(S, target, cfg.get("eps", EPS), cfg.get("uot")),
                            epoch=epoch, loss=total / len(loader), **stats))
        print(name, seed, history[-1], flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cfg", help="IRRA_UATTA tta config of the target dataset")
    parser.add_argument("out", help="output JSON; zero-shot features go next to it")
    parser.add_argument("--configs", default=DEFAULT, help="comma-separated names from CONFIGS")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--drop", type=float, default=0.0, help="fraction of test captions to drop")
    parser.add_argument("--drop-seed", type=int, default=0)
    args = parser.parse_args()
    names = args.configs.split(",")
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        parser.error(f"unknown configs {unknown}; choose from {list(CONFIGS)}")

    target = Target(args.cfg, args.drop, args.drop_seed)
    text = target.encode_captions()
    S0 = text @ target.gallery.t()
    np.savez(args.out.replace(".json", "_zeroshot.npz"), txt_feat=text.cpu().numpy(),
             img_feat=target.gallery.cpu().numpy(), qid=target.query_ids.cpu().numpy(),
             gid=target.gallery_ids.cpu().numpy())

    counts = target.caption_counts
    results = {"zero-shot": report(S0, target), "eps": EPS, "epochs": args.epochs, "drop": args.drop,
               "images_without_captions_%": float((counts == 0).mean() * 100),
               "caption_count_cv": float(counts.std() / counts.mean())}
    print("zero-shot", results["zero-shot"], flush=True)
    if args.drop > 0:
        # training-free rerank with a relaxed image marginal, or with the true
        # caption counts as the marginal (an oracle: it uses annotations)
        for uot in (0.05, 0.2, 1.0):
            results[f"zero-shot_uot{uot}"] = report(S0, target, uot=uot)
        oracle = torch.as_tensor((counts + 1e-6) / (counts + 1e-6).sum(), device=S0.device, dtype=torch.float32)
        results["zero-shot_oracle_counts"] = report(S0, target, image_marginal=oracle)

    for name in names:
        for seed in [int(s) for s in args.seeds.split(",")]:
            start = time.time()
            history = adapt(target, S0, CONFIGS[name], seed, args.epochs, name)
            results[f"{name}/seed{seed}"] = dict(cfg=CONFIGS[name], final=history[-1], history=history,
                                                 seconds=time.time() - start)
            with open(args.out, "w") as f:  # after every run, so a timeout keeps what finished
                json.dump(results, f, indent=1)
    print("->", args.out, flush=True)


if __name__ == "__main__":
    main()
