"""Tent / SAR / READ / TCR for text-to-image retrieval, on the same model.

Ported from the TCR release (github.com/XLearning-SCU/2025-ICLR-TCR,
Apache-2.0; models/tta_baselines, models/clip_reid_tta.py, losses.py): batches
of 64 shuffled captions, LayerNorm affine weights of the text transformer, AdamW
lr 3e-4 wd 1e-4, frozen gallery.

  --epochs 1   TCR's online protocol: one pass, 3 updates per batch, and each
               batch is scored right after its last update ("online")
  --epochs N   BalTTA's budget: N passes, 1 update per batch, all captions
               re-encoded by the final model ("final_model")

Run inside IRRA_UATTA/ (see the README):
    python -m baltta.baselines CFG OUT_JSON [--methods tcr] [--seeds 42,43,44]
"""
import argparse
import copy
import json
import time

import torch
import torch.nn.functional as F

from baltta.irra import Target, seed_all
from baltta.metrics import hubness, retrieval_metrics
from baltta.ot import sinkhorn

METHODS = ("tent", "sar", "read", "tcr")
BATCH_SIZE, LR, WEIGHT_DECAY = 64, 3e-4, 1e-4
ONLINE_STEPS = 3
TEMPERATURE = dict(tcr=0.02, tent=1e-4, sar=1e-4, read=1e-4)  # TCR's default / its ReID value for the others
CON_RATIO, UNI_T, QUEUE_UPDATES = 0.3, 0.1, 10  # TCR
SAR_KEEP, SAR_RESET = 0.40, 0.2
EVAL_EPOCHS = (1, 2, 5, 10, 15, 20, 25, 30)


def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


class SAM(torch.optim.Optimizer):
    """Sharpness-aware minimisation (github.com/davda54/sam, MIT), as vendored by TCR."""

    def __init__(self, params, base_optimizer, rho=0.05, **kw):
        super().__init__(params, dict(rho=rho, **kw))
        self.base_optimizer = base_optimizer(self.param_groups, **kw)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self):
        norm = torch.norm(torch.stack([p.grad.norm(2) for g in self.param_groups for p in g["params"]
                                       if p.grad is not None]), 2)
        for g in self.param_groups:
            scale = g["rho"] / (norm + 1e-12)
            for p in g["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                p.add_(p.grad * scale.to(p))
        self.zero_grad()

    @torch.no_grad()
    def second_step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        self.zero_grad()


def tent_loss(logits):
    return entropy(logits).mean(0)


def read_loss(logits):
    p_sum = logits.softmax(-1).sum(-2)
    balance = -(p_sum.softmax(0) * p_sum.log_softmax(0)).sum()
    p_max = logits.softmax(-1).max(-1)[0]
    return (-p_max * p_max.log()).mean() - balance


def modality_gap(a, b):
    return torch.norm(F.normalize(a).mean(0) - F.normalize(b).mean(0), p=2)


class TCR:
    """TCR's loss with its queue of reliable query-candidate pairs."""

    def __init__(self, temperature):
        self.temperature = temperature
        self.queue = []

    @torch.no_grad()
    def update_queue(self, q, g):
        score = 2 * torch.norm(q - g, dim=1) - torch.norm(q - q.mean(0), dim=1) - torch.norm(g - g.mean(0), dim=1)
        ent = entropy(q @ g.t() / self.temperature)
        for i in torch.argsort(score)[:int(CON_RATIO * len(q))]:
            self.queue.append((score[i].item(), q[i].detach(), g[i].detach(), ent[i].detach()))
        if len(self.queue) >= BATCH_SIZE:
            self.queue = sorted(self.queue, key=lambda x: x[0])[:BATCH_SIZE]

    def loss(self, q, gallery, sim, update):
        g = gallery[sim.argmax(1)]
        if update:
            self.update_queue(q, g)
        _, queue_q, queue_g, queue_ent = zip(*self.queue)
        margin = modality_gap(torch.stack(queue_q), torch.stack(queue_g))
        threshold = torch.stack(queue_ent).max()
        ent = entropy(q @ g.t() / self.temperature)
        weight = torch.clamp(1.0 - ent.detach() / (threshold + 1e-3), min=0)
        reliable = ent.mul(weight)[ent <= threshold].mean(0)
        uniformity = torch.exp(-torch.norm(q - q.mean(0), dim=1) * UNI_T).mean()
        gap = (modality_gap(q, g) - margin) ** 2
        return reliable + uniformity + gap


def sar_step(target, tokens, logits, opt, ema, temperature):
    """One SAR update; returns the moving average of its second loss."""
    ent = entropy(logits)
    threshold = torch.topk(ent, max(1, int(len(ent) * SAR_KEEP)), largest=False)[0][-1]
    keep = ent <= threshold
    ent[keep].mean(0).backward()
    opt.first_step()
    ent = entropy(target.encode_text(tokens) @ target.gallery.t() / temperature)[keep]
    ent = ent[ent < threshold]
    loss = ent.mean(0) if len(ent) else ent.sum() * 0
    if not torch.isnan(loss):
        ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
    loss.backward()
    opt.second_step()
    return ema


def evaluate(target, full=False):
    """Retrieval metrics of the current model on all captions; `full` adds
    BalTTA's training-free OT rerank and the hubness of the gallery."""
    S = target.scores()
    ids = target.query_ids, target.gallery_ids
    result = retrieval_metrics(S, *ids)
    if full:
        P = sinkhorn(S)
        result.update(ot=retrieval_metrics(torch.log(P + 1e-30), *ids),
                      hub_cos=hubness(S.argmax(1), S.shape[1]), hub_ot=hubness(P.argmax(1), S.shape[1]))
    return result


def run(target, method, seed, epochs):
    steps = ONLINE_STEPS if epochs == 1 else 1
    temperature = TEMPERATURE[method]
    seed_all(seed)
    params = target.reset()
    if method == "sar":
        opt = SAM(params, torch.optim.AdamW, lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    opt_state = copy.deepcopy(opt.state_dict())
    tcr = TCR(temperature)
    ema, resets, history = None, 0, []
    online = torch.full((len(target.captions), len(target.gallery)), -100.0, device=target.gallery.device)
    loader = target.caption_loader(BATCH_SIZE, seed)
    start = time.time()
    for epoch in range(1, epochs + 1):
        target.model.train()
        for b, (idx, _, tokens) in enumerate(loader):
            for step in range(steps):
                text = target.encode_text(tokens)
                sim = text @ target.gallery.t()
                logits = sim / temperature
                if method == "sar":
                    ema = sar_step(target, tokens, logits, opt, ema, temperature)
                    if ema is not None and ema < SAR_RESET:
                        target.model.load_state_dict(target.source_state)
                        opt.load_state_dict(opt_state)
                        ema, resets = None, resets + 1
                    continue
                if method == "tent":
                    loss = tent_loss(logits)
                elif method == "read":
                    loss = read_loss(logits)
                else:
                    loss = tcr.loss(text, target.gallery, sim,
                                    update=epoch == 1 and b < QUEUE_UPDATES and step == 0)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch == 1:
                online[idx.to(online.device)] = sim.detach()
        if epoch in EVAL_EPOCHS or epoch == epochs:
            history.append(dict(epoch=epoch, **evaluate(target, full=epoch == epochs)))
            print(method, seed, history[-1], flush=True)
    result = dict(online=retrieval_metrics(online, target.query_ids, target.gallery_ids),
                  final_model=history[-1], history=history, seconds=time.time() - start)
    if method == "sar":
        result["resets"] = resets
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cfg", help="IRRA_UATTA tta config of the target dataset")
    parser.add_argument("out", help="output JSON")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--drop", type=float, default=0.0, help="fraction of test captions to drop")
    parser.add_argument("--drop-seed", type=int, default=0)
    args = parser.parse_args()
    methods = args.methods.split(",")
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        parser.error(f"unknown methods {unknown}; choose from {list(METHODS)}")

    target = Target(args.cfg, args.drop, args.drop_seed)
    results = {"zero-shot": evaluate(target, full=True), "epochs": args.epochs, "drop": args.drop}
    print("zero-shot", results["zero-shot"], flush=True)
    for method in methods:
        for seed in [int(s) for s in args.seeds.split(",")]:
            results[f"{method}/seed{seed}"] = run(target, method, seed, args.epochs)
            with open(args.out, "w") as f:  # after every run, so a timeout keeps what finished
                json.dump(results, f, indent=1)
    print("->", args.out, flush=True)


if __name__ == "__main__":
    main()
