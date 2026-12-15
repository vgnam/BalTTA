"""Target split and model set-up on top of UATTA's IRRA_UATTA code.

Must run with IRRA_UATTA/ as the working directory: `datasets`, `model` and
`utils` below are its packages.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader, Dataset

from datasets.bases import ImageDataset, TextDataset
from datasets.build import __factory as DATASETS
from datasets.build import build_transforms
from model import build_model
from utils.checkpoint import Checkpointer

DEVICE = "cuda"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Indexed(Dataset):
    """Prepends the item index, to look up a caption's pseudo-label."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return (i,) + tuple(self.dataset[i])


class Target:
    """Unlabeled test split of a dataset, the source model and the frozen gallery.

    `drop` removes that fraction of the captions at random, which leaves gallery
    images with unequal caption counts. The kept captions depend only on `drop`
    and `drop_seed`, so every method sees the same ones.
    """

    def __init__(self, cfg_path, drop=0.0, drop_seed=0):
        with open(cfg_path) as f:
            args = EasyDict(yaml.load(f, Loader=yaml.FullLoader))
        seed_all(42)
        dataset = DATASETS[args.dataset_name](root=args.root_dir)
        test = dataset.test

        # captions are stored image by image
        per_image = [len(a["captions"]) for a in dataset.test_annos]
        caption_image = np.repeat(np.arange(len(per_image)), per_image)
        assert len(caption_image) == len(test["captions"])
        keep = np.random.RandomState(drop_seed).rand(len(caption_image)) >= drop
        caption_pids = [p for p, k in zip(test["caption_pids"], keep) if k]
        captions = [c for c, k in zip(test["captions"], keep) if k]
        self.drop = drop
        self.caption_counts = np.bincount(caption_image[keep], minlength=len(per_image)).astype(np.float64)
        print(f"caption drop {drop}: {len(captions)}/{len(keep)} captions kept, "
              f"{(self.caption_counts == 0).mean() * 100:.1f}% images without captions", flush=True)
        self.captions = Indexed(TextDataset(caption_pids, captions, text_length=args.text_length))

        self.model = build_model(args, num_classes=len(dataset.train_id_container))
        Checkpointer(self.model).load(f=args.ckpt_dir)
        self.model.to(DEVICE).eval()
        self.source_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        transform = build_transforms(img_size=args.img_size, aug=False, is_train=False)
        images = DataLoader(ImageDataset(test["image_pids"], test["img_paths"], transform),
                            batch_size=256, num_workers=4)
        feats, pids = [], []
        with torch.no_grad(), torch.cuda.amp.autocast():
            for pid, image in images:
                feats.append(F.normalize(self.model.encode_image(image.to(DEVICE)), dim=-1))
                pids.append(pid)
        self.gallery = torch.cat(feats).float()
        self.gallery_ids = torch.cat(pids).to(DEVICE)
        self.query_ids = torch.as_tensor(caption_pids, device=DEVICE)

    def encode_text(self, tokens):
        with torch.cuda.amp.autocast():
            return F.normalize(self.model.encode_text(tokens.to(DEVICE)), dim=-1).float()

    @torch.no_grad()
    def encode_captions(self):
        """Features of all captions under the current model, left in eval mode."""
        self.model.eval()
        return torch.cat([self.encode_text(tokens) for _, _, tokens in
                          DataLoader(self.captions, batch_size=512, num_workers=4)])

    def scores(self):
        """Cosine similarities (captions, images) under the current model."""
        return self.encode_captions() @ self.gallery.t()

    def reset(self):
        """Restore the source model; returns its trainable parameters, the
        LayerNorm affine weights of the text transformer."""
        self.model.load_state_dict(self.source_state)
        self.model.train()
        self.model.requires_grad_(False)
        for module in self.model.base_model.transformer.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)
        return [p for p in self.model.parameters() if p.requires_grad]

    def caption_loader(self, batch_size, seed):
        return DataLoader(self.captions, batch_size=batch_size, shuffle=True, num_workers=4,
                          generator=torch.Generator().manual_seed(seed))
