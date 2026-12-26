# BalTTA: Balanced Test-Time Adaptation for Text-Based Person Search

[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?labelColor=555555&logo=adobeacrobatreader&logoColor=white)](paper/BalTTA.pdf)
![Frontier IR: AAAI 2027](https://img.shields.io/badge/Frontier_IR-AAAI_2027-3776ab?labelColor=555555)
![Hardware: one T4 GPU](https://img.shields.io/badge/Hardware-one_T4_GPU-0f8a78?labelColor=555555)
![Datasets: 4](https://img.shields.io/badge/Datasets-4-7e57c2?labelColor=555555)

## News

- **2026-12**: *Balanced Pseudo-Labels for Test-Time Adaptation in Text-Based Person Search* has been accepted at the **Workshop on New Frontiers in Information Retrieval (Frontier IR) at AAAI 2027**. 🎉

## How it works

BalTTA adapts a pretrained text-based person search (TBPS) model to an unlabeled target test split. Self-training on nearest-neighbour pseudo-labels suffers from hubness: a few gallery images attract many captions and are reinforced at every step. BalTTA instead assigns captions to images with balanced optimal transport (OT).

1. **Balanced pseudo-labels.** Encode all captions and solve an entropic OT plan (log-domain Sinkhorn, uniform marginals, ε = 0.05) between captions and the frozen gallery. The best image of each caption in the plan is its pseudo-label; the 60% most confident captions are kept.
2. **Adaptation.** One pass of cross-entropy (τ = 0.05) over the captions updates only the LayerNorms of the text encoder (AdamW, lr 3e-4, weight decay 1e-4, batch 64). The plan is recomputed every epoch, for 30 epochs.
3. **Inference.** *BalTTA-cos* ranks by cosine similarity with the adapted encoder. *BalTTA-OT* ranks by the transport plan computed on the adapted similarities.

## Citation

```bibtex
@inproceedings{baltta2027,
  title     = {Balanced Pseudo-Labels for Test-Time Adaptation in Text-Based Person Search},
  author    = {Vu Gia Nam and Tran Thi Yen Khanh},
  booktitle = {AAAI 2027 Workshop on New Frontiers in Information Retrieval (Frontier IR)},
  year      = {2027}
}
```
