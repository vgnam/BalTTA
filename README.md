# BalTTA: Balanced Test-Time Adaptation for Text-Based Person Search

[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?labelColor=555555&logo=adobeacrobatreader&logoColor=white)](paper/BalTTA.pdf)
![Frontier IR: AAAI 2027](https://img.shields.io/badge/Frontier_IR-AAAI_2027-3776ab?labelColor=555555)
![Hardware: one T4 GPU](https://img.shields.io/badge/Hardware-one_T4_GPU-0f8a78?labelColor=555555)
![Datasets: 4](https://img.shields.io/badge/Datasets-4-7e57c2?labelColor=555555)

Official code for **Balanced Pseudo-Labels for Test-Time Adaptation in Text-Based Person Search**, accepted at the Workshop on New Frontiers in Information Retrieval (Frontier IR) at AAAI 2027.

BalTTA adapts a pretrained text-based person search (TBPS) model to an unlabeled target test split. Self-training on nearest-neighbour pseudo-labels suffers from hubness: a few gallery images attract many captions and are reinforced at every step. BalTTA instead assigns captions to images with balanced optimal transport (OT).

1. **Balanced pseudo-labels.** Encode all captions and solve an entropic OT plan (log-domain Sinkhorn, uniform marginals, ε = 0.05) between captions and the frozen gallery. The best image of each caption in the plan is its pseudo-label; the 60% most confident captions are kept.
2. **Adaptation.** One pass of cross-entropy (τ = 0.05) over the captions updates only the LayerNorms of the text encoder (AdamW, lr 3e-4, weight decay 1e-4, batch 64). The plan is recomputed every epoch, for 30 epochs.
3. **Inference.** *BalTTA-cos* ranks by cosine similarity with the adapted encoder. *BalTTA-OT* ranks by the transport plan computed on the adapted similarities.

## Results

R@1 / mAP (%), mean of 3 seeds. All methods start from the MLLM4Text-ReID checkpoint, adapt for 30 epochs, and are scored at the last epoch.

| Method | RSTPReid | CUHK-PEDES | ICFG-PEDES | PAB |
|---|---|---|---|---|
| Zero-shot | 49.00 / 37.25 | 57.62 / 51.45 | 37.27 / 20.14 | 57.53 / 71.45 |
| Tent | 48.77 / 37.02 | 56.00 / 50.38 | 27.44 / 15.10 | 57.28 / 71.32 |
| SAR | 49.00 / 37.25 | 57.62 / 51.45 | 37.27 / 20.14 | 57.53 / 71.45 |
| READ | 49.60 / 37.42 | 56.03 / 49.85 | 31.85 / 17.41 | 57.43 / 71.42 |
| UATTA | 51.95 / 39.15 | 58.31 / 52.24 | 40.78 / 21.71 | 58.00 / 72.33 |
| TCR | 56.10 / 42.40 | 61.72 / 55.60 | 43.51 / 24.83 | 59.23 / 73.48 |
| **BalTTA-cos** | **57.85** / 43.43 | 63.18 / 56.42 | 46.28 / 26.42 | 55.29 / 69.62 |
| **BalTTA-OT** | 57.80 / **44.25** | **65.13** / **58.36** | **48.06** / **28.07** | **67.21** / **78.82** |

On PAB, OT ranking improves but the adapted cosine ranking falls below zero-shot. [results/table.md](results/table.md) adds R@5, R@10, standard deviations and the OT rerank without adaptation.

Ablation on CUHK-PEDES (%):

| Variant | Cosine R@1 | R@5 | mAP | OT R@1 | R@5 | mAP |
|---|---|---|---|---|---|---|
| **BalTTA** (full) | **63.18** | **80.19** | **56.42** | **65.13** | **82.35** | **58.36** |
| w/ greedy labels | 59.81 | 77.38 | 53.44 | 63.36 | 80.50 | 55.06 |
| w/ soft targets | 58.86 | 78.39 | 53.01 | 59.28 | 78.78 | 53.33 |
| w/o adaptation (rerank only) | 57.62 | 75.99 | 51.45 | 61.70 | 79.69 | 55.10 |

## Layout

| Path | Contents |
|---|---|
| `baltta/adapt.py` | BalTTA |
| `baltta/baselines.py` | Tent, SAR, READ and TCR |
| `baltta/ot.py`, `metrics.py`, `irra.py` | Sinkhorn, retrieval and hubness metrics, model and data set-up |
| `baltta/analysis/` | Training-free analyses on saved features: gallery size, unequal caption counts |
| `kaggle_jobs/` | Builds self-contained Kaggle kernels for the experiments |
| `scripts/make_table.py` | Writes `results/table.md` from `results/main/` |
| `results/` | Metrics of the runs, per seed and epoch |

## Running on Kaggle

The kernels download the code, checkpoint and data, then run on one T4 GPU:

```bash
pip install -r requirements.txt
python kaggle_jobs/build.py baltta --user KAGGLE_USERNAME
kaggle kernels push -p kaggle_jobs/out/baltta
```

| Group | Runs |
|---|---|
| `baltta` | BalTTA on RSTPReid, CUHK-PEDES, ICFG-PEDES |
| `baselines`, `baselines-icfg` | Tent, SAR, READ, TCR |
| `uatta`, `uatta-icfg` | UATTA, with its own hyper-parameters and 30 epochs |
| `pab` | All methods on PAB |
| `ablation` | Greedy labels, soft targets, and the keep ratio, τ and ε (CUHK-PEDES) |
| `imbalance` | 50% of the captions dropped at random (CUHK-PEDES) |
| `greedy-icfg` | Greedy labels and the gallery-size analysis (ICFG-PEDES) |

PAB has no direct download link. Upload its `test.zip` and `annotation/test/attr.json` as a Kaggle dataset and pass `--pab-dataset USER/SLUG`.

## Running locally

`baltta` runs inside the `IRRA_UATTA` folder of [UATTA](https://github.com/nkuzjh/UATTA) and needs a CUDA GPU:

```bash
git clone https://github.com/nkuzjh/UATTA.git
cd UATTA && git checkout 10b1131bceea937911dc4430139ccbf8224eb377 && cd IRRA_UATTA
export PYTHONPATH=/path/to/this/repository
python -m baltta.adapt CONFIG.yaml baltta_cuhk.json
python -m baltta.baselines CONFIG.yaml baselines_cuhk.json --methods tcr
```

Before that:

- download [`best0.pth`](https://huggingface.co/datasets/TwT-6/MLLM4Text-ReID) and CLIP's `bpe_simple_vocab_16e6.txt.gz` (into `data/`);
- put the datasets under `input/images/` in IRRA's layout;
- copy `tta_configs/ham_{rstp,cuhk,icfg}_tta/uatta_config.yaml` and point its `ckpt_dir` to the checkpoint.

`setup*()` in [kaggle_jobs/pipeline.py](kaggle_jobs/pipeline.py) has the exact download links and commands. `--help` lists the options of each module.

## License and acknowledgements

Released under the [MIT License](LICENSE). Adapted third-party code keeps its own license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Built on [UATTA](https://github.com/nkuzjh/UATTA), [IRRA](https://github.com/anosorae/IRRA), [TCR](https://github.com/XLearning-SCU/2025-ICLR-TCR) and the MLLM4Text-ReID checkpoint.
