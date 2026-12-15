# Third-party notices

Code adapted in this repository, with the license texts in [licenses/](licenses/):

| Project | License | Used in |
|---|---|---|
| [TCR](https://github.com/XLearning-SCU/2025-ICLR-TCR) | [Apache-2.0](licenses/TCR-Apache-2.0.txt) | `baltta/baselines.py`: Tent, SAR, READ and TCR, rewritten for text-to-image retrieval with a frozen gallery |
| [SAM](https://github.com/davda54/sam) | [MIT](licenses/SAM-MIT.txt) | `baltta/baselines.py`: the `SAM` optimizer, as vendored by TCR |
| [IRRA](https://github.com/anosorae/IRRA) | [MIT](licenses/IRRA-MIT.txt) | `baltta/metrics.py`, `kaggle_jobs/pipeline.py`: chunked version of its `rank()` metrics |

[UATTA](https://github.com/nkuzjh/UATTA) (MIT) is downloaded at run time and is not included. Datasets and checkpoints are not included either; their own terms apply.
