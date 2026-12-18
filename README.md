# Which Product Are These Reviews About?

DATA304 2026 Fall, Final Project

Given five reviews of the same unidentified product, the pipeline ranks the 50,000 products in the catalog and returns the 10 most likely ones.

| Notebook | Method | Scope |
|---|---|---|
| `1.BM25.ipynb` | BM25 on the concatenated reviews (default and tuned) | full catalog |
| `2.bi-encoder-zero-shot.ipynb` | Pretrained bi-encoder, no training | full catalog |
| `3.bi-encoder-listwise.ipynb` | Bi-encoder fine-tuned with a list-wise loss (ListNet) | full catalog |
| `4.late-interaction-listwise.ipynb` | ColBERT-style late interaction fine-tuned with the same loss | re-ranks 300 candidates |
| `5.fusion.ipynb` | RRF and learned fusion of the four models | same 300 candidates |
| `6.cross-encoder-rerank.ipynb` | Module: cross-encoder fine-tuned with the same loss, combined with the fusion score. Replaces the final submission only if it improves validation Recall@10 | top-50 of fusion |

`utils.py` contains data loading, evaluation, and submission code. `encoder_utils.py` contains the list-wise loss and the code shared by the neural models.

## How to reproduce

**Environment**: Linux, Python 3.10 or 3.11, PyTorch 2.4 or later with CUDA, one GPU with 24 GB of memory (e.g., RTX 4090), 32 GB of RAM or more, and 30 GB of free disk space.

```bash
git clone https://github.com/jiyun579/20262R0136DATA30400.git
cd 20262R0136DATA30400
bash run.sh
```

The script installs the packages in `requirements.txt`, downloads the provided dataset from the official link in the assignment, and runs the six notebooks in order. If the download fails, put `catalog.json`, `train_gold.json`, and `test_queries.json` in `dataset/` and run the script again.

The final prediction file is `outputs/2024320351_final.csv`.

**Quick check** on a tiny subset (its scores are meaningless):

```bash
SMOKE_TEST=1 bash run.sh
```

### Using the trained models

Training is skipped when the checkpoints already exist. `run.sh` downloads them into `outputs/checkpoints/` and checks their MD5, so `bash run.sh` reproduces the submitted predictions without training:

| File | Download | MD5 |
|---|---|---|
| `biencoder_listwise.pt` | [Google Drive](https://drive.google.com/file/d/18uIGloFC4ckwoa6aPh5c2Pux8x9SIJ-5/view?usp=sharing) | `a0ebefcc2a0a20538f37295e50580e8e` |
| `late_interaction_listwise.pt` | [Google Drive](https://drive.google.com/file/d/1X8TVarmlWgNb8vcmltBjPQt1Qmoe4_QV/view?usp=sharing) | `bd63e9e0fc122bdf42e14b9857802d04` |
| `cross_encoder_listwise_ep4.pt` | [Google Drive](https://drive.google.com/file/d/1L3Fa_mcUHys4esckoqOV3bnAxP-9whVB/view?usp=sharing) | `6bee8354166f0a7bac7b394e6551885a` |

The expected MD5 of `outputs/2024320351_final.csv` is `1c75b877df4a7f95c7003fe4a1f52c08`.

To check the result after `bash run.sh`:

```bash
md5sum outputs/2024320351_final.csv   # 1c75b877df4a7f95c7003fe4a1f52c08
git status                            # no CSV or metrics.json listed: identical to the committed results
```

The executed notebooks in `outputs/notebooks/` are listed as modified, because they record run times.

To train every model again instead, run `TRAIN=1 bash run.sh` on an empty `outputs/checkpoints/`.

## Outputs

| Path | Content |
|---|---|
| `outputs/2024320351_final.csv` | Final submission |
| `outputs/submission/*.csv` | Submission file of each method, for the Kaggle comparison |
| `outputs/metrics.json` | Validation Recall@k of every method and ablation |
| `outputs/notebooks/` | Executed notebooks with their outputs |
| `outputs/ablation_late_ep6_len384.log` | Log of a variant of notebook 4 (6 epochs, 384 product tokens), not used in the final solution |

The results were produced on one RTX 4090 (24 GB). `outputs/environment.txt` lists the installed packages.

**Cross-encoder variant**: the report also lists a cross-encoder trained with `EPOCHS = 2` in notebook 6 (validation Recall@10 0.7325 with fusion). It is not produced by `run.sh`; the final solution uses `EPOCHS = 4` with early stopping (0.7385).

**Late interaction variant**: training for up to 6 epochs with 384 product tokens did not help (validation Recall@10: late interaction 0.6925 vs. 0.6970, fusion 0.7240 vs. 0.7245), so the final solution keeps 3 epochs and 256 tokens.

## Notes

- **Validation**: 2,000 of the 20,000 training instances are held out. BM25 is tuned on training instances. The best epoch of each neural model is chosen on the validation set, so the validation scores of these models can be slightly optimistic. Learned fusion is evaluated with 5-fold cross-validation.
- **Pretrained models**: `sentence-transformers/msmarco-bert-base-dot-v5` (bi-encoder and late interaction) and `cross-encoder/ms-marco-MiniLM-L12-v2` (cross-encoder), each at a fixed revision. According to their model cards, both were trained on MS MARCO, not on Amazon product data.
- **Data**: only the provided dataset is used. The pipeline calls no LLM API.
- **Randomness**: all seeds are fixed to 42. Training on a different GPU or PyTorch version can still change the results slightly, so use the checkpoints above for an exact comparison.
