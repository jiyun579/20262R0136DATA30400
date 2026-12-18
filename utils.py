"""
Shared helper functions for all notebooks (data loading, text preparation, evaluation, saving).
"""
import csv
import html
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# === Student ID ===
STUDENT_ID = "2024320351"

# === Smoke test mode ===
SMOKE_TEST = os.environ.get("SMOKE_TEST", "0") == "1"

ROOT = Path("dataset")
OUTPUT_DIR = Path("outputs_smoke" if SMOKE_TEST else "outputs")
REPR_DIR = OUTPUT_DIR / "representations"
RUN_DIR = OUTPUT_DIR / "runs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
SUBMISSION_DIR = OUTPUT_DIR / "submission"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

MODEL_NAME = "sentence-transformers/msmarco-bert-base-dot-v5"
MODEL_REVISION = "dbf04e3911e5b11c887fe563d3f2479f81c4415f"

SEED = 42
VAL_SIZE = 2000
TOP_K = 10
KS = [1, 10, 100, 300]
RANK_TOPK = 300

for d in [REPR_DIR, RUN_DIR, CKPT_DIR, SUBMISSION_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ==========================================================
# ==========================================================
def set_seed(seed=SEED):
    """Fix every random seed used in this project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ==========================================================
# ==========================================================
def clean_text(text):
    """Remove HTML tags, HTML entities, video/product placeholders, and repeated spaces."""
    text = html.unescape(text or "")
    text = re.sub(r"\[\[(VIDEOID|ASIN):[^\]]*\]\]", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_product_text(item):
    """Concatenate the metadata fields of a product: title, store, features, description."""
    fields = [item["title"], item["store"], item["features"], item["description"]]
    return " . ".join(clean_text(f) for f in fields if f)


def load_dataset():
    """
    Load the catalog and all review instances, and split train_gold into train/validation.

    Returns:
        catalog (list of dict): Products in the original order.
        splits (dict): {"train", "val", "test"} -> list of instances.
            Each instance has "query_id", "reviews" (list of 5 cleaned strings),
            and "pos_idx" (row of the correct product in the catalog, None for test).
    """
    catalog = load_json(ROOT / "catalog.json")
    gold = load_json(ROOT / "train_gold.json")
    test = load_json(ROOT / "test_queries.json")

    order = np.random.RandomState(SEED).permutation(len(gold))
    val_idx, train_idx = order[:VAL_SIZE], order[VAL_SIZE:]

    if SMOKE_TEST:
        val_idx, train_idx, test = val_idx[:40], train_idx[:80], test[:40]
        keep = {gold[i]["item_id"] for i in np.concatenate([val_idx, train_idx])}
        catalog = [c for i, c in enumerate(catalog) if c["item_id"] in keep or i < 400]

    iid2idx = {item["item_id"]: i for i, item in enumerate(catalog)}

    def to_instance(x):
        return {
            "query_id": x["query_id"],
            "reviews": [clean_text(r["text"]) for r in x["reviews"]],
            "pos_idx": iid2idx[x["item_id"]] if "item_id" in x else None,
        }

    splits = {
        "train": [to_instance(gold[i]) for i in train_idx],
        "val": [to_instance(gold[i]) for i in val_idx],
        "test": [to_instance(x) for x in test],
    }
    return catalog, splits


def get_labels(instances):
    """Return the catalog row of the correct product for each instance."""
    return np.array([x["pos_idx"] for x in instances])


# ==========================================================
# ==========================================================
def topk_search(score_fn, n_queries, topk=RANK_TOPK, batch_size=256, desc="Searching"):
    """
    Exhaustive search over the whole catalog.

    Args:
        score_fn (callable): (start, end) -> score matrix [end - start, n_items] (np.ndarray or Tensor).
        n_queries (int): Number of queries.

    Returns:
        np.ndarray: [n_queries, topk] catalog rows sorted by score (descending).
    """
    ranked = []
    for s in tqdm(range(0, n_queries, batch_size), desc=desc, mininterval=10):
        scores = torch.as_tensor(score_fn(s, min(s + batch_size, n_queries)))
        k = min(topk, scores.shape[1])
        ranked.append(torch.topk(scores, k, dim=1).indices.cpu().numpy())
    return np.concatenate(ranked)


def sort_candidates(cand, scores):
    """Order the candidates of each query by score (descending)."""
    return np.take_along_axis(cand, np.argsort(-scores, axis=1, kind="stable"), axis=1)


def recall_at_k(ranked, labels, k):
    """Fraction of instances whose correct product appears in the top-k list."""
    return float((ranked[:, :k] == labels[:, None]).any(axis=1).mean())


def evaluate_run(ranked, labels, ks=KS):
    """Compute Recall@k for every cutoff."""
    return {f"recall@{k}": recall_at_k(ranked, labels, k) for k in ks if k <= ranked.shape[1]}


def print_eval_result(result, stage="val", is_improved=False):
    """Print a metric dictionary on one line."""
    msg = " | ".join(f"{name}: {value:.4f}" for name, value in result.items())
    print(f"[{stage}] {msg}" + (" (improved)" if is_improved else ""))


def save_metrics(name, result):
    """Add the validation result of a method to metrics.json."""
    metrics = load_json(METRICS_PATH) if METRICS_PATH.exists() else {}
    metrics[name] = result
    save_json(metrics, METRICS_PATH)


# ==========================================================
# ==========================================================
def save_submission(ranked, test_instances, catalog, path):
    """Write the top-10 product IDs of every test instance in the required format, then verify the file."""
    item_ids = [item["item_id"] for item in catalog]
    header = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for x, row in zip(test_instances, ranked):
            writer.writerow([x["query_id"]] + [item_ids[i] for i in row[:TOP_K]])

    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == header
    assert [r[0] for r in rows[1:]] == [x["query_id"] for x in test_instances]
    assert all(len(set(r[1:])) == TOP_K for r in rows[1:])
    print(f"Submission file saved to {path}")
