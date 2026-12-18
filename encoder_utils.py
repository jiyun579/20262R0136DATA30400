"""
Helper functions shared by the neural notebooks (2, 3, 4) and the fusion notebook (5).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm

from utils import SEED

MAX_REVIEW_LEN = 128
MAX_PRODUCT_LEN = 256


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast(device):
    """Mixed precision (bfloat16) on GPU, plain float32 on CPU."""
    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda"))


def tokenize(tokenizer, texts, max_len, device):
    """Tokenize a list of strings into padded tensors."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def mean_pooling(hidden, mask):
    """Average token vectors, ignoring padding."""
    mask = mask.unsqueeze(-1).float()
    return (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)


def encode_texts(encode_fn, tokenizer, texts, max_len, device, batch_size=256, desc="Encoding"):
    """
    Encode texts into single vectors. Texts are sorted by length to reduce padding.

    Args:
        encode_fn (callable): tokenized batch -> Tensor [B, dim].

    Returns:
        torch.Tensor: [len(texts), dim] on the CPU, in the original order.
    """
    order = np.argsort([-len(t) for t in texts], kind="stable")
    out = None
    with torch.no_grad():
        for s in tqdm(range(0, len(texts), batch_size), desc=desc, mininterval=10):
            idx = order[s:s + batch_size]
            with autocast(device):
                emb = encode_fn(tokenize(tokenizer, [texts[i] for i in idx], max_len, device))
            if out is None:
                out = torch.zeros(len(texts), emb.shape[1])
            out[torch.as_tensor(idx)] = emb.float().cpu()
    return out


def listnet_loss(scores, relevance):
    """
    List-wise learning-to-rank loss (ListNet, top-one probability).

    The target distribution is the normalized relevance of the list, and the predicted
    distribution is the softmax of the scores. Every product in the list competes at once.

    Args:
        scores (torch.Tensor): [B, L] predicted scores (-inf = excluded from the list).
        relevance (torch.Tensor): [B, L] relevance labels (1 = correct product, 0 = otherwise).
    """
    target = relevance / relevance.sum(dim=1, keepdim=True)
    log_prob = F.log_softmax(scores.float(), dim=1)
    log_prob = log_prob.masked_fill(target == 0, 0.0)
    return -(target * log_prob).sum(dim=1).mean()


class ReviewListDataset(Dataset):
    """
    Each sample is one ranking list: five reviews, the correct product, and hard negatives.

    Args:
        instances (list of dict): Training instances from load_dataset().
        negative_pools (list of np.ndarray): Ranked lists [N, K], one per retriever used for mining.
        n_neg_per_pool (int): Hard negatives sampled from each pool, newly sampled at every epoch.
    """
    def __init__(self, instances, negative_pools, n_neg_per_pool):
        self.instances = instances
        self.pools = negative_pools
        self.n_neg = n_neg_per_pool
        self.epoch = 0

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        rng = np.random.RandomState([SEED, self.epoch, idx])
        x = self.instances[idx]
        negs = []
        for pool in self.pools:
            cand = [i for i in pool[idx] if i != x["pos_idx"] and i not in negs]
            negs += rng.choice(cand, self.n_neg, replace=False).tolist()

        keep = np.zeros(5, dtype=bool)
        keep[rng.choice(5, rng.randint(3, 6), replace=False)] = True
        return {"reviews": x["reviews"], "keep": keep, "items": [x["pos_idx"]] + negs}


def collate_lists(batch):
    """
    Merge the lists of a batch, so products of other instances act as in-batch negatives.

    Returns:
        dict: "reviews" (5B strings), "keep" [B, 5], "items" [B * (1 + n_neg)] catalog rows,
              "relevance" [B, n_items], "duplicate" [B, n_items] (extra copies of the correct product).
    """
    items = torch.tensor([i for x in batch for i in x["items"]])
    list_size = len(batch[0]["items"])
    pos_col = torch.arange(len(batch)) * list_size

    relevance = torch.zeros(len(batch), len(items))
    relevance[torch.arange(len(batch)), pos_col] = 1.0
    is_pos_item = items.unsqueeze(0) == items[pos_col].unsqueeze(1)
    return {
        "reviews": [r for x in batch for r in x["reviews"]],
        "keep": torch.as_tensor(np.stack([x["keep"] for x in batch])),
        "items": items,
        "relevance": relevance,
        "duplicate": is_pos_item & (relevance == 0),
    }
