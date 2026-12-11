"""Amazon Reviews 2023 Sequential / Long-Sequence Generative Recommendation Loader.

Supports:
1. Loading preprocessed JSONL/Parquet/CSV interaction logs or streaming directly
   from HuggingFace `McAuley-Lab/Amazon-Reviews-2023`.
2. Merging multiple categories to construct ultra-long multi-interest user sequences
   (up to 10K tokens on A800 clusters).
3. Computing exact empirical item popularity probabilities `p(i)` and
   Head / Mid / Long-Tail item stratification for NDCG@100 evaluation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Amazon2023Config:
    data_path: Optional[str] = None
    hf_dataset: str = "McAuley-Lab/Amazon-Reviews-2023"
    categories: List[str] = field(default_factory=lambda: ["raw_review_All_Beauty"])
    max_seq_len: int = 512          # Increase to 8192 or 10240 on A800 multi-domain runs
    min_user_len: int = 10
    min_item_freq: int = 5
    max_users: Optional[int] = None
    eval_future_steps: int = 2
    cache_dir: Optional[str] = None


def compute_item_popularity_tiers(
    item_counts: np.ndarray,
    head_ratio: float = 0.10,
    mid_ratio: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smoothed popularity probabilities p(i) and Head(1)/Mid(2)/Tail(3) tiers."""
    counts = item_counts.astype(np.float64).copy()
    counts[0] = 0.0
    num_items = len(counts) - 1
    total = max(counts.sum(), 1.0)
    probs = (counts + 1.0) / (total + num_items)
    probs[0] = 1.0

    order = np.argsort(-counts[1:]) + 1
    tiers = np.zeros(num_items + 1, dtype=np.int64)
    head_cut = max(1, int(head_ratio * num_items))
    mid_cut = max(head_cut + 1, int(mid_ratio * num_items))
    tiers[order[:head_cut]] = 1
    tiers[order[head_cut:mid_cut]] = 2
    tiers[order[mid_cut:]] = 3
    return probs, tiers


class AmazonSequentialDataset(Dataset):
    """Padded sequential dataset with identical batch schema to SyntheticGRDataset."""

    def __init__(
        self,
        items: np.ndarray,
        timestamps: np.ndarray,
        actions: np.ndarray,
        interests: np.ndarray,
    ):
        self.items = torch.from_numpy(items).long()
        self.timestamps = torch.from_numpy(timestamps).long()
        self.actions = torch.from_numpy(actions).long()
        self.interests = torch.from_numpy(interests).long()

    def __len__(self) -> int:
        return self.items.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "items": self.items[idx],
            "timestamps": self.timestamps[idx],
            "actions": self.actions[idx],
            "interests": self.interests[idx],
        }


def _iter_records(cfg: Amazon2023Config):
    """Yield `(user_id, item_id, timestamp, rating, category_idx)` from local JSONL(.gz) or HF."""
    import gzip

    if cfg.data_path is not None:
        path = Path(cfg.data_path)
        if path.is_dir():
            files = sorted(list(path.glob("*.jsonl")) + list(path.glob("*.jsonl.gz")))
        else:
            files = [path]
        for cat_idx, fp in enumerate(files):
            opener = gzip.open if fp.suffix == ".gz" else open
            with opener(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    uid = rec.get("user_id")
                    iid = rec.get("parent_asin") or rec.get("asin")
                    ts = int(rec.get("timestamp", 0)) // 1000  # ms -> s
                    rating = float(rec.get("rating", 3.0))
                    if uid and iid:
                        yield uid, iid, ts, rating, cat_idx
    else:
        from datasets import load_dataset

        for cat_idx, subset in enumerate(cfg.categories):
            ds = load_dataset(
                cfg.hf_dataset,
                subset,
                split="full",
                streaming=True,
                cache_dir=cfg.cache_dir,
                trust_remote_code=True,
            )
            for rec in ds:
                uid = rec.get("user_id")
                iid = rec.get("parent_asin") or rec.get("asin")
                ts = int(rec.get("timestamp", 0)) // 1000
                rating = float(rec.get("rating", 3.0))
                if uid and iid:
                    yield uid, iid, ts, rating, cat_idx


def load_amazon2023_splits(
    cfg: Amazon2023Config,
) -> Tuple[AmazonSequentialDataset, AmazonSequentialDataset, Dict[str, np.ndarray]]:
    """Load Amazon Reviews 2023, apply K-core filtering, chronological leave-last-k split."""
    user_events: Dict[str, List[Tuple[int, str, int, int]]] = defaultdict(list)
    item_raw_counts: Dict[str, int] = defaultdict(int)

    for uid, iid, ts, rating, cat_idx in _iter_records(cfg):
        # Map rating -> action strength: <=3 click/neutral(0), 4 positive(1), 5 strong purchase(2)
        action = 2 if rating >= 4.5 else (1 if rating >= 3.5 else 0)
        user_events[uid].append((ts, iid, action, cat_idx))
        item_raw_counts[iid] += 1

    # Filter infrequent items & short users
    valid_items = {iid for iid, cnt in item_raw_counts.items() if cnt >= cfg.min_item_freq}
    item2id: Dict[str, int] = {}
    item_cat: Dict[int, int] = {}

    filtered_users: List[List[Tuple[int, int, int, int]]] = []
    for uid, events in user_events.items():
        seq = []
        for ts, iid, action, cat_idx in events:
            if iid in valid_items:
                if iid not in item2id:
                    item2id[iid] = len(item2id) + 1
                    item_cat[item2id[iid]] = cat_idx
                seq.append((ts, item2id[iid], action, cat_idx))
        if len(seq) >= cfg.min_user_len + cfg.eval_future_steps:
            seq.sort(key=lambda x: x[0])
            filtered_users.append(seq)
            if cfg.max_users is not None and len(filtered_users) >= cfg.max_users:
                break

    num_items = len(item2id)
    if num_items == 0 or len(filtered_users) == 0:
        raise ValueError(
            "No valid users/items after filtering Amazon Reviews 2023. "
            "Check data_path/categories or lower min_user_len/min_item_freq."
        )

    total_train_len = cfg.max_seq_len + 1
    total_eval_len = cfg.max_seq_len + cfg.eval_future_steps
    n_u = len(filtered_users)

    train_items = np.zeros((n_u, total_train_len), dtype=np.int64)
    train_ts = np.zeros((n_u, total_train_len), dtype=np.int64)
    train_act = np.zeros((n_u, total_train_len), dtype=np.int64)
    train_cat = np.zeros((n_u, total_train_len), dtype=np.int64)

    eval_items = np.zeros((n_u, total_eval_len), dtype=np.int64)
    eval_ts = np.zeros((n_u, total_eval_len), dtype=np.int64)
    eval_act = np.zeros((n_u, total_eval_len), dtype=np.int64)
    eval_cat = np.zeros((n_u, total_eval_len), dtype=np.int64)

    counts = np.zeros(num_items + 1, dtype=np.float64)

    for u_idx, seq in enumerate(filtered_users):
        # Train uses prefix excluding last `eval_future_steps`
        tr = seq[: -cfg.eval_future_steps]
        tr = tr[-total_train_len:]
        pad_tr = total_train_len - len(tr)
        for j, (ts, iid, act, cat) in enumerate(tr):
            pos = pad_tr + j
            train_items[u_idx, pos] = iid
            train_ts[u_idx, pos] = ts
            train_act[u_idx, pos] = act
            train_cat[u_idx, pos] = cat
            counts[iid] += 1.0

        ev = seq[-total_eval_len:]
        pad_ev = total_eval_len - len(ev)
        for j, (ts, iid, act, cat) in enumerate(ev):
            pos = pad_ev + j
            eval_items[u_idx, pos] = iid
            eval_ts[u_idx, pos] = ts
            eval_act[u_idx, pos] = act
            eval_cat[u_idx, pos] = cat

    probs, tiers = compute_item_popularity_tiers(counts)
    item_cluster = np.zeros(num_items + 1, dtype=np.int64)
    for iid, c in item_cat.items():
        item_cluster[iid] = c

    meta = {
        "num_items": num_items,
        "num_interests": max(1, len(cfg.categories)),
        "item_counts": counts,
        "item_probs": probs,
        "item_tiers": tiers,
        "item_cluster": item_cluster,
    }
    return (
        AmazonSequentialDataset(train_items, train_ts, train_act, train_cat),
        AmazonSequentialDataset(eval_items, eval_ts, eval_act, eval_cat),
        meta,
    )
