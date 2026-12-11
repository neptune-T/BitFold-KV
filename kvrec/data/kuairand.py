"""KuaiRand-1K Real Industrial Short-Video Long-Sequence GR Loader (seq=512..2048+).

Reads `standard_interactions.csv` (11.75M real Kuaishou interactions, median >3,700 positive
actions/user!), maps rich multi-behavior feedback (`is_like/is_follow/is_comment/is_forward -> 2`,
`long_view -> 1`, `is_click -> 0`), constructs strided non-leaking chronological training windows
from the prefix + strict chronological held-out future eval windows, and caches `.npz` atomically.
"""

from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from kvrec.data.amazon2023 import AmazonSequentialDataset, compute_item_popularity_tiers


@dataclass
class KuaiRandConfig:
    data_dir: str = "data/kuairand"
    max_seq_len: int = 1024         # Real industrial ultra-long sequences (1024 or 2048!)
    min_user_len: int = 256
    min_item_freq: int = 20         # ~19K items with high density
    train_windows_per_user: int = 8 # Chronological strided prefix windows per long user (zero leakage!)
    eval_future_steps: int = 4
    seed: int = 42


def load_kuairand_splits(
    cfg: KuaiRandConfig,
) -> Tuple[AmazonSequentialDataset, AmazonSequentialDataset, Dict[str, np.ndarray]]:
    """Load KuaiRand-1K with strict chronological prefix-windows (train) & future tail (eval)."""
    data_dir = Path(cfg.data_dir)
    cache_name = (
        f"kuairand_seq{cfg.max_seq_len}_minu{cfg.min_user_len}_mini{cfg.min_item_freq}"
        f"_w{cfg.train_windows_per_user}_f{cfg.eval_future_steps}.npz"
    )
    cache_p = data_dir / cache_name

    if cache_p.exists():
        try:
            z = np.load(cache_p, allow_pickle=False)
            train_ds = AmazonSequentialDataset(z["tr_i"], z["tr_t"], z["tr_a"], z["tr_c"])
            eval_ds = AmazonSequentialDataset(z["ev_i"], z["ev_t"], z["ev_a"], z["ev_c"])
            meta = {
                "num_items": int(z["num_items"]),
                "num_interests": int(z["num_interests"]),
                "item_counts": z["item_counts"],
                "item_probs": z["item_probs"],
                "item_tiers": z["item_tiers"],
                "item_cluster": z["item_cluster"],
            }
            return train_ds, eval_ds, meta
        except Exception:
            try:
                cache_p.unlink()
            except OSError:
                pass

    csv_p = data_dir / "standard_interactions.csv"
    if not csv_p.exists():
        raise FileNotFoundError(f"KuaiRand standard_interactions.csv not found at {csv_p}")

    # Pass 1: collect positive interactions (click / long_view / like / follow / comment / forward)
    item_raw_cnt: Dict[int, int] = defaultdict(int)
    user_events: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)

    with csv_p.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # user_id,video_id,time_ms,is_click,is_like,is_follow,is_comment,is_forward,long_view
        for row in reader:
            is_click = row[3] == "1"
            is_strong = (row[4] == "1") or (row[5] == "1") or (row[6] == "1") or (row[7] == "1")
            long_view = row[8] == "1"
            if not (is_click or is_strong or long_view):
                continue
            uid = int(row[0])
            vid = int(row[1])
            ts = int(row[2]) // 1000  # ms -> s
            act = 2 if is_strong else (1 if long_view else 0)
            user_events[uid].append((ts, vid, act))
            item_raw_cnt[vid] += 1

    valid_vids = {v for v, c in item_raw_cnt.items() if c >= cfg.min_item_freq}
    vid2id: Dict[int, int] = {}

    filtered_users: List[List[Tuple[int, int, int]]] = []
    for uid in sorted(user_events.keys()):
        seq = []
        for ts, vid, act in user_events[uid]:
            if vid in valid_vids:
                if vid not in vid2id:
                    vid2id[vid] = len(vid2id) + 1
                seq.append((ts, vid2id[vid], act))
        if len(seq) >= cfg.min_user_len + cfg.eval_future_steps:
            seq.sort(key=lambda x: x[0])
            filtered_users.append(seq)

    num_items = len(vid2id)
    n_u = len(filtered_users)
    if num_items == 0 or n_u == 0:
        raise ValueError("No valid KuaiRand users/items after filtering.")

    total_train_len = cfg.max_seq_len + 1
    total_eval_len = cfg.max_seq_len + cfg.eval_future_steps

    # Build strict chronological prefix training windows (NEVER touch last `eval_future_steps`!)
    train_seqs: List[List[Tuple[int, int, int]]] = []
    counts = np.zeros(num_items + 1, dtype=np.float64)

    for seq in filtered_users:
        prefix = seq[: -cfg.eval_future_steps]
        for _, iid, _ in prefix:
            counts[iid] += 1.0
        L_pre = len(prefix)
        if L_pre <= total_train_len or cfg.train_windows_per_user <= 1:
            train_seqs.append(prefix[-total_train_len:])
        else:
            # Evenly strided windows covering the full chronological prefix up to L_pre
            n_w = min(cfg.train_windows_per_user, max(1, (L_pre - total_train_len) // max(64, cfg.max_seq_len // 4) + 1))
            if n_w == 1:
                starts = [L_pre - total_train_len]
            else:
                starts = np.linspace(0, L_pre - total_train_len, n_w).round().astype(int).tolist()
            for st in starts:
                train_seqs.append(prefix[st : st + total_train_len])

    n_tr = len(train_seqs)
    tr_i = np.zeros((n_tr, total_train_len), dtype=np.int64)
    tr_t = np.zeros((n_tr, total_train_len), dtype=np.int64)
    tr_a = np.zeros((n_tr, total_train_len), dtype=np.int64)
    tr_c = np.zeros((n_tr, total_train_len), dtype=np.int64)

    for idx, sub in enumerate(train_seqs):
        pad = total_train_len - len(sub)
        for j, (ts, iid, act) in enumerate(sub):
            p = pad + j
            tr_i[idx, p] = iid
            tr_t[idx, p] = ts
            tr_a[idx, p] = act

    ev_i = np.zeros((n_u, total_eval_len), dtype=np.int64)
    ev_t = np.zeros((n_u, total_eval_len), dtype=np.int64)
    ev_a = np.zeros((n_u, total_eval_len), dtype=np.int64)
    ev_c = np.zeros((n_u, total_eval_len), dtype=np.int64)

    for u_idx, seq in enumerate(filtered_users):
        ev = seq[-total_eval_len:]
        pad = total_eval_len - len(ev)
        for j, (ts, iid, act) in enumerate(ev):
            p = pad + j
            ev_i[u_idx, p] = iid
            ev_t[u_idx, p] = ts
            ev_a[u_idx, p] = act

    probs, tiers = compute_item_popularity_tiers(counts)
    item_cluster = np.zeros(num_items + 1, dtype=np.int64)
    num_interests = 1

    tmp_p = Path("/dev/shm") / f"tmp_{cache_name}"
    try:
        np.savez(
            tmp_p,
            tr_i=tr_i, tr_t=tr_t, tr_a=tr_a, tr_c=tr_c,
            ev_i=ev_i, ev_t=ev_t, ev_a=ev_a, ev_c=ev_c,
            num_items=np.array(num_items),
            num_interests=np.array(num_interests),
            item_counts=counts,
            item_probs=probs,
            item_tiers=tiers,
            item_cluster=item_cluster,
        )
        shutil.move(str(tmp_p), str(cache_p))
    except OSError:
        pass

    meta = {
        "num_items": num_items,
        "num_interests": num_interests,
        "item_counts": counts,
        "item_probs": probs,
        "item_tiers": tiers,
        "item_cluster": item_cluster,
    }
    return (
        AmazonSequentialDataset(tr_i, tr_t, tr_a, tr_c),
        AmazonSequentialDataset(ev_i, ev_t, ev_a, ev_c),
        meta,
    )
