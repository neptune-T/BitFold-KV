"""MovieLens-20M Long-Sequence Generative Recommendation Loader (Meta HSTU ICML 2024 Benchmark).

Reads standard GroupLens `ml-20m` (`ratings.csv` + `movies.csv`), builds dense long
chronological user interaction sequences (512–1024+ items/user), caches parsed arrays
to `.npz` for instant reload, and computes Head / Mid / Tail popularity stratification
plus primary movie genre clusters (`item_cluster`).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from kvrec.data.amazon2023 import AmazonSequentialDataset, compute_item_popularity_tiers


@dataclass
class MovieLens20MConfig:
    data_dir: str = "data/ml-20m"
    max_seq_len: int = 512          # Real dense long sequences (512 or 1024 on A800!)
    min_user_len: int = 128         # Keep genuinely long users so KV caches are dense, not 95% PAD
    min_item_freq: int = 10
    max_users: Optional[int] = None
    eval_future_steps: int = 4
    seed: int = 42


def load_movielens20m_splits(
    cfg: MovieLens20MConfig,
) -> Tuple[AmazonSequentialDataset, AmazonSequentialDataset, Dict[str, np.ndarray]]:
    """Load MovieLens-20M with chronological leave-last-k split & cached binary `.npz`."""
    data_dir = Path(cfg.data_dir)
    cache_name = (
        f"ml20m_seq{cfg.max_seq_len}_minu{cfg.min_user_len}_mini{cfg.min_item_freq}"
        f"_f{cfg.eval_future_steps}_maxu{cfg.max_users or 'all'}.npz"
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

    ratings_p = data_dir / "ratings.csv"
    tgb_p = data_dir / "ML-20M.csv"
    movies_p = data_dir / "movies.csv"
    if ratings_p.exists():
        src_p = ratings_p
        is_tgb = False
    elif tgb_p.exists():
        src_p = tgb_p
        is_tgb = True
    else:
        raise FileNotFoundError(f"Neither ratings.csv nor ML-20M.csv found in {data_dir}")

    # 1) Parse movie genres -> primary genre cluster ID (if movies.csv exists)
    genre2id: Dict[str, int] = {}
    movie_genre: Dict[int, int] = {}
    if movies_p.exists():
        with movies_p.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) < 3:
                    continue
                mid = int(row[0])
                g0 = row[2].split("|")[0].strip() if row[2] else "Unknown"
                if g0 not in genre2id:
                    genre2id[g0] = len(genre2id)
                movie_genre[mid] = genre2id[g0]

    # 2) Pass 1: count movie frequencies & group by user
    item_raw_cnt: Dict[int, int] = defaultdict(int)
    user_events: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)

    with src_p.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        if is_tgb:
            # TGB-Seq/ML-20M.csv schema: src,dst,time,split
            for row in reader:
                uid = int(row[0])
                mid = int(row[1])
                ts = int(float(row[2]))
                user_events[uid].append((ts, mid, 1))
                item_raw_cnt[mid] += 1
        else:
            # GroupLens ratings.csv schema: userId,movieId,rating,timestamp
            for row in reader:
                uid = int(row[0])
                mid = int(row[1])
                rating = float(row[2])
                ts = int(row[3])
                act = 2 if rating >= 4.5 else (1 if rating >= 3.5 else 0)
                user_events[uid].append((ts, mid, act))
                item_raw_cnt[mid] += 1

    valid_movies = {m for m, c in item_raw_cnt.items() if c >= cfg.min_item_freq}
    movie2id: Dict[int, int] = {}
    item_cluster_map: Dict[int, int] = {}

    filtered_users: List[List[Tuple[int, int, int, int]]] = []
    for uid in sorted(user_events.keys()):
        evs = user_events[uid]
        if len(evs) < cfg.min_user_len + cfg.eval_future_steps:
            continue
        seq = []
        for ts, mid, act in evs:
            if mid in valid_movies:
                if mid not in movie2id:
                    new_id = len(movie2id) + 1
                    movie2id[mid] = new_id
                    item_cluster_map[new_id] = movie_genre.get(mid, 0)
                iid = movie2id[mid]
                seq.append((ts, iid, act, item_cluster_map[iid]))
        if len(seq) >= cfg.min_user_len + cfg.eval_future_steps:
            seq.sort(key=lambda x: x[0])
            filtered_users.append(seq)

    # Sort or deterministically sample users if max_users is set
    if cfg.max_users is not None and len(filtered_users) > cfg.max_users:
        # Keep longest users to maximize non-padded sequence density!
        filtered_users.sort(key=lambda s: -len(s))
        filtered_users = filtered_users[: cfg.max_users]

    num_items = len(movie2id)
    n_u = len(filtered_users)
    if num_items == 0 or n_u == 0:
        raise ValueError("No valid MovieLens-20M users/items after filtering.")

    total_train_len = cfg.max_seq_len + 1
    total_eval_len = cfg.max_seq_len + cfg.eval_future_steps

    tr_i = np.zeros((n_u, total_train_len), dtype=np.int64)
    tr_t = np.zeros((n_u, total_train_len), dtype=np.int64)
    tr_a = np.zeros((n_u, total_train_len), dtype=np.int64)
    tr_c = np.zeros((n_u, total_train_len), dtype=np.int64)

    ev_i = np.zeros((n_u, total_eval_len), dtype=np.int64)
    ev_t = np.zeros((n_u, total_eval_len), dtype=np.int64)
    ev_a = np.zeros((n_u, total_eval_len), dtype=np.int64)
    ev_c = np.zeros((n_u, total_eval_len), dtype=np.int64)

    counts = np.zeros(num_items + 1, dtype=np.float64)

    for u_idx, seq in enumerate(filtered_users):
        tr = seq[: -cfg.eval_future_steps][-total_train_len:]
        pad_tr = total_train_len - len(tr)
        for j, (ts, iid, act, cat) in enumerate(tr):
            p = pad_tr + j
            tr_i[u_idx, p] = iid
            tr_t[u_idx, p] = ts
            tr_a[u_idx, p] = act
            tr_c[u_idx, p] = cat
            counts[iid] += 1.0

        ev = seq[-total_eval_len:]
        pad_ev = total_eval_len - len(ev)
        for j, (ts, iid, act, cat) in enumerate(ev):
            p = pad_ev + j
            ev_i[u_idx, p] = iid
            ev_t[u_idx, p] = ts
            ev_a[u_idx, p] = act
            ev_c[u_idx, p] = cat

    probs, tiers = compute_item_popularity_tiers(counts)
    item_cluster = np.zeros(num_items + 1, dtype=np.int64)
    for iid, cid in item_cluster_map.items():
        item_cluster[iid] = cid

    num_interests = max(1, len(genre2id))
    # Write compressed cache locally to /dev/shm first then move (atomic & avoids bosfs2 partial-write!)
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
        import shutil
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
