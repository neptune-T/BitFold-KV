"""Realistic Zipfian Multi-Interest Generative Recommendation Dataset Generator.

Why we include a realistic controlled generator alongside real Amazon Reviews 2023:
1. Reproduces the exact structural physics of industrial 10K-sequence GR workloads:
   - Power-law (Zipfian) item popularity spanning Head / Mid / Long-Tail tiers.
   - Multi-interest interleaved user trajectories (Markov switching across K latent
     interests per user, breaking NLP's local smoothness & attention sparsity).
   - Multi-request query-agnostic persistence: a user's long history is cached once,
     and subsequent requests jump to EITHER recent OR dormant earlier interests!
   - Non-uniform timestamps with bursty sessions + long gaps (testing temporal decay).
   - Heterogeneous actions (click=0, cart=1, purchase=2).
2. Runs out-of-the-box on a single 8GB laptop GPU in minutes for rapid iteration,
   while sharing the exact same tensor interface as `amazon2023.py` on A800 clusters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SyntheticGRConfig:
    num_items: int = 8192               # Item catalog size (1..num_items; 0 = PAD)
    num_interests: int = 64             # Global latent interest clusters / categories
    num_train_users: int = 4000
    num_eval_users: int = 400
    seq_len: int = 512                  # History length (scale to 8192/10240 on A800)
    eval_future_steps: int = 4          # Multi-request persistence evaluation targets!
    interests_per_user: int = 5         # Multi-interest interleaving per user
    zipf_alpha: float = 1.15            # Heavy-tail popularity exponent
    interest_stay_prob: float = 0.72    # Markov persistence within an interest burst
    revisit_dormant_prob: float = 0.45  # Prob that future request jumps back to earlier interest
    tail_target_boost: float = 0.35     # Ensure strong signal on long-tail sequential chains
    seed: int = 42


def _build_catalog(cfg: SyntheticGRConfig, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Create catalog with Zipfian popularity, interest clusters, and Markov next-item transitions."""
    n = cfg.num_items
    k = cfg.num_interests
    # Assign items 1..n into interest clusters. Within each cluster, enforce power-law popularity.
    item_cluster = np.zeros(n + 1, dtype=np.int64)
    item_pop_rank = np.zeros(n + 1, dtype=np.int64)
    cluster_items: List[np.ndarray] = []
    cluster_probs: List[np.ndarray] = []

    base_size = n // k
    cursor = 1
    global_weights = np.zeros(n + 1, dtype=np.float64)

    # Also give clusters mild popularity skew
    cluster_scale = 1.0 / (np.arange(1, k + 1, dtype=np.float64) ** 0.45)

    for c in range(k):
        end = n + 1 if c == k - 1 else cursor + base_size
        ids = np.arange(cursor, end, dtype=np.int64)
        ranks = np.arange(1, len(ids) + 1, dtype=np.float64)
        # Zipfian probability within cluster
        w = cluster_scale[c] / (ranks ** cfg.zipf_alpha)
        p = w / w.sum()
        item_cluster[ids] = c
        item_pop_rank[ids] = ranks.astype(np.int64)
        global_weights[ids] = w
        cluster_items.append(ids)
        cluster_probs.append(p)
        cursor = end

    # Sequential dependency within each cluster: each item has a preferred small set of
    # "natural next items" (including long-tail niche continuations!), creating genuine
    # learnable sequential patterns where remembering a past rare item predicts a specific target!
    next_item_map = np.zeros((n + 1, 3), dtype=np.int64)
    for c in range(k):
        ids = cluster_items[c]
        m = len(ids)
        # Create deterministic cyclic + niche chain transitions within cluster
        for idx, item_id in enumerate(ids):
            # Target 0: strong sequential successor (same popularity tier -> preserves tail chains!)
            t0 = ids[(idx + 1) % m]
            # Target 1: 2-step companion
            t1 = ids[(idx + 3) % m]
            # Target 2: popular anchor in same cluster
            t2 = ids[idx % min(8, m)]
            next_item_map[item_id] = [t0, t1, t2]

    global_probs = global_weights / global_weights.sum()
    return {
        "item_cluster": item_cluster,
        "item_pop_rank": item_pop_rank,
        "cluster_items": cluster_items,
        "cluster_probs": cluster_probs,
        "next_item_map": next_item_map,
        "global_probs": global_probs,
    }


def _generate_users(
    num_users: int,
    seq_len: int,
    future_steps: int,
    cfg: SyntheticGRConfig,
    catalog: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Generate multi-interest interleaved sequences with realistic timestamps and actions."""
    total_len = seq_len + future_steps
    item_seqs = np.zeros((num_users, total_len), dtype=np.int64)
    time_seqs = np.zeros((num_users, total_len), dtype=np.int64)
    action_seqs = np.zeros((num_users, total_len), dtype=np.int64)
    interest_seqs = np.zeros((num_users, total_len), dtype=np.int64)

    cluster_items = catalog["cluster_items"]
    cluster_probs = catalog["cluster_probs"]
    next_item_map = catalog["next_item_map"]

    for u in range(num_users):
        # Sample user's K distinct latent interests
        u_interests = rng.choice(cfg.num_interests, size=cfg.interests_per_user, replace=False)
        # Track last item visited in each of the user's interests (long-range memory!)
        last_item_in_interest: Dict[int, int] = {}

        cur_i_idx = 0
        cur_time = int(rng.integers(1_700_000_000, 1_710_000_000))

        for t in range(total_len):
            # In evaluation future steps, deliberately test Query-Agnostic Multi-Interest Recall!
            # Jump back to an earlier dormant interest (not just the most recent one!)
            if t >= seq_len:
                if rng.random() < cfg.revisit_dormant_prob:
                    # Pick an interest visited earlier in the sequence
                    visited = [idx for idx in range(cfg.interests_per_user) if u_interests[idx] in last_item_in_interest]
                    if len(visited) > 1:
                        others = [idx for idx in visited if idx != cur_i_idx]
                        cur_i_idx = int(rng.choice(others))
                else:
                    if rng.random() > cfg.interest_stay_prob:
                        cur_i_idx = int(rng.integers(0, cfg.interests_per_user))
            else:
                if t > 0 and rng.random() > cfg.interest_stay_prob:
                    cur_i_idx = int(rng.integers(0, cfg.interests_per_user))

            c = int(u_interests[cur_i_idx])
            interest_seqs[u, t] = c

            # Timestamp delta: short burst within same interest, larger gap on switch
            if t > 0:
                if interest_seqs[u, t] == interest_seqs[u, t - 1]:
                    dt = int(rng.integers(5, 180))  # 5s - 3min burst
                else:
                    dt = int(rng.integers(600, 86400 * 3))  # 10min - 3 days gap
                cur_time += dt
            time_seqs[u, t] = cur_time

            # Item sampling: blend sequential memory continuation with Zipfian exploration
            if c in last_item_in_interest and rng.random() < 0.72:
                prev_item = last_item_in_interest[c]
                cand = next_item_map[prev_item]
                # Strong transition to true sequential continuation (preserves tail dependency!)
                choice_p = np.array([0.65, 0.23, 0.12])
                item = int(rng.choice(cand, p=choice_p))
            else:
                # Fresh draw from cluster: with tail_target_boost, occasionally seed a niche tail anchor
                ids = cluster_items[c]
                if rng.random() < cfg.tail_target_boost * 0.25:
                    # Niche long-tail item (bottom 50% of cluster)
                    item = int(rng.choice(ids[len(ids) // 2 :]))
                else:
                    item = int(rng.choice(ids, p=cluster_probs[c]))

            # Action type: rare niche items & sequential continuations more likely cart/purchase
            rank_in_cluster = int(catalog["item_pop_rank"][item])
            if rank_in_cluster > len(cluster_items[c]) // 3 and rng.random() < 0.35:
                action = 2  # purchase (strong signal)
            elif rng.random() < 0.20:
                action = 1  # cart
            else:
                action = 0  # click

            item_seqs[u, t] = item
            action_seqs[u, t] = action
            last_item_in_interest[c] = item

    return {
        "items": item_seqs,
        "timestamps": time_seqs,
        "actions": action_seqs,
        "interests": interest_seqs,
    }


class SyntheticGRDataset(Dataset):
    """PyTorch Dataset returning history + next-token / multi-request targets."""

    def __init__(self, data: Dict[str, np.ndarray], seq_len: int):
        self.items = torch.from_numpy(data["items"]).long()
        self.timestamps = torch.from_numpy(data["timestamps"]).long()
        self.actions = torch.from_numpy(data["actions"]).long()
        self.interests = torch.from_numpy(data["interests"]).long()
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.items.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "items": self.items[idx],
            "timestamps": self.timestamps[idx],
            "actions": self.actions[idx],
            "interests": self.interests[idx],
        }


def build_synthetic_gr_splits(
    cfg: SyntheticGRConfig,
) -> Tuple[SyntheticGRDataset, SyntheticGRDataset, Dict[str, np.ndarray]]:
    """Build train & eval datasets plus empirical popularity counts & head/mid/tail tiers."""
    rng = np.random.default_rng(cfg.seed)
    catalog = _build_catalog(cfg, rng)

    train_data = _generate_users(
        cfg.num_train_users, cfg.seq_len, 1, cfg, catalog, rng
    )
    eval_data = _generate_users(
        cfg.num_eval_users, cfg.seq_len, cfg.eval_future_steps, cfg, catalog, rng
    )

    # Compute empirical popularity from training traffic (exact realistic setting!)
    counts = np.bincount(train_data["items"].ravel(), minlength=cfg.num_items + 1).astype(np.float64)
    counts[0] = 0.0
    total = max(counts.sum(), 1.0)
    item_probs = (counts + 1.0) / (total + cfg.num_items)

    # Stratify items into Head (top 10% freq), Mid (10%-50%), Tail (bottom 50%)
    # Based on catalog rank sorted by training frequency
    order = np.argsort(-counts[1:]) + 1  # item ids sorted descending by count
    n = cfg.num_items
    tiers = np.zeros(n + 1, dtype=np.int64)  # 0=pad, 1=head, 2=mid, 3=tail
    head_cut = max(1, int(0.10 * n))
    mid_cut = max(head_cut + 1, int(0.50 * n))
    tiers[order[:head_cut]] = 1
    tiers[order[head_cut:mid_cut]] = 2
    tiers[order[mid_cut:]] = 3

    meta = {
        "num_items": cfg.num_items,
        "num_interests": cfg.num_interests,
        "item_counts": counts,
        "item_probs": item_probs,
        "item_tiers": tiers,
        "item_cluster": catalog["item_cluster"],
    }
    return (
        SyntheticGRDataset(train_data, cfg.seq_len),
        SyntheticGRDataset(eval_data, cfg.seq_len),
        meta,
    )
