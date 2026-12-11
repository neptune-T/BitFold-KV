"""Stratified Ranking Evaluation Metrics (Overall / Head / Mid / Tail / Dormant-Interest)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch


@torch.no_grad()
def compute_ranking_metrics(
    logits: torch.Tensor,                      # [N, V] predicted item scores
    targets: torch.Tensor,                     # [N] ground-truth target item IDs
    item_tiers: Optional[torch.Tensor] = None, # [V] 1=Head, 2=Mid, 3=Tail
    dormant_mask: Optional[torch.Tensor] = None,  # [N] bool: query revisited earlier interest
    ks: tuple = (10, 100),
) -> Dict[str, float]:
    """Compute exact full-catalog NDCG@K, HR@K, MRR + Head/Mid/Tail/Dormant stratified NDCG@100."""
    device = logits.device
    N, V = logits.shape
    targets = targets.to(device).long()

    # Exact rank of target item (0-indexed: 0 = top-1)
    target_scores = logits.gather(1, targets.unsqueeze(1))  # [N, 1]
    # Tie-breaking conservatively: count items strictly greater
    ranks = (logits > target_scores).sum(dim=1).float()     # [N], 0-indexed

    metrics: Dict[str, float] = {}
    for k in ks:
        hit = (ranks < float(k)).float()
        ndcg = hit / torch.log2(ranks + 2.0)
        metrics[f"HR@{k}"] = float(hit.mean().item())
        metrics[f"NDCG@{k}"] = float(ndcg.mean().item())

    metrics["MRR"] = float((1.0 / (ranks + 1.0)).mean().item())

    ndcg100 = ((ranks < 100.0).float() / torch.log2(ranks + 2.0))
    metrics["NDCG@100_SE"] = float(ndcg100.std(unbiased=True).item() / math.sqrt(max(N, 1))) if N > 1 else 0.0

    if item_tiers is not None:
        tiers = item_tiers.to(device)[targets.clamp(0, item_tiers.numel() - 1)]
        for tier_id, label in [(1, "Head"), (2, "Mid"), (3, "Tail")]:
            mask = tiers == tier_id
            if mask.any():
                vals = ndcg100[mask]
                metrics[f"{label}_NDCG@100"] = float(vals.mean().item())
                metrics[f"{label}_NDCG@100_SE"] = float(vals.std(unbiased=True).item() / math.sqrt(vals.numel())) if vals.numel() > 1 else 0.0
            else:
                metrics[f"{label}_NDCG@100"] = float("nan")
                metrics[f"{label}_NDCG@100_SE"] = float("nan")

    if dormant_mask is not None:
        dm = dormant_mask.to(device).bool()
        if dm.any():
            metrics["Dormant_NDCG@100"] = float(ndcg100[dm].mean().item())
        else:
            metrics["Dormant_NDCG@100"] = float("nan")

    return metrics


def relative_drop_pct(val: float, baseline: float) -> float:
    """Positive number means relative degradation (%) vs FP16 baseline. Target < 1.0%."""
    if math.isnan(val) or math.isnan(baseline) or abs(baseline) < 1e-9:
        return float("nan")
    return ((baseline - val) / baseline) * 100.0
