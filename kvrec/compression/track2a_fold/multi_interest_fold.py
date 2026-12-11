"""Track 2A Proposed Method: Query-Agnostic Mass-Conserving Multi-Interest KV Folding.

Core Innovations (100% Training-Free, Vectorized PyTorch, works on Softmax & HSTU SiLU):
1. `use_tail_anchor_gate`:
   - Protects the recent window (`recent_ratio`) AND high-self-information long-tail /
     strong-action / interest-transition anchors (`anchor_ratio`) as exact unfolded singletons!
2. `use_multi_interest_cluster`:
   - Groups the remaining redundant historical bulk into semantic-temporal micro-clusters
     via fast 2-iteration spherical k-means in Key space (augmented with normalized time &
     optional coarse Semantic-ID / category embeddings so distinct interests NEVER mix!).
3. `use_mass_and_moment_comp`:
   - Preserves EXACT 1st-order mass (`multiplicity = n_c`, sum n_c = T_orig) AND computes
     exact 2nd-order intra-cluster dispersion `sigma_fold^2 = mean(||k_j - k_bar||^2) / d`,
     setting `net_var_coeff = +sigma_fold^2` (POSITIVE Jensen correction!).
4. `use_layer_adaptive`:
   - Optional depth-aware budget schedule: shallow layers keep finer item resolution,
     deeper layers fold user-level intent trajectories more aggressively under the same
     global average retention ratio!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    CompressionStats,
    PrefillMeta,
)


@dataclass
class MultiInterestFoldConfig:
    keep_ratio: float = 0.50             # Global average retained slots / orig tokens
    recent_ratio: float = 0.22           # Fraction of retained budget dedicated to recent window
    anchor_ratio: float = 0.30           # Fraction of retained budget dedicated to long-tail/strong anchors
    use_tail_anchor_gate: bool = True    # Protect long-tail + strong actions + interest switches
    use_multi_interest_cluster: bool = True  # Spherical multi-interest clustering vs temporal merge
    use_mass_and_moment_comp: bool = True    # Multiplicity n_c + positive 2nd-order +sigma_fold^2
    use_layer_adaptive: bool = True      # Keep more in shallow layers, fold deeper layers harder
    kmeans_iters: int = 3
    time_weight: float = 0.20            # Temporal smoothness weight during clustering
    cluster_prior_weight: float = 0.35   # Weight on coarse category / Semantic ID prefix if available
    alpha_tail: float = 0.50
    gamma_action: float = 0.30
    delta_switch: float = 0.20           # Bonus for interest-transition trigger tokens
    # RecBitFold v2 extensions (default off -> 100% backwards-compatible with v1 HSTU/Softmax-GR!)
    attn_anchor_weight: float = 0.0      # Blend weight on max-pooled observation-window attention
    attn_pool_kernel: int = 5            # SnapKV-style 1D max-pool kernel to protect full item spans
    use_span_local_fold: bool = False    # Never merge bulk tokens across item_span_ids boundaries
    use_entropy_multiplicity: bool = False  # Softmax attention-weighted centroid + n_eff = exp(gamma * H(p_c))
    multiplicity_power: float = 1.0      # Damping exponent gamma in [0, 1] on entropy effective multiplicity
    per_head_selection: bool = False     # Independent per-KV-head anchor & Pre-RoPE folding (RecBitFold v2.5)


def _layer_keep_ratio(layer_idx: int, num_layers: int, base_ratio: float, adaptive: bool) -> float:
    if not adaptive or num_layers <= 1:
        return base_ratio
    # Linear schedule centered at base_ratio: shallow (+20% relative), deep (-20% relative)
    frac = float(layer_idx) / float(num_layers - 1)  # 0.0 -> 1.0
    delta = 0.20 * min(base_ratio, 1.0 - base_ratio)
    r = base_ratio + delta * (1.0 - 2.0 * frac)
    return float(max(0.10, min(0.95, r)))


def _compute_anchor_scores(meta: PrefillMeta, hist_end: int, cfg: MultiInterestFoldConfig) -> torch.Tensor:
    """Compute query-agnostic long-tail + strong-action + transition-trigger priority [B, hist_end]."""
    B = meta.item_ids.shape[0]
    device = meta.item_ids.device
    items_h = meta.item_ids[:, :hist_end]

    # 1) Long-tail self-information -log p(item) (or direct per-token structural/tail rarity)
    if meta.token_rarity is not None:
        si = meta.token_rarity[:, :hist_end].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    elif meta.item_probs is not None:
        pr = meta.item_probs.to(device=device, dtype=torch.float32)
        p_tok = pr[items_h.clamp(0, pr.numel() - 1)].clamp_min(1e-9)
        si = -torch.log(p_tok)
        si = (si - si.amin(dim=-1, keepdim=True)) / (si.amax(dim=-1, keepdim=True) - si.amin(dim=-1, keepdim=True)).clamp_min(1e-6)
    else:
        si = torch.zeros((B, hist_end), device=device)

    # 2) Strong interaction weight (purchase > cart > click)
    act = (meta.actions[:, :hist_end].float() / 2.0).clamp(0.0, 1.0)

    # 3) Interest-switch trigger (where coarse cluster changes or long timestamp jump occurs)
    ts_h = meta.timestamps[:, :hist_end].float()
    dt = torch.zeros_like(ts_h)
    if hist_end > 1:
        dt[:, 1:] = (ts_h[:, 1:] - ts_h[:, :-1]).clamp_min(0.0)
    log_dt = torch.log1p(dt)
    switch = log_dt / log_dt.amax(dim=-1, keepdim=True).clamp_min(1e-6)
    if meta.item_clusters is not None and hist_end > 1:
        cl_map = meta.item_clusters.to(device)
        c_h = cl_map[items_h.clamp(0, cl_map.numel() - 1)]
        c_diff = torch.zeros((B, hist_end), device=device)
        c_diff[:, 1:] = (c_h[:, 1:] != c_h[:, :-1]).float()
        switch = 0.5 * switch + 0.5 * c_diff

    score = cfg.alpha_tail * si + cfg.gamma_action * act + cfg.delta_switch * switch

    # 4) Optional observation-window attention guidance (1D max-pooled so full item ID/title spans stay intact!)
    if cfg.attn_anchor_weight > 0.0 and meta.last_window_attn is not None:
        aw = meta.last_window_attn[:, :, :hist_end].float().mean(dim=1)  # [B, hist_end]
        k_sz = int(cfg.attn_pool_kernel)
        if k_sz > 1 and hist_end >= k_sz:
            aw = F.max_pool1d(aw.unsqueeze(1), kernel_size=k_sz, stride=1, padding=k_sz // 2).squeeze(1)
            aw = aw[:, :hist_end]
        # Log-compressed normalization prevents single BOS spike from washing out item titles
        aw_mean = aw.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        aw_log = torch.log1p((aw / aw_mean).clamp_min(0.0))
        aw_norm = aw_log / aw_log.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        w_a = float(min(max(cfg.attn_anchor_weight, 0.0), 1.0))
        score = (1.0 - w_a) * score + w_a * aw_norm

    # Always pin initial Attention Sink tokens (positions 0..3) as unfolded anchors for LLM/Qwen backbones!
    n_sink = min(4, hist_end)
    score[:, :n_sink] = 1e6
    if meta.valid_mask is not None:
        score = score.masked_fill(~meta.valid_mask[:, :hist_end], -1e9)
    return score


def _aggregate_assigned_clusters(
    k_bulk: torch.Tensor,          # [B, H, N, D]
    v_bulk: torch.Tensor,          # [B, H, N, D]
    ts_bulk: torch.Tensor,         # [B, N]
    pos_bulk: torch.Tensor,        # [B, N]
    valid_bulk: torch.Tensor,      # [B, N] float (1.0 valid, 0.0 pad)
    assign: torch.Tensor,          # [B, N] long in [0, C)
    C: int,
    attn_bulk: Optional[torch.Tensor] = None,  # [B, N] optional non-negative attention weights
    use_entropy_multiplicity: bool = False,
    multiplicity_power: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate bulk tokens into C clusters with exact 1st+2nd moments.

    When `use_entropy_multiplicity=True` and `attn_bulk` is provided:
      - Computes attention-weighted centroids (k_bar, v_bar, pos_bar) so salient tokens dominate.
      - Sets effective multiplicity n_eff(c) = exp(H(p_c)) in [1, n_c], which smoothly unifies:
          * Uniform weights (HSTU / query-agnostic): n_eff(c) = n_c (exact mass conservation)
          * Peaked Softmax weights (1 salient + filler): n_eff(c) -> 1.0 (zero logit bloat!).
    """
    B, H, N, D = k_bulk.shape
    device = k_bulk.device
    kf = k_bulk.float()
    vf = v_bulk.float()
    tok_valid = valid_bulk.float()  # [B, N]

    idx_4d = assign.view(B, 1, N, 1).expand(B, H, N, D)
    idx_3d = assign.view(B, 1, N).expand(B, H, N)

    cnt = torch.zeros((B, 1, C), device=device, dtype=torch.float32)
    cnt.scatter_add_(2, assign.view(B, 1, N), tok_valid.view(B, 1, N))
    empty_mask = cnt < 0.5  # [B, 1, C]

    if use_entropy_multiplicity and attn_bulk is not None:
        # Attention-weighted moments + entropy effective multiplicity n_eff = exp(H(p))
        w_tok = (attn_bulk.float().clamp_min(0.0) + 1e-8) * tok_valid  # [B, N]
        w_sum = torch.zeros((B, C), device=device, dtype=torch.float32)
        w_sum.scatter_add_(1, assign, w_tok)
        w_parent = torch.gather(w_sum.clamp_min(1e-12), 1, assign)
        p_tok = (w_tok / w_parent) * tok_valid  # [B, N], sums to 1 per non-empty cluster

        p_4d = p_tok.view(B, 1, N, 1)
        p_3d = p_tok.view(B, 1, N)

        k_mean = torch.zeros((B, H, C, D), device=device, dtype=torch.float32)
        v_mean = torch.zeros((B, H, C, D), device=device, dtype=torch.float32)
        k_sq = torch.zeros((B, H, C), device=device, dtype=torch.float32)
        k_mean.scatter_add_(2, idx_4d, kf * p_4d)
        v_mean.scatter_add_(2, idx_4d, vf * p_4d)
        k_sq.scatter_add_(2, idx_3d, kf.pow(2).mean(dim=-1) * p_3d)
        fold_var = (k_sq - k_mean.pow(2).mean(dim=-1)).clamp_min(0.0).masked_fill(empty_mask, 0.0)

        ts_f = torch.zeros((B, C), device=device, dtype=torch.float32)
        pos_f = torch.zeros((B, C), device=device, dtype=torch.float32)
        ts_f.scatter_add_(1, assign, ts_bulk.float() * p_tok)
        pos_f.scatter_add_(1, assign, pos_bulk.float() * p_tok)
        ts_mean = ts_f.round().long()
        pos_mean = pos_f.round().long()

        # Entropy H(p_c) = -sum_{j in c} p_j log(p_j) -> n_eff = exp(gamma * H(p_c)) in [1, n_c]
        neg_p_log_p = torch.where(p_tok > 1e-12, -p_tok * torch.log(p_tok.clamp_min(1e-12)), torch.zeros_like(p_tok))
        ent = torch.zeros((B, C), device=device, dtype=torch.float32)
        ent.scatter_add_(1, assign, neg_p_log_p)
        n_eff = torch.exp((ent * float(multiplicity_power)).clamp(0.0, 12.0)).unsqueeze(1)  # [B, 1, C]
        n_eff = torch.where(empty_mask, torch.zeros_like(n_eff), n_eff)
        mult = n_eff.expand(B, H, C).clone()
    else:
        k_sum = torch.zeros((B, H, C, D), device=device, dtype=torch.float32)
        v_sum = torch.zeros((B, H, C, D), device=device, dtype=torch.float32)
        k_sq_sum = torch.zeros((B, H, C), device=device, dtype=torch.float32)
        tv_4d = tok_valid.view(B, 1, N, 1)
        tv_3d = tok_valid.view(B, 1, N)

        k_sum.scatter_add_(2, idx_4d, kf * tv_4d)
        v_sum.scatter_add_(2, idx_4d, vf * tv_4d)
        k_sq_sum.scatter_add_(2, idx_3d, kf.pow(2).mean(dim=-1) * tv_3d)

        safe_cnt = cnt.clamp_min(1.0)
        k_mean = k_sum / safe_cnt.unsqueeze(-1)
        v_mean = v_sum / safe_cnt.unsqueeze(-1)
        fold_var = (k_sq_sum / safe_cnt - k_mean.pow(2).mean(dim=-1)).clamp_min(0.0).masked_fill(empty_mask, 0.0)

        ts_sum = torch.zeros((B, C), device=device, dtype=torch.float32)
        pos_sum = torch.zeros((B, C), device=device, dtype=torch.float32)
        ts_sum.scatter_add_(1, assign, ts_bulk.float() * tok_valid)
        pos_sum.scatter_add_(1, assign, pos_bulk.float() * tok_valid)
        ts_mean = (ts_sum / safe_cnt.squeeze(1)).round().long()
        pos_mean = (pos_sum / safe_cnt.squeeze(1)).round().long()
        mult = cnt.expand(B, H, C).clone()

    return k_mean.to(k_bulk.dtype), v_mean.to(v_bulk.dtype), ts_mean, pos_mean, mult, fold_var


def _build_span_local_assign(span_bulk: torch.Tensor, n_clusters: int) -> Optional[torch.Tensor]:
    """Build span-respecting local sub-bucket assignments [B, N] in [0, C) (NEVER crosses item boundaries!)."""
    B, N = span_bulk.shape
    device = span_bulk.device
    C = min(n_clusters, N)
    assigns = []
    for b in range(B):
        spans_b = span_bulk[b]
        uniq_s, counts = torch.unique_consecutive(spans_b, return_counts=True)
        S = int(uniq_s.numel())
        if C < S:
            return None  # Fall back to global spherical k-means when fewer slots than item spans
        counts_np = counts.detach().cpu().tolist()
        # Every item span gets >= 1 prototype; distribute remaining (C - S) proportionally to (count - 1)
        rem = C - S
        excess = [max(0, c - 1) for c in counts_np]
        tot_exc = sum(excess)
        if tot_exc == 0:
            alloc = [1] * S
        else:
            alloc = [1 + min(e, int(rem * e / tot_exc)) for e in excess]
            leftover = C - sum(alloc)
            if leftover > 0:
                order = sorted(range(S), key=lambda i: -(counts_np[i] - alloc[i]))
                for idx in order:
                    if leftover <= 0:
                        break
                    if alloc[idx] < counts_np[idx]:
                        alloc[idx] += 1
                        leftover -= 1

        # Build monotonic local sub-bucket IDs strictly inside each item span
        parts = []
        offset = 0
        for c_len, k_s in zip(counts_np, alloc):
            if k_s >= c_len:
                local_ids = torch.arange(offset, offset + c_len, device=device, dtype=torch.long)
            else:
                local_ids = offset + (torch.arange(c_len, device=device, dtype=torch.long) * k_s) // c_len
            parts.append(local_ids)
            offset += k_s
        assigns.append(torch.cat(parts, dim=0))
    return torch.stack(assigns, dim=0)


def _fold_bulk_spherical_kmeans(
    k_bulk: torch.Tensor,          # [B, H, N, D]
    v_bulk: torch.Tensor,          # [B, H, N, D]
    ts_bulk: torch.Tensor,         # [B, N]
    pos_bulk: torch.Tensor,        # [B, N]
    valid_bulk: torch.Tensor,      # [B, N] float
    clusters_bulk: Optional[torch.Tensor],  # [B, N] optional coarse interest ids
    n_clusters: int,
    cfg: MultiInterestFoldConfig,
    span_bulk: Optional[torch.Tensor] = None,
    attn_bulk: Optional[torch.Tensor] = None,
    attn_type: str = "softmax",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold N bulk tokens into `n_clusters` prototypes preserving 1st+2nd moments."""
    B, H, N, D = k_bulk.shape
    device = k_bulk.device
    C = min(n_clusters, N)
    use_ent = bool(cfg.use_entropy_multiplicity and attn_bulk is not None and attn_type == "softmax")

    if C == N:
        zeros = torch.zeros((B, H, N), device=device, dtype=torch.float32)
        mult = valid_bulk.float().unsqueeze(1).expand(B, H, N).clone()
        return k_bulk, v_bulk, ts_bulk, pos_bulk, mult, zeros

    # Fast exact Item-Span-Respecting Local Folding (zero cross-item contamination & minimal RoPE spread!)
    if cfg.use_span_local_fold and span_bulk is not None:
        span_assign = _build_span_local_assign(span_bulk, C)
        if span_assign is not None:
            return _aggregate_assigned_clusters(
                k_bulk, v_bulk, ts_bulk, pos_bulk, valid_bulk, span_assign, C,
                attn_bulk=attn_bulk, use_entropy_multiplicity=use_ent,
                multiplicity_power=cfg.multiplicity_power,
            )

    kf = k_bulk.float()

    # Build clustering feature per token [B, N, F_feat]
    k_flat = F.normalize(kf.permute(0, 2, 1, 3).reshape(B, N, H * D), dim=-1)
    t_coord = torch.linspace(-1.0, 1.0, N, device=device).view(1, N, 1).expand(B, N, 1) * cfg.time_weight
    feat_parts = [k_flat, t_coord]

    if clusters_bulk is not None and cfg.cluster_prior_weight > 0:
        max_c = int(clusters_bulk.max().item()) + 1
        gen = torch.Generator(device="cpu").manual_seed(777)
        c_dim = min(16, max(4, H * D // 8))
        c_emb = F.normalize(torch.randn((max_c, c_dim), generator=gen), dim=-1).to(device)
        feat_parts.append(c_emb[clusters_bulk.clamp(0, max_c - 1)] * cfg.cluster_prior_weight)

    feats = F.normalize(torch.cat(feat_parts, dim=-1), dim=-1)  # [B, N, F]

    # Deterministic strided initialization along sequence (guarantees full temporal+interest coverage!)
    init_idx = torch.linspace(0, N - 1, C, device=device).long()
    centroids = feats[:, init_idx, :].clone()  # [B, C, F]

    assign = torch.zeros((B, N), device=device, dtype=torch.long)
    for _ in range(max(1, cfg.kmeans_iters)):
        sim = torch.bmm(feats, centroids.transpose(1, 2))
        assign = sim.argmax(dim=-1)  # [B, N]

        F_dim = feats.shape[-1]
        c_sum = torch.zeros((B, C, F_dim), device=device, dtype=torch.float32)
        c_cnt = torch.zeros((B, C, 1), device=device, dtype=torch.float32)
        c_sum.scatter_add_(1, assign.unsqueeze(-1).expand(B, N, F_dim), feats)
        c_cnt.scatter_add_(1, assign.unsqueeze(-1), torch.ones((B, N, 1), device=device))
        non_empty = c_cnt > 0.5
        centroids = torch.where(non_empty, F.normalize(c_sum / c_cnt.clamp_min(1.0), dim=-1), centroids)

    return _aggregate_assigned_clusters(
        k_bulk, v_bulk, ts_bulk, pos_bulk, valid_bulk, assign, C,
        attn_bulk=attn_bulk, use_entropy_multiplicity=use_ent,
        multiplicity_power=cfg.multiplicity_power,
    )


class MultiInterestFoldCompressor(BaseKVCompressor):
    """Our Track 2A Prototype: Query-Agnostic Mass-Conserving Multi-Interest KV Folding."""

    def __init__(self, cfg: MultiInterestFoldConfig, name: Optional[str] = None):
        self.cfg = cfg
        self.name = name or f"T2A_Ours_MIFold_{int(cfg.keep_ratio*100)}pct"

    def fold_layer_tensors(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
    ) -> Tuple[CompressedLayerKV, torch.Tensor, torch.Tensor]:
        """Fold one layer and ALSO return `(is_anchor_mask, fold_mult)` for Joint Synergy!

        Supports both shared-head (`[B, M]` positions) and per-KV-head (`[B, H, M]` positions
        when `cfg.per_head_selection=True` and `meta.last_window_attn` is provided).
        """
        B, H, T, D = k.shape
        if self.cfg.per_head_selection and H > 1 and meta.last_window_attn is not None:
            def _exp_bh(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
                if t is None:
                    return None
                return t.unsqueeze(1).expand(B, H, T).reshape(B * H, T)

            meta_bh = PrefillMeta(
                item_ids=_exp_bh(meta.item_ids),
                timestamps=_exp_bh(meta.timestamps),
                actions=_exp_bh(meta.actions),
                positions=_exp_bh(meta.positions),
                attn_type=meta.attn_type,
                num_layers=meta.num_layers,
                item_probs=meta.item_probs,
                item_tiers=meta.item_tiers,
                item_clusters=meta.item_clusters,
                last_window_attn=meta.last_window_attn.reshape(B * H, 1, T),
                cumulative_attn=(
                    meta.cumulative_attn.reshape(B * H, 1, T)
                    if meta.cumulative_attn is not None
                    else None
                ),
                valid_mask=_exp_bh(meta.valid_mask),
                token_rarity=_exp_bh(meta.token_rarity),
                token_span_ids=_exp_bh(meta.token_span_ids),
            )
            c_bh, anc_bh, mult_bh = self._fold_layer_shared(
                layer_idx, k.reshape(B * H, 1, T, D), v.reshape(B * H, 1, T, D), meta_bh
            )
            M_act = c_bh.k_hat.shape[2]
            orig_bytes = float(B * H * T * D * 2 * 2)
            comp_bytes = float(B * H * M_act * D * 2 * 2)
            extra_meta = float(B * H * M_act * 4 + (B * H * M_act * 2 if self.cfg.use_mass_and_moment_comp else 0))
            stats = CompressionStats(
                orig_tokens=T, comp_tokens=M_act, head_dim=D, num_kv_heads=H, batch_size=B,
                orig_bytes=orig_bytes, comp_bytes=comp_bytes, extra_meta_bytes=extra_meta,
            )
            cache = CompressedLayerKV(
                k_hat=c_bh.k_hat.view(B, H, M_act, D),
                v_hat=c_bh.v_hat.view(B, H, M_act, D),
                timestamps=c_bh.timestamps.view(B, H, M_act),
                positions=c_bh.positions.view(B, H, M_act),
                multiplicity=c_bh.multiplicity.view(B, H, M_act),
                net_var_coeff=c_bh.net_var_coeff.view(B, H, M_act),
                orig_len=T,
                stats=stats,
                key_quant_var=c_bh.key_quant_var.view(B, H, M_act) if c_bh.key_quant_var is not None else None,
                key_fold_var=c_bh.key_fold_var.view(B, H, M_act) if c_bh.key_fold_var is not None else None,
                slot_bitwidths=c_bh.slot_bitwidths.view(B, H, M_act) if c_bh.slot_bitwidths is not None else None,
            )
            return cache, anc_bh.view(B, H, M_act), mult_bh.view(B, H, M_act)

        return self._fold_layer_shared(layer_idx, k, v, meta)

    def _fold_layer_shared(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
    ) -> Tuple[CompressedLayerKV, torch.Tensor, torch.Tensor]:
        """Core shared-head folding (reused per-head via [B, H] -> [B*H, 1])."""
        B, H, T, D = k.shape
        device = k.device
        cfg = self.cfg

        layer_ratio = _layer_keep_ratio(layer_idx, meta.num_layers, cfg.keep_ratio, cfg.use_layer_adaptive)
        M = max(2, min(T, int(round(layer_ratio * T))))

        if M >= T:
            orig_bytes = float(B * H * T * D * 2 * 2)
            stats = CompressionStats(T, T, D, H, B, orig_bytes, orig_bytes, 0.0)
            valid_all = meta.valid_mask.float() if meta.valid_mask is not None else (meta.timestamps > 0).float()
            ones = valid_all.unsqueeze(1).expand(B, H, T).clone()
            zeros = torch.zeros((B, H, T), device=device, dtype=torch.float32)
            cache = CompressedLayerKV(
                k_hat=k, v_hat=v, timestamps=meta.timestamps, positions=meta.positions,
                multiplicity=ones, net_var_coeff=zeros, orig_len=T, stats=stats,
                key_quant_var=zeros, key_fold_var=zeros,
                slot_bitwidths=torch.full((B, H, T), 16.0, device=device),
            )
            return cache, torch.ones((B, T), device=device, dtype=torch.bool), valid_all

        # Exact validity tensor: ALWAYS prefer meta.valid_mask (fixes BOS pos=0 having ts=0 on HF models!)
        valid_full = (
            meta.valid_mask.to(device=device, dtype=torch.float32)
            if meta.valid_mask is not None
            else (meta.timestamps > 0).float()
        )
        attn_full = (
            meta.last_window_attn.float().mean(dim=1)
            if meta.last_window_attn is not None
            else None
        )
        span_full = meta.token_span_ids.to(device) if meta.token_span_ids is not None else None

        # Allocate retained budget M across: Recent Window + Protected Long-Tail Anchors + Folded Bulk
        n_recent = max(1, min(M - 1, int(round(cfg.recent_ratio * M))))
        hist_end = T - n_recent
        rem_budget = M - n_recent

        if cfg.use_tail_anchor_gate and hist_end > 2 and rem_budget > 1:
            n_anchor = max(1, min(rem_budget - 1, int(round(cfg.anchor_ratio * M)), hist_end - 1))
        else:
            n_anchor = 0
        n_fold = max(1, rem_budget - n_anchor)

        # 1) Select protected Long-Tail / Strong-Action / Switch / Attention Anchors in [0, hist_end)
        if n_anchor > 0:
            anchor_scores = _compute_anchor_scores(meta, hist_end, cfg)
            anchor_idx = torch.topk(anchor_scores, k=n_anchor, dim=-1).indices  # [B, n_anchor]
            is_anchor_hist = torch.zeros((B, hist_end), device=device, dtype=torch.bool)
            is_anchor_hist.scatter_(1, anchor_idx, True)
            anchor_idx_sorted, _ = torch.sort(anchor_idx, dim=-1)
            bulk_len = hist_end - n_anchor
            bulk_idx_sorted = torch.sort(
                torch.argsort(is_anchor_hist.long(), dim=-1, stable=True)[:, :bulk_len], dim=-1
            ).values

            idx_a_4d = anchor_idx_sorted.view(B, 1, n_anchor, 1).expand(B, H, n_anchor, D)
            k_anc = torch.gather(k[:, :, :hist_end, :], dim=2, index=idx_a_4d)
            v_anc = torch.gather(v[:, :, :hist_end, :], dim=2, index=idx_a_4d)
            ts_anc = torch.gather(meta.timestamps[:, :hist_end], dim=1, index=anchor_idx_sorted)
            pos_anc = torch.gather(meta.positions[:, :hist_end], dim=1, index=anchor_idx_sorted)
            valid_anc = torch.gather(valid_full[:, :hist_end], dim=1, index=anchor_idx_sorted)

            idx_b_4d = bulk_idx_sorted.view(B, 1, bulk_len, 1).expand(B, H, bulk_len, D)
            k_bulk = torch.gather(k[:, :, :hist_end, :], dim=2, index=idx_b_4d)
            v_bulk = torch.gather(v[:, :, :hist_end, :], dim=2, index=idx_b_4d)
            ts_bulk = torch.gather(meta.timestamps[:, :hist_end], dim=1, index=bulk_idx_sorted)
            pos_bulk = torch.gather(meta.positions[:, :hist_end], dim=1, index=bulk_idx_sorted)
            valid_bulk = torch.gather(valid_full[:, :hist_end], dim=1, index=bulk_idx_sorted)
            attn_bulk = torch.gather(attn_full[:, :hist_end], dim=1, index=bulk_idx_sorted) if attn_full is not None else None
            span_bulk = torch.gather(span_full[:, :hist_end], dim=1, index=bulk_idx_sorted) if span_full is not None else None
            if meta.item_clusters is not None:
                cl_map = meta.item_clusters.to(device)
                cl_all = cl_map[meta.item_ids[:, :hist_end].clamp(0, cl_map.numel() - 1)]
                cl_bulk = torch.gather(cl_all, dim=1, index=bulk_idx_sorted)
            else:
                cl_bulk = None
        else:
            k_anc = v_anc = ts_anc = pos_anc = valid_anc = None
            k_bulk = k[:, :, :hist_end, :]
            v_bulk = v[:, :, :hist_end, :]
            ts_bulk = meta.timestamps[:, :hist_end]
            pos_bulk = meta.positions[:, :hist_end]
            valid_bulk = valid_full[:, :hist_end]
            attn_bulk = attn_full[:, :hist_end] if attn_full is not None else None
            span_bulk = span_full[:, :hist_end] if span_full is not None else None
            if meta.item_clusters is not None:
                cl_map = meta.item_clusters.to(device)
                cl_bulk = cl_map[meta.item_ids[:, :hist_end].clamp(0, cl_map.numel() - 1)]
            else:
                cl_bulk = None

        # 2) Fold bulk tokens into `n_fold` prototypes
        if cfg.use_multi_interest_cluster:
            k_f, v_f, ts_f, pos_f, mult_f, fvar_f = _fold_bulk_spherical_kmeans(
                k_bulk, v_bulk, ts_bulk, pos_bulk, valid_bulk, cl_bulk, n_fold, cfg,
                span_bulk=span_bulk, attn_bulk=attn_bulk, attn_type=meta.attn_type,
            )
        else:
            N_b = k_bulk.shape[2]
            C = min(n_fold, N_b)
            b_ids = torch.linspace(0, C - 1e-4, N_b, device=device).long().unsqueeze(0).expand(B, N_b)
            use_ent = bool(cfg.use_entropy_multiplicity and attn_bulk is not None and meta.attn_type == "softmax")
            k_f, v_f, ts_f, pos_f, mult_f, fvar_f = _aggregate_assigned_clusters(
                k_bulk, v_bulk, ts_bulk, pos_bulk, valid_bulk, b_ids, C,
                attn_bulk=attn_bulk, use_entropy_multiplicity=use_ent,
            )

        # 3) Concatenate [Folded Bulk | Protected Anchors | Recent Window]
        k_rec = k[:, :, hist_end:, :]
        v_rec = v[:, :, hist_end:, :]
        ts_rec = meta.timestamps[:, hist_end:]
        pos_rec = meta.positions[:, hist_end:]
        valid_rec = valid_full[:, hist_end:]

        parts_k = [k_f]
        parts_v = [v_f]
        parts_ts = [ts_f]
        parts_pos = [pos_f]
        parts_mult = [mult_f]
        parts_fvar = [fvar_f]
        parts_is_anc = [torch.zeros((B, k_f.shape[2]), device=device, dtype=torch.bool)]

        if n_anchor > 0 and k_anc is not None:
            parts_k.append(k_anc)
            parts_v.append(v_anc)
            parts_ts.append(ts_anc)
            parts_pos.append(pos_anc)
            anc_v = valid_anc.unsqueeze(1).expand(B, H, n_anchor)
            parts_mult.append(anc_v)
            parts_fvar.append(torch.zeros((B, H, n_anchor), device=device))
            parts_is_anc.append(torch.ones((B, n_anchor), device=device, dtype=torch.bool))

        parts_k.append(k_rec)
        parts_v.append(v_rec)
        parts_ts.append(ts_rec)
        parts_pos.append(pos_rec)
        rec_v = valid_rec.unsqueeze(1).expand(B, H, n_recent)
        parts_mult.append(rec_v)
        parts_fvar.append(torch.zeros((B, H, n_recent), device=device))
        parts_is_anc.append(torch.ones((B, n_recent), device=device, dtype=torch.bool))

        k_out = torch.cat(parts_k, dim=2)
        v_out = torch.cat(parts_v, dim=2)
        ts_out = torch.cat(parts_ts, dim=1)
        pos_out = torch.cat(parts_pos, dim=1)
        mult_out = torch.cat(parts_mult, dim=2)
        fvar_out = torch.cat(parts_fvar, dim=2)
        anchor_mask_out = torch.cat(parts_is_anc, dim=1)  # [B, M_actual]
        M_actual = k_out.shape[2]

        if cfg.use_mass_and_moment_comp:
            eff_mult = mult_out
            net_var = fvar_out  # POSITIVE sign: compensates Jensen folding under-estimation!
            # Metadata: 1 FP16 multiplicity + 1 FP16 fold_var per folded slot (shared/per-head)
            extra_meta = float(B * M_actual * 4 + B * H * k_f.shape[2] * 2)
        else:
            eff_mult = torch.where(mult_out > 0.5, torch.ones_like(mult_out), torch.zeros_like(mult_out))
            net_var = torch.zeros_like(fvar_out)
            extra_meta = float(B * M_actual * 4)

        orig_bytes = float(B * H * T * D * 2 * 2)
        comp_bytes = float(B * H * M_actual * D * 2 * 2)
        stats = CompressionStats(
            orig_tokens=T,
            comp_tokens=M_actual,
            head_dim=D,
            num_kv_heads=H,
            batch_size=B,
            orig_bytes=orig_bytes,
            comp_bytes=comp_bytes,
            extra_meta_bytes=extra_meta,
        )
        cache = CompressedLayerKV(
            k_hat=k_out,
            v_hat=v_out,
            timestamps=ts_out,
            positions=pos_out,
            multiplicity=eff_mult,
            net_var_coeff=net_var,
            orig_len=T,
            stats=stats,
            key_quant_var=torch.zeros_like(fvar_out),
            key_fold_var=fvar_out,
            slot_bitwidths=torch.full((B, H, M_actual), 16.0, device=device),
        )
        return cache, anchor_mask_out, mult_out[:, 0, :]

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        cache, _, _ = self.fold_layer_tensors(layer_idx, k, v, meta)
        return cache
