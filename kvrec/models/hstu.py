"""Faithful PyTorch HSTU (Hierarchical Sequential Transduction Unit) Backbone.

Implements Meta's ICML 2024 HSTU architecture with:
- Pointwise SiLU attention normalized by sequence length (NO Softmax!).
- Relative Attention Bias (RAB) over BOTH relative position AND log-bucketed relative timestamps.
- Gated residual output: Linear(LayerNorm(Attn(Q,K,V)) * U) + X.
- Clean Prefill + Compressed-KV Incremental Multi-Step Inference hooks for Track 1 & Track 2A!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    PrefillMeta,
    compressed_attention,
    repeat_kv,
)


@dataclass
class HSTUConfig:
    num_items: int = 8192
    num_actions: int = 4
    d_model: int = 256              # Scale to 1024 (1B) / 4096 (7B) on A800
    num_layers: int = 6             # Scale to 24 / 32 on A800
    num_heads: int = 8
    num_kv_heads: int = 8           # Supports GQA (e.g., 4 or 8)
    head_dim: int = 32              # Scale to 128 on A800
    max_seq_len: int = 1024         # Scale to 10240 on A800
    num_time_buckets: int = 64
    num_pos_buckets: int = 128
    dropout: float = 0.05
    cosine_head: bool = False       # Meta HSTU ICML 2024 L2-normalized scoring head (prevents tail norm collapse!)
    logit_scale: float = 20.0       # 1 / tau (tau = 0.05) when cosine_head=True
    fast_time_basis: bool = False   # Zero-atomicAdd smooth log-time basis + shared-batch pos_w (~10x faster on A800!)


class RelativeAttentionBias(nn.Module):
    """Relative position + log-bucketed (or zero-atomicAdd smooth basis) relative timestamp bias (HSTU RAB)."""

    def __init__(
        self,
        num_pos_buckets: int = 128,
        num_time_buckets: int = 64,
        num_heads: int = 8,
        fast_time_basis: bool = False,
    ):
        super().__init__()
        self.num_pos_buckets = num_pos_buckets
        self.num_time_buckets = num_time_buckets
        self.fast_time_basis = fast_time_basis
        self.pos_w = nn.Embedding(num_pos_buckets, num_heads)
        nn.init.normal_(self.pos_w.weight, mean=0.0, std=0.05)
        if fast_time_basis:
            self.time_basis_w = nn.Parameter(torch.randn(num_heads, 3) * 0.05)
        else:
            self.time_w = nn.Embedding(num_time_buckets, num_heads)
            nn.init.normal_(self.time_w.weight, mean=0.0, std=0.05)

    def _bucketize_log(self, delta: torch.Tensor, num_buckets: int) -> torch.Tensor:
        d = delta.clamp_min(0).float()
        b = torch.floor(torch.log1p(d) * (num_buckets / 18.0)).long()
        return b.clamp(0, num_buckets - 1)

    def _eval_time_basis(self, dt: torch.Tensor, num_q_heads: int) -> torch.Tensor:
        """dt: [B, T_q, T_k] or [B, H_q, T_q, T_k] -> [B, H_q, T_q, T_k] (zero atomicAdd!)."""
        u = torch.log1p(dt.clamp_min(0).float()) / 18.0
        if u.dim() == 3:
            u = u.unsqueeze(1)  # [B, 1, T_q, T_k]
        w0 = self.time_basis_w[:, 0].view(1, num_q_heads, 1, 1)
        w1 = self.time_basis_w[:, 1].view(1, num_q_heads, 1, 1)
        w2 = self.time_basis_w[:, 2].view(1, num_q_heads, 1, 1)
        return w0 * u + w1 * (u * u) + w2 / (1.0 + u)

    def forward(
        self,
        q_pos: torch.Tensor,        # [B, T_q]
        k_pos: torch.Tensor,        # [B, T_k] or [B, H_kv, T_k]
        q_ts: torch.Tensor,         # [B, T_q]
        k_ts: torch.Tensor,         # [B, T_k] or [B, H_kv, T_k]
        num_q_heads: int,
    ) -> torch.Tensor:
        """Returns RAB tensor of shape [B, H_q, T_q, T_k]."""
        if k_pos.dim() == 2:
            # Broadcast pos_w over [1, T_q, T_k] when positions are identical across batch (64x less atomicAdd!)
            if q_pos.shape[0] > 1 and self.fast_time_basis:
                dp1 = q_pos[:1].unsqueeze(-1) - k_pos[:1].unsqueeze(-2)
                pb1 = self._bucketize_log(dp1, self.num_pos_buckets)
                p_bias = self.pos_w(pb1).permute(0, 3, 1, 2)  # [1, H_q, T_q, T_k]
            else:
                dp = q_pos.unsqueeze(-1) - k_pos.unsqueeze(-2)
                pb = self._bucketize_log(dp, self.num_pos_buckets)
                p_bias = self.pos_w(pb).permute(0, 3, 1, 2)
            dt = q_ts.unsqueeze(-1) - k_ts.unsqueeze(-2)
            if self.fast_time_basis:
                t_bias = self._eval_time_basis(dt, num_q_heads).to(p_bias.dtype)
            else:
                tb = self._bucketize_log(dt, self.num_time_buckets)
                t_bias = self.time_w(tb).permute(0, 3, 1, 2)
            return (p_bias + t_bias).contiguous()
        else:
            n_rep = num_q_heads // k_pos.shape[1]
            kp = repeat_kv(k_pos, n_rep)
            kt = repeat_kv(k_ts, n_rep)
            dp = q_pos.unsqueeze(1).unsqueeze(-1) - kp.unsqueeze(-2)
            dt = q_ts.unsqueeze(1).unsqueeze(-1) - kt.unsqueeze(-2)
            pb = self._bucketize_log(dp, self.num_pos_buckets)
            head_idx = torch.arange(num_q_heads, device=q_pos.device).view(1, num_q_heads, 1, 1)
            p_bias = self.pos_w.weight[pb, head_idx]
            if self.fast_time_basis:
                t_bias = self._eval_time_basis(dt, num_q_heads).to(p_bias.dtype)
            else:
                tb = self._bucketize_log(dt, self.num_time_buckets)
                t_bias = self.time_w.weight[tb, head_idx]
            return p_bias + t_bias


class HSTUBlock(nn.Module):
    """Single HSTU layer with pointwise SiLU attention + RAB + gated residual."""

    def __init__(self, cfg: HSTUConfig):
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.num_heads * cfg.head_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        self.in_norm = nn.LayerNorm(cfg.d_model)
        # Joint projection into U, V, Q, K (faithful to HSTU)
        self.u_proj = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.q_proj = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)

        self.rab = RelativeAttentionBias(
            cfg.num_pos_buckets, cfg.num_time_buckets, cfg.num_heads, fast_time_basis=cfg.fast_time_basis
        )
        self.attn_norm = nn.LayerNorm(self.q_dim)
        self.out_proj = nn.Linear(self.q_dim, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def _project_uvqk(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h = self.in_norm(x)
        u = F.silu(self.u_proj(h))
        q = F.silu(self.q_proj(h)).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.silu(self.k_proj(h)).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = F.silu(self.v_proj(h)).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return u, q, k, v

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        timestamps: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_kv_and_attn: bool = False,
        obs_window: int = 16,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Standard causal training/prefill forward pass."""
        B, T, _ = x.shape
        u, q, k, v = self._project_uvqk(x)
        n_rep = self.num_heads // self.num_kv_heads
        k_exp = repeat_kv(k, n_rep)
        v_exp = repeat_kv(v, n_rep)

        scale = 1.0 / (self.head_dim ** 0.5)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
        rab = self.rab(positions, positions, timestamps, timestamps, self.num_heads)
        scores = scores + rab

        # Causal mask + causal per-position normalization (1 / (t + 1)) so prefill == incremental!
        causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
        w = F.silu(scores)
        w = w.masked_fill(~causal.unsqueeze(0).unsqueeze(0), 0.0)
        if valid_mask is not None:
            w = w.masked_fill(~valid_mask.unsqueeze(1).unsqueeze(2), 0.0)
        causal_denom = (positions.float() + 1.0).clamp_min(1.0).view(B, 1, T, 1)
        w = w / causal_denom

        attn_out = torch.matmul(w, v_exp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        y = self.out_proj(self.dropout(self.attn_norm(attn_out) * u))
        out = x + y

        if not return_kv_and_attn:
            return out, None

        # Collect attention summaries for baseline compressors (H2O / SnapKV)
        # Collapse Q heads to KV heads via mean over group
        abs_w = w.abs().view(B, self.num_kv_heads, n_rep, T, T).mean(dim=2)  # [B, H_kv, T, T]
        win = min(obs_window, T)
        last_win_attn = abs_w[:, :, -win:, :].mean(dim=-2)                   # [B, H_kv, T]
        cum_attn = abs_w.sum(dim=-2)                                         # [B, H_kv, T]
        return out, {
            "q": q,
            "k": k,
            "v": v,
            "last_window_attn": last_win_attn,
            "cumulative_attn": cum_attn,
        }

    def forward_step_with_cache(
        self,
        x_step: torch.Tensor,                # [B, 1, D_model]
        pos_step: torch.Tensor,              # [B, 1]
        ts_step: torch.Tensor,               # [B, 1]
        hist_cache: CompressedLayerKV,       # Compressed historical KV
        suffix_k: Optional[torch.Tensor],    # [B, H_kv, T_suf, D] uncompressed recent suffix
        suffix_v: Optional[torch.Tensor],
        suffix_pos: Optional[torch.Tensor],  # [B, T_suf]
        suffix_ts: Optional[torch.Tensor],
        curv_damp: float = 1.0,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-step autoregressive / next-request query attending to compressed history + suffix."""
        B, T_q, _ = x_step.shape
        u, q, k_new, v_new = self._project_uvqk(x_step)

        # Append new step to uncompressed suffix
        if suffix_k is None:
            suf_k, suf_v = k_new, v_new
            suf_pos, suf_ts = pos_step, ts_step
        else:
            suf_k = torch.cat([suffix_k, k_new], dim=2)
            suf_v = torch.cat([suffix_v, v_new], dim=2)
            suf_pos = torch.cat([suffix_pos, pos_step], dim=1)
            suf_ts = torch.cat([suffix_ts, ts_step], dim=1)

        T_suf = suf_k.shape[2]
        total_orig_len = hist_cache.orig_len + T_suf

        # 1) Attend over compressed history using Unified Debiased Attention
        rab_hist = self.rab(pos_step, hist_cache.positions, ts_step, hist_cache.timestamps, self.num_heads)
        # Temporarily set orig_len = total_orig_len for exact HSTU denominator
        hist_orig = hist_cache.orig_len
        hist_cache.orig_len = total_orig_len
        out_hist, w_hist = compressed_attention(
            q=q,
            cache=hist_cache,
            attn_type="silu",
            rel_bias=rab_hist,
            curv_damp=curv_damp,
            return_weights=return_weights,
        )
        hist_cache.orig_len = hist_orig

        # 2) Attend over exact uncompressed suffix (typically 1-4 recent query steps)
        n_rep = self.num_heads // self.num_kv_heads
        sk_exp = repeat_kv(suf_k, n_rep)
        sv_exp = repeat_kv(suf_v, n_rep)
        rab_suf = self.rab(pos_step, suf_pos, ts_step, suf_ts, self.num_heads)
        s_suf = torch.matmul(q.float(), sk_exp.float().transpose(-2, -1)) / (self.head_dim ** 0.5) + rab_suf.float()
        w_suf = F.silu(s_suf) / float(max(total_orig_len, 1))
        out_suf = torch.matmul(w_suf, sv_exp.float()).to(q.dtype)

        attn_out = (out_hist + out_suf).transpose(1, 2).contiguous().view(B, T_q, self.q_dim)
        y = self.out_proj(self.attn_norm(attn_out) * u)
        return x_step + y, suf_k, suf_v, w_hist


class HSTURecModel(nn.Module):
    """Full Generative Recommendation HSTU Model with Emb Table + Full-Space Scoring Head."""

    attn_type: str = "silu"

    def __init__(self, cfg: HSTUConfig):
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(cfg.num_items + 1, cfg.d_model, padding_idx=0)
        self.action_emb = nn.Embedding(cfg.num_actions, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([HSTUBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.action_emb.weight, mean=0.0, std=0.02)

    def embed(self, items: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.emb_drop(self.item_emb(items) + self.action_emb(actions))

    def score_all_items(self, h: torch.Tensor) -> torch.Tensor:
        """Full-space item projection against tied item embeddings: [..., num_items + 1]."""
        h_n = self.final_norm(h)
        if self.cfg.cosine_head:
            h_u = F.normalize(h_n.float(), dim=-1).to(h.dtype)
            w_u = F.normalize(self.item_emb.weight.float(), dim=-1).to(h.dtype)
            logits = F.linear(h_u, w_u) * float(self.cfg.logit_scale)
        else:
            logits = F.linear(h_n, self.item_emb.weight)
        logits[..., 0] = -1e9  # mask PAD
        return logits

    def forward_hidden(
        self,
        items: torch.Tensor,
        timestamps: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        B, T = items.shape
        pos = torch.arange(T, device=items.device).unsqueeze(0).expand(B, T)
        valid_mask = items != 0
        x = self.embed(items, actions)
        for blk in self.blocks:
            x, _ = blk(x, pos, timestamps, valid_mask=valid_mask, return_kv_and_attn=False)
        return x

    def forward(
        self,
        items: torch.Tensor,
        timestamps: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        return self.score_all_items(self.forward_hidden(items, timestamps, actions))

    @torch.no_grad()
    def prefill_and_compress(
        self,
        items: torch.Tensor,
        timestamps: torch.Tensor,
        actions: torch.Tensor,
        compressor: BaseKVCompressor,
        item_probs: Optional[torch.Tensor] = None,
        item_tiers: Optional[torch.Tensor] = None,
        item_clusters: Optional[torch.Tensor] = None,
        obs_window: int = 16,
    ) -> Tuple[torch.Tensor, List[CompressedLayerKV], Dict[int, Dict[str, torch.Tensor]]]:
        """Run prefill over history, compress every layer's KV cache, and return last hidden + caches."""
        B, T = items.shape
        pos = torch.arange(T, device=items.device).unsqueeze(0).expand(B, T)
        valid_mask = items != 0
        x = self.embed(items, actions)

        layer_caches: List[CompressedLayerKV] = []
        raw_info: Dict[int, Dict[str, torch.Tensor]] = {}

        init_meta = PrefillMeta(
            item_ids=items,
            timestamps=timestamps,
            actions=actions,
            positions=pos,
            attn_type=self.attn_type,
            num_layers=self.cfg.num_layers,
            item_probs=item_probs,
            item_tiers=item_tiers,
            item_clusters=item_clusters,
            valid_mask=valid_mask,
        )
        compressor.begin_prefill(self.cfg.num_layers, init_meta)

        for l_idx, blk in enumerate(self.blocks):
            x, info = blk(
                x,
                pos,
                timestamps,
                valid_mask=valid_mask,
                return_kv_and_attn=True,
                obs_window=obs_window,
            )
            assert info is not None
            meta = PrefillMeta(
                item_ids=items,
                timestamps=timestamps,
                actions=actions,
                positions=pos,
                attn_type=self.attn_type,
                num_layers=self.cfg.num_layers,
                item_probs=item_probs,
                item_tiers=item_tiers,
                item_clusters=item_clusters,
                last_window_attn=info["last_window_attn"],
                cumulative_attn=info["cumulative_attn"],
                valid_mask=valid_mask,
            )
            cache = compressor.compress_layer(l_idx, info["k"], info["v"], meta)
            layer_caches.append(cache)
            layer_caches = compressor.progressive_update(l_idx, layer_caches, meta)
            raw_info[l_idx] = info

        return x, layer_caches, raw_info

    @torch.no_grad()
    def incremental_eval_steps(
        self,
        hist_caches: List[CompressedLayerKV],
        step_items: torch.Tensor,         # [B, F] future step input items
        step_timestamps: torch.Tensor,    # [B, F]
        step_actions: torch.Tensor,       # [B, F]
        start_pos: int,
        curv_damp: float = 1.0,
        return_last_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Run F sequential future requests against persistent compressed history KV caches.

        Returns:
            logits: [B, F, num_items + 1] predictions after each step!
            weights_list: optional attention weights from the final step per layer.
        """
        B, F_steps = step_items.shape
        L = self.cfg.num_layers
        suffix_k: List[Optional[torch.Tensor]] = [None] * L
        suffix_v: List[Optional[torch.Tensor]] = [None] * L
        suffix_pos: Optional[torch.Tensor] = None
        suffix_ts: Optional[torch.Tensor] = None

        all_logits = []
        final_weights: List[torch.Tensor] = []

        for f in range(F_steps):
            it = step_items[:, f : f + 1]
            ts = step_timestamps[:, f : f + 1]
            ac = step_actions[:, f : f + 1]
            ps = torch.full((B, 1), start_pos + f, device=it.device, dtype=torch.long)

            x = self.embed(it, ac)
            step_weights: List[torch.Tensor] = []
            for l_idx, blk in enumerate(self.blocks):
                x, sk, sv, w_hist = blk.forward_step_with_cache(
                    x_step=x,
                    pos_step=ps,
                    ts_step=ts,
                    hist_cache=hist_caches[l_idx],
                    suffix_k=suffix_k[l_idx],
                    suffix_v=suffix_v[l_idx],
                    suffix_pos=suffix_pos,
                    suffix_ts=suffix_ts,
                    curv_damp=curv_damp,
                    return_weights=(return_last_weights and f == F_steps - 1),
                )
                suffix_k[l_idx] = sk
                suffix_v[l_idx] = sv
                if w_hist is not None:
                    step_weights.append(w_hist)

            suffix_pos = ps if suffix_pos is None else torch.cat([suffix_pos, ps], dim=1)
            suffix_ts = ts if suffix_ts is None else torch.cat([suffix_ts, ts], dim=1)
            all_logits.append(self.score_all_items(x[:, 0, :]))
            if return_last_weights and f == F_steps - 1:
                final_weights = step_weights

        return torch.stack(all_logits, dim=1), (final_weights if return_last_weights else None)
