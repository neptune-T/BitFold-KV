"""Softmax + RoPE + GQA + SwiGLU Generative Recommendation Transformer (LLM-GR / OneRec-style).

Mirrors modern LLM-based Generative Recommenders (Qwen2.5 / OpenOneRec / TIGER decoder):
- RMSNorm + SwiGLU FFN + Grouped-Query Attention (GQA) + RoPE + optional temporal bias.
- Identical `prefill_and_compress` and `incremental_eval_steps` hooks to `HSTURecModel` so
  Track 1, Track 2A, and Joint Synergy can be benchmarked apples-to-apples across BOTH
  attention paradigms (Pointwise SiLU+RAB vs Softmax+RoPE)!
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
class SoftmaxGRConfig:
    num_items: int = 8192
    num_actions: int = 4
    d_model: int = 256              # Scale to 1536 (1.7B) / 4096 (8B) on A800
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 4           # GQA-2 by default (realistic LLM-GR)
    head_dim: int = 32
    ffn_mult: float = 2.667
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    use_time_bias: bool = True
    num_time_buckets: int = 64
    dropout: float = 0.05
    cosine_head: bool = False       # L2-normalized scoring head (prevents tail norm collapse!)
    logit_scale: float = 20.0       # 1 / tau when cosine_head=True
    fast_time_basis: bool = False   # Zero-atomicAdd smooth log-time basis (~10x faster on A800!)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, T, D] using explicit positions [B, T]."""
    B, H, T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    # angles: [B, T, half]
    angles = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, half)
    cos = torch.cos(angles).unsqueeze(1)  # [B, 1, T, half]
    sin = torch.sin(angles).unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class SoftmaxGRBlock(nn.Module):
    """Single GQA Softmax + RoPE + SwiGLU Transformer block with optional temporal bias."""

    def __init__(self, cfg: SoftmaxGRConfig):
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.num_heads * cfg.head_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        self.attn_norm = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.d_model, bias=False)

        self.use_time_bias = cfg.use_time_bias
        self.fast_time_basis = cfg.fast_time_basis
        if cfg.use_time_bias:
            if cfg.fast_time_basis:
                self.time_basis_w = nn.Parameter(torch.randn(cfg.num_heads, 3) * 0.03)
            else:
                self.time_w = nn.Embedding(cfg.num_time_buckets, cfg.num_heads)
                nn.init.normal_(self.time_w.weight, mean=0.0, std=0.03)

        self.ffn_norm = RMSNorm(cfg.d_model)
        hidden = int(cfg.d_model * cfg.ffn_mult)
        self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def _time_bias(
        self,
        q_ts: torch.Tensor,
        k_ts: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.use_time_bias:
            return None
        if k_ts.dim() == 2:
            dt = (q_ts.unsqueeze(-1) - k_ts.unsqueeze(-2)).clamp_min(0).float()
            if self.fast_time_basis:
                u = (torch.log1p(dt) / 18.0).unsqueeze(1)  # [B, 1, T_q, T_k]
                H = self.num_heads
                return (
                    self.time_basis_w[:, 0].view(1, H, 1, 1) * u
                    + self.time_basis_w[:, 1].view(1, H, 1, 1) * (u * u)
                    + self.time_basis_w[:, 2].view(1, H, 1, 1) / (1.0 + u)
                )
            tb = torch.floor(torch.log1p(dt) * (self.cfg.num_time_buckets / 18.0)).long()
            tb = tb.clamp(0, self.cfg.num_time_buckets - 1)
            return self.time_w(tb).permute(0, 3, 1, 2).contiguous()
        else:
            n_rep = self.num_heads // k_ts.shape[1]
            kt = repeat_kv(k_ts, n_rep)
            dt = (q_ts.unsqueeze(1).unsqueeze(-1) - kt.unsqueeze(-2)).clamp_min(0).float()
            if self.fast_time_basis:
                u = torch.log1p(dt) / 18.0
                H = self.num_heads
                return (
                    self.time_basis_w[:, 0].view(1, H, 1, 1) * u
                    + self.time_basis_w[:, 1].view(1, H, 1, 1) * (u * u)
                    + self.time_basis_w[:, 2].view(1, H, 1, 1) / (1.0 + u)
                )
            tb = torch.floor(torch.log1p(dt) * (self.cfg.num_time_buckets / 18.0)).long()
            tb = tb.clamp(0, self.cfg.num_time_buckets - 1)
            h_idx = torch.arange(self.num_heads, device=q_ts.device).view(1, self.num_heads, 1, 1)
            return self.time_w.weight[tb, h_idx]

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ffn_norm(x)
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        timestamps: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_kv_and_attn: bool = False,
        obs_window: int = 16,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, positions, self.cfg.rope_theta)
        k = apply_rope(k, positions, self.cfg.rope_theta)

        n_rep = self.num_heads // self.num_kv_heads
        k_exp = repeat_kv(k, n_rep)
        v_exp = repeat_kv(v, n_rep)

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / (self.head_dim ** 0.5)
        tb = self._time_bias(timestamps, timestamps)
        if tb is not None:
            scores = scores + tb

        causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e9)
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask.unsqueeze(1).unsqueeze(2), -1e9)
        w = F.softmax(scores.float(), dim=-1).to(x.dtype)

        attn_out = torch.matmul(w, v_exp).transpose(1, 2).contiguous().view(B, T, self.q_dim)
        x = x + self.dropout(self.o_proj(attn_out))
        x = x + self.dropout(self._ffn(x))

        if not return_kv_and_attn:
            return x, None

        w_kv = w.float().view(B, self.num_kv_heads, n_rep, T, T).mean(dim=2)
        win = min(obs_window, T)
        return x, {
            "q": q,
            "k": k,
            "v": v,
            "last_window_attn": w_kv[:, :, -win:, :].mean(dim=-2),
            "cumulative_attn": w_kv.sum(dim=-2),
        }

    def forward_step_with_cache(
        self,
        x_step: torch.Tensor,
        pos_step: torch.Tensor,
        ts_step: torch.Tensor,
        hist_cache: CompressedLayerKV,
        suffix_k: Optional[torch.Tensor],
        suffix_v: Optional[torch.Tensor],
        suffix_ts: Optional[torch.Tensor],
        curv_damp: float = 1.0,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Joint Softmax over compressed history + exact recent suffix (exact log-sum-exp combine!)."""
        B, T_q, _ = x_step.shape
        h = self.attn_norm(x_step)
        q = self.q_proj(h).view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(h).view(B, T_q, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(h).view(B, T_q, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, pos_step, self.cfg.rope_theta)
        k_new = apply_rope(k_new, pos_step, self.cfg.rope_theta)

        if suffix_k is None:
            suf_k, suf_v, suf_ts = k_new, v_new, ts_step
        else:
            suf_k = torch.cat([suffix_k, k_new], dim=2)
            suf_v = torch.cat([suffix_v, v_new], dim=2)
            suf_ts = torch.cat([suffix_ts, ts_step], dim=1)

        # Concatenate compressed history + uncompressed suffix into unified Softmax!
        n_rep = self.num_heads // self.num_kv_heads
        kh = repeat_kv(hist_cache.k_hat, n_rep).float()
        vh = repeat_kv(hist_cache.v_hat, n_rep).float()
        mult_h = repeat_kv(hist_cache.multiplicity, n_rep).float()
        net_var_h = repeat_kv(hist_cache.net_var_coeff, n_rep).float()

        ks = repeat_kv(suf_k, n_rep).float()
        vs = repeat_kv(suf_v, n_rep).float()

        qf = q.float()
        scale = 1.0 / (self.head_dim ** 0.5)
        scores_h = torch.matmul(qf, kh.transpose(-2, -1)) * scale
        tb_h = self._time_bias(ts_step, hist_cache.timestamps)
        if tb_h is not None:
            scores_h = scores_h + tb_h.float()

        # Unified Net Curvature Compensation + log(multiplicity) on compressed history
        q_norm_sq_over_d = (qf * qf).sum(dim=-1, keepdim=True) / float(self.head_dim)
        curv_shift = (0.5 * q_norm_sq_over_d * net_var_h.unsqueeze(-2) * curv_damp).clamp(-4.0, 4.0)
        scores_h = scores_h + torch.log(mult_h.clamp_min(1e-6)).unsqueeze(-2) + curv_shift
        scores_h = scores_h.masked_fill(mult_h.unsqueeze(-2) < 0.5, -1e9)

        scores_s = torch.matmul(qf, ks.transpose(-2, -1)) * scale
        tb_s = self._time_bias(ts_step, suf_ts)
        if tb_s is not None:
            scores_s = scores_s + tb_s.float()

        all_scores = torch.cat([scores_h, scores_s], dim=-1)
        all_v = torch.cat([vh, vs], dim=-2)
        w = F.softmax(all_scores, dim=-1)
        attn_out = torch.matmul(w, all_v).to(x_step.dtype)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T_q, self.q_dim)
        x = x_step + self.o_proj(attn_out)
        x = x + self._ffn(x)

        w_hist = w[..., : kh.shape[2]] if return_weights else None
        return x, suf_k, suf_v, w_hist


class SoftmaxGRModel(nn.Module):
    """Full LLM-style Softmax + RoPE + GQA Generative Recommender."""

    attn_type: str = "softmax"

    def __init__(self, cfg: SoftmaxGRConfig):
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(cfg.num_items + 1, cfg.d_model, padding_idx=0)
        self.action_emb = nn.Embedding(cfg.num_actions, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([SoftmaxGRBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.action_emb.weight, mean=0.0, std=0.02)

    def embed(self, items: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.emb_drop(self.item_emb(items) + self.action_emb(actions))

    def score_all_items(self, h: torch.Tensor) -> torch.Tensor:
        h_n = self.final_norm(h)
        if self.cfg.cosine_head:
            h_u = F.normalize(h_n.float(), dim=-1).to(h.dtype)
            w_u = F.normalize(self.item_emb.weight.float(), dim=-1).to(h.dtype)
            logits = F.linear(h_u, w_u) * float(self.cfg.logit_scale)
        else:
            logits = F.linear(h_n, self.item_emb.weight)
        logits[..., 0] = -1e9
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
        step_items: torch.Tensor,
        step_timestamps: torch.Tensor,
        step_actions: torch.Tensor,
        start_pos: int,
        curv_damp: float = 1.0,
        return_last_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        B, F_steps = step_items.shape
        L = self.cfg.num_layers
        suffix_k: List[Optional[torch.Tensor]] = [None] * L
        suffix_v: List[Optional[torch.Tensor]] = [None] * L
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
                    suffix_ts=suffix_ts,
                    curv_damp=curv_damp,
                    return_weights=(return_last_weights and f == F_steps - 1),
                )
                suffix_k[l_idx] = sk
                suffix_v[l_idx] = sv
                if w_hist is not None:
                    step_weights.append(w_hist)

            suffix_ts = ts if suffix_ts is None else torch.cat([suffix_ts, ts], dim=1)
            all_logits.append(self.score_all_items(x[:, 0, :]))
            if return_last_weights and f == F_steps - 1:
                final_weights = step_weights

        return torch.stack(all_logits, dim=1), (final_weights if return_last_weights else None)
