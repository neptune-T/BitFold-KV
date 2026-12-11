"""Track 2A Sequence-Length / Token Compression Baselines.

Includes:
1. StreamingLLMCompressor: Attention Sink + Recent Sliding Window.
2. H2OCompressor (NeurIPS'23): Heavy-Hitter cumulative attention + Recent Window.
3. SnapKVCompressor (NeurIPS'24): Last observation-window attention top-k + Recent Window
   (specifically exposes the Query-Agnostic Persistence failure in Generative Recommendation!).
4. SimpleKVMergerCompressor: Naive cosine merging without long-tail protection or 2nd-order
   mass/curvature compensation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    CompressionStats,
    PrefillMeta,
)


def _gather_tokens_per_head(
    k: torch.Tensor,
    v: torch.Tensor,
    meta: PrefillMeta,
    keep_idx: torch.Tensor,  # [B, H, M] sorted indices in [0, T-1]
) -> CompressedLayerKV:
    """Gather selected token indices [B, H, M] for token-eviction baselines (no mass scaling)."""
    B, H, T, D = k.shape
    M = keep_idx.shape[-1]
    idx_exp = keep_idx.unsqueeze(-1).expand(B, H, M, D)
    k_sel = torch.gather(k, dim=2, index=idx_exp)
    v_sel = torch.gather(v, dim=2, index=idx_exp)

    ts_exp = meta.timestamps.unsqueeze(1).expand(B, H, T)
    pos_exp = meta.positions.unsqueeze(1).expand(B, H, T)
    ts_sel = torch.gather(ts_exp, dim=2, index=keep_idx)
    pos_sel = torch.gather(pos_exp, dim=2, index=keep_idx)

    orig_bytes = float(B * H * T * D * 2 * 2)
    comp_bytes = float(B * H * M * D * 2 * 2)
    # Position/timestamp index metadata (4B per kept slot)
    extra_meta = float(B * H * M * 4)

    stats = CompressionStats(
        orig_tokens=T,
        comp_tokens=M,
        head_dim=D,
        num_kv_heads=H,
        batch_size=B,
        orig_bytes=orig_bytes,
        comp_bytes=comp_bytes,
        extra_meta_bytes=extra_meta,
    )
    ones = torch.ones((B, H, M), device=k.device, dtype=torch.float32)
    if meta.valid_mask is not None:
        vm_exp = meta.valid_mask.unsqueeze(1).expand(B, H, T)
        ones = torch.gather(vm_exp.float(), dim=2, index=keep_idx)
    zeros = torch.zeros((B, H, M), device=k.device, dtype=torch.float32)
    return CompressedLayerKV(
        k_hat=k_sel,
        v_hat=v_sel,
        timestamps=ts_sel,
        positions=pos_sel,
        multiplicity=ones,
        net_var_coeff=zeros,
        orig_len=T,
        stats=stats,
        key_quant_var=zeros,
        key_fold_var=zeros,
        slot_bitwidths=torch.full((B, H, M), 16.0, device=k.device),
    )


class StreamingLLMCompressor(BaseKVCompressor):
    """Baseline 1: StreamingLLM (Initial Sink tokens + Recent Sliding Window)."""

    def __init__(self, keep_ratio: float = 0.5, sink_tokens: int = 4):
        self.keep_ratio = keep_ratio
        self.sink_tokens = sink_tokens
        self.name = f"T2A_StreamingLLM_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, _ = k.shape
        M = max(1, min(T, int(round(self.keep_ratio * T))))
        sink = min(self.sink_tokens, M // 4)
        recent = M - sink
        idx_1d = torch.cat(
            [
                torch.arange(0, sink, device=k.device),
                torch.arange(T - recent, T, device=k.device),
            ],
            dim=0,
        )
        keep_idx = idx_1d.view(1, 1, M).expand(B, H, M)
        return _gather_tokens_per_head(k, v, meta, keep_idx)


class H2OCompressor(BaseKVCompressor):
    """Baseline 2: H2O (Heavy-Hitter Oracle via cumulative prefill attention + Recent Window)."""

    def __init__(self, keep_ratio: float = 0.5, recent_ratio: float = 0.25):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.name = f"T2A_H2O_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, _ = k.shape
        M = max(1, min(T, int(round(self.keep_ratio * T))))
        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent

        recent_idx = torch.arange(hist_end, T, device=k.device).view(1, 1, n_recent).expand(B, H, n_recent)
        if n_hh > 0 and hist_end > 0:
            scores = meta.cumulative_attn
            if scores is None:
                scores = k.float().norm(dim=-1)
            hist_scores = scores[:, :, :hist_end].clone()
            if meta.valid_mask is not None:
                hist_scores = hist_scores.masked_fill(~meta.valid_mask[:, None, :hist_end], -1e9)
            hh_idx = torch.topk(hist_scores, k=min(n_hh, hist_end), dim=-1).indices
            keep_idx = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1).values
        else:
            keep_idx = recent_idx

        return _gather_tokens_per_head(k, v, meta, keep_idx)


class SnapKVCompressor(BaseKVCompressor):
    """Baseline 3: SnapKV (Observation-Window attention pooling + Recent Window).

    Exposes the fundamental Query-Agnostic Persistence failure in GR: scores history purely
    against the *most recent* request's observation window, evicting dormant user interests!
    """

    def __init__(self, keep_ratio: float = 0.5, recent_ratio: float = 0.25, pool_kernel: int = 5):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.pool_kernel = pool_kernel
        self.name = f"T2A_SnapKV_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, _ = k.shape
        M = max(1, min(T, int(round(self.keep_ratio * T))))
        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_sel = M - n_recent
        hist_end = T - n_recent

        recent_idx = torch.arange(hist_end, T, device=k.device).view(1, 1, n_recent).expand(B, H, n_recent)
        if n_sel > 0 and hist_end > 0:
            scores = meta.last_window_attn
            if scores is None:
                scores = k.float().norm(dim=-1)
            hist_scores = scores[:, :, :hist_end].clone()
            # SnapKV local max/avg pooling along sequence axis (assumes NLP local smoothness!)
            if self.pool_kernel > 1 and hist_end >= self.pool_kernel:
                pad = self.pool_kernel // 2
                hist_scores = F.max_pool1d(
                    hist_scores.reshape(B * H, 1, hist_end),
                    kernel_size=self.pool_kernel,
                    stride=1,
                    padding=pad,
                ).reshape(B, H, hist_end)
            if meta.valid_mask is not None:
                hist_scores = hist_scores.masked_fill(~meta.valid_mask[:, None, :hist_end], -1e9)
            sel_idx = torch.topk(hist_scores, k=min(n_sel, hist_end), dim=-1).indices
            keep_idx = torch.sort(torch.cat([sel_idx, recent_idx], dim=-1), dim=-1).values
        else:
            keep_idx = recent_idx

        return _gather_tokens_per_head(k, v, meta, keep_idx)


class SimpleKVMergerCompressor(BaseKVCompressor):
    """Baseline 4: Naive Uniform Strided/Adjacent KV Merging (no tail gate, no mass/curv compensation)."""

    def __init__(self, keep_ratio: float = 0.5, recent_ratio: float = 0.20):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.name = f"T2A_NaiveMerge_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        M = max(1, min(T, int(round(self.keep_ratio * T))))
        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_merge = M - n_recent
        hist_end = T - n_recent

        if n_merge <= 0 or hist_end <= 0:
            idx = torch.arange(T - M, T, device=k.device).view(1, 1, M).expand(B, H, M)
            return _gather_tokens_per_head(k, v, meta, idx)

        # Partition history [0, hist_end) into `n_merge` contiguous temporal buckets and average
        bucket_ids = torch.linspace(0, n_merge - 1e-4, hist_end, device=k.device).long()
        k_hist = k[:, :, :hist_end, :].float()
        v_hist = v[:, :, :hist_end, :].float()

        k_sum = torch.zeros((B, H, n_merge, D), device=k.device, dtype=torch.float32)
        v_sum = torch.zeros((B, H, n_merge, D), device=k.device, dtype=torch.float32)
        cnt = torch.zeros((1, 1, n_merge, 1), device=k.device, dtype=torch.float32)

        b_exp = bucket_ids.view(1, 1, hist_end, 1).expand(B, H, hist_end, D)
        k_sum.scatter_add_(2, b_exp, k_hist)
        v_sum.scatter_add_(2, b_exp, v_hist)
        cnt.scatter_add_(2, bucket_ids.view(1, 1, hist_end, 1), torch.ones((1, 1, hist_end, 1), device=k.device))

        k_m = (k_sum / cnt.clamp_min(1.0)).to(k.dtype)
        v_m = (v_sum / cnt.clamp_min(1.0)).to(v.dtype)

        # Average timestamps & positions per bucket
        ts_h = meta.timestamps[:, :hist_end].float()
        pos_h = meta.positions[:, :hist_end].float()
        ts_sum = torch.zeros((B, n_merge), device=k.device)
        pos_sum = torch.zeros((B, n_merge), device=k.device)
        b_2d = bucket_ids.view(1, hist_end).expand(B, hist_end)
        ts_sum.scatter_add_(1, b_2d, ts_h)
        pos_sum.scatter_add_(1, b_2d, pos_h)
        cnt_1d = cnt.view(1, n_merge).clamp_min(1.0)
        ts_m = (ts_sum / cnt_1d).long()
        pos_m = (pos_sum / cnt_1d).long()

        k_out = torch.cat([k_m, k[:, :, hist_end:, :]], dim=2)
        v_out = torch.cat([v_m, v[:, :, hist_end:, :]], dim=2)
        ts_out = torch.cat([ts_m, meta.timestamps[:, hist_end:]], dim=1)
        pos_out = torch.cat([pos_m, meta.positions[:, hist_end:]], dim=1)

        orig_bytes = float(B * H * T * D * 2 * 2)
        comp_bytes = float(B * H * M * D * 2 * 2)
        stats = CompressionStats(
            orig_tokens=T,
            comp_tokens=M,
            head_dim=D,
            num_kv_heads=H,
            batch_size=B,
            orig_bytes=orig_bytes,
            comp_bytes=comp_bytes,
            extra_meta_bytes=float(B * M * 4),
        )
        ones = torch.ones((B, H, M), device=k.device, dtype=torch.float32)
        zeros = torch.zeros((B, H, M), device=k.device, dtype=torch.float32)
        return CompressedLayerKV(
            k_hat=k_out,
            v_hat=v_out,
            timestamps=ts_out,
            positions=pos_out,
            multiplicity=ones,
            net_var_coeff=zeros,
            orig_len=T,
            stats=stats,
            key_quant_var=zeros,
            key_fold_var=zeros,
            slot_bitwidths=torch.full((B, H, M), 16.0, device=k.device),
        )


class DynamicKVCompressor(BaseKVCompressor):
    """Baseline 5: DynamicKV (Zhou et al., arXiv:2412.14838) — Task-Aware Adaptive Layer Budget.

    Faithfully implements DynamicKV's two core mechanisms:
      1. Temporary maximum retention (`max_ratio_mult * keep_ratio`) using observation-window
         max-pooled attention scores (SnapKV-style) at each layer.
      2. Periodic progressive cache updates every `update_interval` (m) layers: runs the
         global Top-K counting function Phi across layers [0..l] to compute layer-specific
         budgets C_j in [C_min, C_max] summing to (l + 1) * M_avg, then progressively trims
         preceding layers' KV caches!
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.25,
        max_ratio_mult: float = 1.50,
        min_ratio_mult: float = 0.50,
        update_interval: int = 2,
        pool_kernel: int = 5,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.max_ratio_mult = max_ratio_mult
        self.min_ratio_mult = min_ratio_mult
        self.update_interval = update_interval
        self.pool_kernel = pool_kernel
        self.name = f"T2A_DynamicKV_{int(keep_ratio*100)}pct"
        self._layer_scores: dict = {}
        self._layer_recent_n: dict = {}
        self._num_layers: int = 1

    def begin_prefill(self, num_layers: int, meta: PrefillMeta) -> None:
        self._layer_scores = {}
        self._layer_recent_n = {}
        self._num_layers = num_layers

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, _ = k.shape
        M_avg = max(2, min(T, int(round(self.keep_ratio * T))))
        M_max = max(M_avg, min(T, int(round(self.keep_ratio * self.max_ratio_mult * T))))
        n_recent = min(M_avg, max(1, int(round(self.recent_ratio * M_avg))))
        hist_end = T - n_recent

        # Compute pooled observation-window attention scores for historical tokens
        scores = meta.last_window_attn
        if scores is None:
            scores = k.float().norm(dim=-1)
        hist_scores = scores[:, :, :hist_end].clone()
        if self.pool_kernel > 1 and hist_end >= self.pool_kernel:
            pad = self.pool_kernel // 2
            hist_scores = F.max_pool1d(
                hist_scores.reshape(B * H, 1, hist_end),
                kernel_size=self.pool_kernel,
                stride=1,
                padding=pad,
            ).reshape(B, H, hist_end)
        if meta.valid_mask is not None:
            hist_scores = hist_scores.masked_fill(~meta.valid_mask[:, None, :hist_end], -1e9)

        # Temporarily retain up to M_max tokens: top (M_max - n_recent) history + n_recent
        n_sel_max = min(hist_end, max(0, M_max - n_recent))
        recent_idx = torch.arange(hist_end, T, device=k.device).view(1, 1, n_recent).expand(B, H, n_recent)
        if n_sel_max > 0:
            top_vals, top_idx = torch.topk(hist_scores, k=n_sel_max, dim=-1)
            # Keep indices sorted chronologically & track corresponding pooled scores for progressive trim
            order = torch.argsort(top_idx, dim=-1)
            sel_idx = torch.gather(top_idx, dim=-1, index=order)
            sel_scores = torch.gather(top_vals, dim=-1, index=order)
            keep_idx = torch.cat([sel_idx, recent_idx], dim=-1)
            # Recent tokens get +inf so progressive trimming only trims historical slots
            slot_scores = torch.cat(
                [sel_scores, torch.full((B, H, n_recent), 1e9, device=k.device)], dim=-1
            )
        else:
            keep_idx = recent_idx
            slot_scores = torch.full((B, H, n_recent), 1e9, device=k.device)

        self._layer_scores[layer_idx] = slot_scores
        self._layer_recent_n[layer_idx] = n_recent
        return _gather_tokens_per_head(k, v, meta, keep_idx)

    def progressive_update(
        self,
        layer_idx: int,
        layer_caches: list,
        meta: PrefillMeta,
    ) -> list:
        """DynamicKV periodic global counting Phi + progressive trimming every `m` layers."""
        is_last = (layer_idx == self._num_layers - 1)
        if not is_last and ((layer_idx + 1) % max(1, self.update_interval) != 0):
            return layer_caches

        L_cur = layer_idx + 1
        T = layer_caches[0].orig_len
        B, H, _, D = layer_caches[0].k_hat.shape
        device = layer_caches[0].k_hat.device

        M_avg = max(2, min(T, int(round(self.keep_ratio * T))))
        M_min = max(self._layer_recent_n[0] + 1, int(round(self.keep_ratio * self.min_ratio_mult * T)))
        M_max = max(M_avg, min(T, int(round(self.keep_ratio * self.max_ratio_mult * T))))

        # Global Top-K counting function Phi over historical scores across layers [0..layer_idx]
        # Note: On unnormalized HSTU, raw attention scales can vary across layers — faithful to DynamicKV!
        hist_score_list = []
        layer_hist_lens = []
        for l in range(L_cur):
            sc = self._layer_scores[l]
            nr = self._layer_recent_n[l]
            hs = sc[:, :, :-nr] if nr < sc.shape[-1] else sc[:, :, :0]
            hist_score_list.append(hs.reshape(-1))
            layer_hist_lens.append(hs.shape[-1])

        all_hs = torch.cat(hist_score_list, dim=0)
        total_hist_budget = max(L_cur, L_cur * (M_avg - self._layer_recent_n[0]))
        global_k = min(all_hs.numel(), int(total_hist_budget * B * H))

        if global_k > 0 and all_hs.numel() > 0:
            thresh = torch.topk(all_hs, k=global_k).values[-1]
            counts = []
            for l in range(L_cur):
                sc = self._layer_scores[l]
                nr = self._layer_recent_n[l]
                hs = sc[:, :, :-nr]
                # Average count per (batch, head) above global threshold
                c_l = float((hs >= thresh).float().sum().item()) / float(max(B * H, 1))
                counts.append(c_l)
        else:
            counts = [float(M_avg - self._layer_recent_n[l]) for l in range(L_cur)]

        # Normalize per-layer target budgets to match exact global budget L_cur * M_avg
        tot_c = sum(counts)
        target_hist_total = float(L_cur * M_avg - sum(self._layer_recent_n[l] for l in range(L_cur)))
        budgets = []
        for l in range(L_cur):
            nr = self._layer_recent_n[l]
            cur_len = layer_caches[l].k_hat.shape[2]
            if tot_c > 1e-6:
                h_l = target_hist_total * (counts[l] / tot_c)
            else:
                h_l = target_hist_total / float(L_cur)
            b_l = int(round(nr + h_l))
            b_l = max(M_min, min(M_max, cur_len, b_l))
            budgets.append(b_l)

        # Progressively trim any layer whose current length exceeds its updated budget b_l
        for l in range(L_cur):
            cache = layer_caches[l]
            cur_len = cache.k_hat.shape[2]
            b_l = budgets[l]
            if b_l < cur_len:
                sc = self._layer_scores[l]  # [B, H, cur_len]
                top_idx = torch.topk(sc, k=b_l, dim=-1).indices
                top_idx, _ = torch.sort(top_idx, dim=-1)
                idx_4d = top_idx.unsqueeze(-1).expand(B, H, b_l, D)
                k_new = torch.gather(cache.k_hat, dim=2, index=idx_4d)
                v_new = torch.gather(cache.v_hat, dim=2, index=idx_4d)
                ts_new = torch.gather(cache.timestamps, dim=2, index=top_idx)
                pos_new = torch.gather(cache.positions, dim=2, index=top_idx)
                sc_new = torch.gather(sc, dim=2, index=top_idx)
                self._layer_scores[l] = sc_new

                orig_bytes = float(B * H * T * D * 2 * 2)
                comp_bytes = float(B * H * b_l * D * 2 * 2)
                stats = CompressionStats(
                    orig_tokens=T,
                    comp_tokens=b_l,
                    head_dim=D,
                    num_kv_heads=H,
                    batch_size=B,
                    orig_bytes=orig_bytes,
                    comp_bytes=comp_bytes,
                    extra_meta_bytes=float(B * H * b_l * 4),
                )
                ones = torch.ones((B, H, b_l), device=device, dtype=torch.float32)
                zeros = torch.zeros((B, H, b_l), device=device, dtype=torch.float32)
                layer_caches[l] = CompressedLayerKV(
                    k_hat=k_new,
                    v_hat=v_new,
                    timestamps=ts_new,
                    positions=pos_new,
                    multiplicity=ones,
                    net_var_coeff=zeros,
                    orig_len=T,
                    stats=stats,
                    key_quant_var=zeros,
                    key_fold_var=zeros,
                    slot_bitwidths=torch.full((B, H, b_l), 16.0, device=device),
                )

        return layer_caches


class PyramidKVCompressor(BaseKVCompressor):
    """Baseline 6: PyramidKV (Cai et al., 2024) — Linear Pyramidal Layer Budget (More Shallow, Less Deep).

    Directly tests our Anti-PyramidKV 2D Depth Law: PyramidKV allocates MORE token slots to
    shallow layers (`M_0 = M_avg * (1 + alpha)`) and FEWER slots to deep layers
    (`M_{L-1} = M_avg * (1 - alpha)`), using SnapKV observation-window max-pooled attention per head.
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.25,
        pyramid_beta: float = 0.45,
        pool_kernel: int = 5,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.pyramid_beta = pyramid_beta
        self.pool_kernel = pool_kernel
        self.name = f"T2A_PyramidKV_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, _ = k.shape
        L = max(1, meta.num_layers)
        if L > 1:
            # Linear pyramidal decay from shallow (l=0: +beta) to deep (l=L-1: -beta), exact mean = keep_ratio!
            frac = float(layer_idx) / float(L - 1)
            delta = self.pyramid_beta * min(self.keep_ratio, 1.0 - self.keep_ratio)
            r_l = max(0.08, min(0.95, self.keep_ratio + delta * (1.0 - 2.0 * frac)))
        else:
            r_l = self.keep_ratio

        M = max(2, min(T, int(round(r_l * T))))
        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent

        recent_idx = torch.arange(hist_end, T, device=k.device).view(1, 1, n_recent).expand(B, H, n_recent)
        if n_hh > 0 and hist_end > 0:
            if meta.last_window_attn is not None:
                scores = meta.last_window_attn[:, :, :hist_end].float()
            elif meta.cumulative_attn is not None:
                scores = meta.cumulative_attn[:, :, :hist_end].float()
            else:
                scores = k[:, :, :hist_end, :].float().norm(dim=-1)
            if self.pool_kernel > 1 and hist_end >= self.pool_kernel:
                s_flat = scores.reshape(B * H, 1, hist_end)
                s_pool = F.max_pool1d(s_flat, kernel_size=self.pool_kernel, stride=1, padding=self.pool_kernel // 2)
                scores = s_pool.reshape(B, H, -1)[:, :, :hist_end]
            n_sink = min(4, hist_end)
            scores = scores.clone()
            scores[:, :, :n_sink] = 1e6
            if meta.valid_mask is not None:
                scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices
            keep_idx, _ = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1)
        else:
            keep_idx = recent_idx
        return _gather_tokens_per_head(k, v, meta, keep_idx)


class CaMKVMergerCompressor(BaseKVCompressor):
    """Baseline 7: CaM / KVMerger (Zhang et al., ICML 2024) — Evicted-into-Retained Value Merging.

    Retains top-attention + recent tokens per head (like SnapKV), and merges evicted historical
    Values into their highest-cosine-similarity retained neighbor (weighted by attention/count)
    WITHOUT mass multiplicity `log(n_c)` or opposite-sign curvature compensation.
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.25,
        pool_kernel: int = 5,
        merge_alpha: float = 0.35,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.pool_kernel = pool_kernel
        self.merge_alpha = merge_alpha
        self.name = f"T2A_CaM_Merge_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        M = max(2, min(T, int(round(self.keep_ratio * T))))
        if M >= T:
            idx = torch.arange(T, device=device).view(1, 1, T).expand(B, H, T)
            return _gather_tokens_per_head(k, v, meta, idx)

        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent

        if meta.last_window_attn is not None:
            scores = meta.last_window_attn[:, :, :hist_end].float()
        elif meta.cumulative_attn is not None:
            scores = meta.cumulative_attn[:, :, :hist_end].float()
        else:
            scores = k[:, :, :hist_end, :].float().norm(dim=-1)
        if self.pool_kernel > 1 and hist_end >= self.pool_kernel:
            s_flat = scores.reshape(B * H, 1, hist_end)
            scores = F.max_pool1d(s_flat, kernel_size=self.pool_kernel, stride=1, padding=self.pool_kernel // 2).reshape(B, H, -1)[:, :, :hist_end]

        scores = scores.clone()
        scores[:, :, : min(4, hist_end)] = 1e6
        if meta.valid_mask is not None:
            scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)

        hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices  # [B, H, n_hh]
        is_kept = torch.zeros((B, H, hist_end), device=device, dtype=torch.bool)
        is_kept.scatter_(2, hh_idx, True)

        # Merge evicted values into their nearest retained historical key (cosine similarity)
        n_evict = hist_end - n_hh
        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)
        keep_idx, _ = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1)
        cache = _gather_tokens_per_head(k, v, meta, keep_idx)

        if n_evict > 0 and n_hh > 0:
            ev_idx = torch.argsort(is_kept.long(), dim=-1, stable=True)[:, :, :n_evict]  # False(0) first
            hh_sorted, _ = torch.sort(hh_idx, dim=-1)
            k_kept = torch.gather(k[:, :, :hist_end, :], 2, hh_sorted.unsqueeze(-1).expand(B, H, n_hh, D)).float()
            v_kept = torch.gather(v[:, :, :hist_end, :], 2, hh_sorted.unsqueeze(-1).expand(B, H, n_hh, D)).float()
            k_ev = torch.gather(k[:, :, :hist_end, :], 2, ev_idx.unsqueeze(-1).expand(B, H, n_evict, D)).float()
            v_ev = torch.gather(v[:, :, :hist_end, :], 2, ev_idx.unsqueeze(-1).expand(B, H, n_evict, D)).float()
            if meta.valid_mask is not None:
                ev_valid = torch.gather(meta.valid_mask[:, :hist_end].unsqueeze(1).expand(B, H, hist_end).float(), 2, ev_idx)
            else:
                ev_valid = torch.ones((B, H, n_evict), device=device)

            # Nearest retained key in cosine similarity (chunked over evicted tokens to bound VRAM at 8K!)
            kn_kept = F.normalize(k_kept, dim=-1).reshape(B * H, n_hh, D)
            kn_ev = F.normalize(k_ev, dim=-1).reshape(B * H, n_evict, D)
            v_ev_f = (v_ev * ev_valid.unsqueeze(-1)).reshape(B * H, n_evict, D)
            ev_v_f = ev_valid.reshape(B * H, n_evict, 1)

            v_acc = torch.zeros((B * H, n_hh, D), device=device, dtype=torch.float32)
            c_acc = torch.zeros((B * H, n_hh, 1), device=device, dtype=torch.float32)
            chunk = 1024
            for st in range(0, n_evict, chunk):
                ed = min(n_evict, st + chunk)
                sim = torch.bmm(kn_ev[:, st:ed, :], kn_kept.transpose(1, 2))  # [BH, ch, n_hh]
                nn_idx = sim.argmax(dim=-1)  # [BH, ch]
                v_acc.scatter_add_(1, nn_idx.unsqueeze(-1).expand(-1, -1, D), v_ev_f[:, st:ed, :])
                c_acc.scatter_add_(1, nn_idx.unsqueeze(-1), ev_v_f[:, st:ed, :])

            has_ev = c_acc > 0.5
            v_ev_mean = v_acc / c_acc.clamp_min(1.0)
            v_merged = torch.where(
                has_ev,
                (1.0 - self.merge_alpha) * v_kept.reshape(B * H, n_hh, D) + self.merge_alpha * v_ev_mean,
                v_kept.reshape(B * H, n_hh, D),
            ).view(B, H, n_hh, D)
            v_rec = v[:, :, hist_end:, :].float()
            cache.v_hat = torch.cat([v_merged, v_rec], dim=2).to(v.dtype)

        return cache
