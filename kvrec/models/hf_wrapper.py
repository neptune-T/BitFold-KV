"""Plug-and-Play HuggingFace CausalLM Wrapper for OpenOneRec-1.7B / OpenOneRec-8B / Qwen-GR on A800.

Supports:
1. Full `BaseKVCompressor` lifecycle (`begin_prefill` -> `compress_layer` -> `progressive_update`),
   so ALL Track 1, Track 2A, DynamicKV, and RecBitFold compressors run natively on Qwen/OpenOneRec!
2. Per-layer attention bias injection (`log(multiplicity) + 0.5 * q_norm_scale * net_var_coeff`)
   via standard HuggingFace 4D `attention_mask` or per-layer `DynamicCache` without C++ extensions!
3. Two exact NDCG@100 evaluation modes on Amazon Reviews 2023:
   - Candidate-pool log-likelihood ranking (reuses compressed user-history KV across candidates!)
   - Autoregressive Semantic-ID Beam Search (`num_beams=100`).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    PrefillMeta,
    aggregate_layer_stats,
)


def _cache_num_layers(cache: DynamicCache) -> int:
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache.key_cache)


def _cache_get_kv(cache: DynamicCache, l_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[l_idx]
        return layer.keys, layer.values
    return cache.key_cache[l_idx], cache.value_cache[l_idx]


class HFGenRecWrapper:
    """Wraps HuggingFace Qwen / OpenOneRec CausalLM for KV compression evaluation on A800."""

    def __init__(
        self,
        model_name_or_path: str = "OpenOneRec/OneRec-1.7B",
        dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        attn_implementation: str = "sdpa",
    ):
        self.model_name = model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )
        self.model.eval()
        self.num_layers = int(self.model.config.num_hidden_layers)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _apply_rotary_exact(
        self,
        x: torch.Tensor,          # [B, H, T, D]
        positions: torch.Tensor,  # [B, T] or [B, H, T]
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply exact model-native RoPE (or exact inverse RoPE via sin -> -sin) to [B, H, T, D]."""
        if not (hasattr(self.model, "model") and hasattr(self.model.model, "rotary_emb")):
            return x
        B, H, T, D = x.shape
        rot = self.model.model.rotary_emb
        half = D // 2
        if positions.dim() == 2:
            cos, sin = rot(x, positions.to(x.device))  # [B, T, D]
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        else:
            # Head-specific positions [B, H, T]
            pos_flat = positions.to(x.device).reshape(B * H, T)
            x_flat = x.reshape(B * H, 1, T, D)
            cos, sin = rot(x_flat, pos_flat)
            cos = cos.view(B, H, T, D)
            sin = sin.view(B, H, T, D)
        if inverse:
            sin = -sin
        xf = x.float()
        x_rot_half = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
        return (xf * cos.float() + x_rot_half * sin.float()).to(x.dtype)

    @torch.no_grad()
    def extract_calibration_kv(
        self,
        prompt_batches: List[Tuple],
        pre_rope: bool = False,
    ) -> Tuple[Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]], Dict[int, float]]:
        """Collect per-layer KV tensors (optionally un-rotated to Pre-RoPE space!) + mean ||q||^2/D + win_attn."""
        samples: Dict[int, List] = {l: [] for l in range(self.num_layers)}
        q_norm2_accum: Dict[int, List[float]] = {l: [] for l in range(self.num_layers)}

        for batch in prompt_batches:
            input_ids = batch[0].to(self.device)
            token_probs = batch[1] if len(batch) > 1 else None
            token_actions = batch[2] if len(batch) > 2 else None
            token_rarity = batch[3] if len(batch) > 3 else None
            token_span_ids = batch[4] if len(batch) > 4 else None
            B, T = input_ids.shape

            # Capture last-16 hidden states to measure empirical ||q||^2 / D & observation-window attn per layer
            win_h: Dict[int, torch.Tensor] = {}
            hooks = []
            if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
                win = min(16, T)
                for l_idx, l_mod in enumerate(self.model.model.layers):
                    def _mk(idx):
                        def _hk(_m, args, kwargs):
                            h_in = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                            if isinstance(h_in, torch.Tensor):
                                win_h[idx] = h_in[:, -win:, :].detach()
                        return _hk
                    hooks.append(l_mod.self_attn.register_forward_pre_hook(_mk(l_idx), with_kwargs=True))
            try:
                out = self.model(input_ids=input_ids, use_cache=True)
            finally:
                for hk in hooks:
                    hk.remove()

            past = out.past_key_values
            if not isinstance(past, DynamicCache):
                past = DynamicCache.from_legacy_cache(past)

            pos = torch.arange(T, device=self.device).unsqueeze(0).expand(B, T)
            act = token_actions.to(self.device) if token_actions is not None else torch.zeros_like(pos)
            rar = token_rarity.to(self.device) if token_rarity is not None else None
            spn = token_span_ids.to(self.device) if token_span_ids is not None else None
            prb = token_probs.to(self.device) if token_probs is not None else None

            for l_idx in range(self.num_layers):
                k_l, v_l = _cache_get_kv(past, l_idx)
                H_kv = k_l.shape[1]
                last_win_attn = None
                if l_idx in win_h:
                    attn_mod = self.model.model.layers[l_idx].self_attn
                    h_win = win_h[l_idx]
                    win_len = h_win.shape[1]
                    q_w = attn_mod.q_proj(h_win)
                    D_h = k_l.shape[-1]
                    H_q = q_w.shape[-1] // D_h
                    q_w = q_w.view(B, win_len, H_q, D_h).transpose(1, 2)
                    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                        q_w = attn_mod.q_norm(q_w)
                    q_norm2_accum[l_idx].append(float(q_w.float().pow(2).mean().item()))
                    if hasattr(self.model.model, "rotary_emb"):
                        pos_w = torch.arange(T - win_len, T, device=self.device).unsqueeze(0).expand(B, win_len)
                        q_w_rot = self._apply_rotary_exact(q_w, pos_w, inverse=False)
                    else:
                        q_w_rot = q_w
                    n_rep = H_q // H_kv
                    k_rep = k_l[:, :, None, :, :].expand(B, H_kv, n_rep, T, D_h).reshape(B, H_q, T, D_h)
                    sc = torch.matmul(q_w_rot.float(), k_rep.float().transpose(-2, -1)) / (D_h ** 0.5)
                    aw = F.softmax(sc, dim=-1)
                    last_win_attn = aw.view(B, H_kv, n_rep, -1, T).mean(dim=2).mean(dim=-2).detach()

                meta = PrefillMeta(
                    item_ids=input_ids,
                    timestamps=pos.clone(),
                    actions=act,
                    positions=pos,
                    attn_type="softmax",
                    num_layers=self.num_layers,
                    item_probs=prb,
                    last_window_attn=last_win_attn,
                    valid_mask=torch.ones((B, T), device=self.device, dtype=torch.bool),
                    token_rarity=rar,
                    token_span_ids=spn,
                )
                k_store = self._apply_rotary_exact(k_l, pos, inverse=True) if pre_rope else k_l
                samples[l_idx].append((k_store.detach(), v_l.detach(), meta))

        q_norm2_over_d = {
            l: (sum(vals) / len(vals) if vals else 1.0) for l, vals in q_norm2_accum.items()
        }
        return samples, q_norm2_over_d

    @torch.no_grad()
    def prefill_and_compress(
        self,
        input_ids: torch.Tensor,
        compressor: BaseKVCompressor,
        token_probs: Optional[torch.Tensor] = None,
        token_actions: Optional[torch.Tensor] = None,
        token_timestamps: Optional[torch.Tensor] = None,
        token_clusters: Optional[torch.Tensor] = None,
        token_rarity: Optional[torch.Tensor] = None,
        token_span_ids: Optional[torch.Tensor] = None,
        collect_attn_weights: bool = False,
        pre_rope: bool = False,
    ) -> Tuple[DynamicCache, List[CompressedLayerKV], Dict[str, float]]:
        """Prefill long user history prompt, run full progressive compressor lifecycle.

        When `pre_rope=True`:
          1. Applies exact `inv_RoPE(k_l, pos)` to enter canonical phase-free Pre-RoPE space.
          2. Runs `compressor` (folding + quantization) with ZERO RoPE phase cancellation!
          3. Re-applies exact `RoPE(k_hat_pre, comp.positions)` to each folded prototype!
        """
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape
        device = input_ids.device

        t0 = time.perf_counter()
        # Lightweight hook to capture ONLY the last-16-token hidden input per layer (10 MB vs 56 GB!)
        # so SnapKV / DynamicKV get exact observation-window attention scores even at 10K length with SDPA!
        win_hidden: Dict[int, torch.Tensor] = {}
        hooks = []
        if collect_attn_weights and hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            win = min(32, T)
            for l_idx, layer_mod in enumerate(self.model.model.layers):
                def _make_hook(idx):
                    def _hook(_mod, args, kwargs):
                        h_in = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                        if isinstance(h_in, torch.Tensor):
                            win_hidden[idx] = h_in[:, -win:, :].detach()
                    return _hook
                hooks.append(layer_mod.self_attn.register_forward_pre_hook(_make_hook(l_idx), with_kwargs=True))

        try:
            outputs = self.model(
                input_ids=input_ids,
                use_cache=True,
                output_attentions=False,
            )
        finally:
            for hk in hooks:
                hk.remove()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        past = outputs.past_key_values
        if not isinstance(past, DynamicCache):
            past = DynamicCache.from_legacy_cache(past)

        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        timestamps = token_timestamps.to(device) if token_timestamps is not None else positions.clone()
        actions = token_actions.to(device) if token_actions is not None else torch.zeros_like(positions)
        probs_d = token_probs.to(device) if token_probs is not None else None
        clust_d = token_clusters.to(device) if token_clusters is not None else None
        rarity_d = token_rarity.to(device) if token_rarity is not None else None
        span_d = token_span_ids.to(device) if token_span_ids is not None else None

        init_meta = PrefillMeta(
            item_ids=input_ids,
            timestamps=timestamps,
            actions=actions,
            positions=positions,
            attn_type="softmax",
            num_layers=self.num_layers,
            item_probs=probs_d,
            item_clusters=clust_d,
            valid_mask=torch.ones((B, T), device=device, dtype=torch.bool),
            token_rarity=rarity_d,
            token_span_ids=span_d,
        )

        t_c0 = time.perf_counter()
        compressor.begin_prefill(self.num_layers, init_meta)
        compressed_layers: List[CompressedLayerKV] = []

        for l_idx in range(self.num_layers):
            k_l, v_l = _cache_get_kv(past, l_idx)
            H_kv = k_l.shape[1]

            last_win_attn = None
            cum_attn = None
            if collect_attn_weights and l_idx in win_hidden:
                # Compute exact observation-window attention [B, H_kv, T] with RoPE applied to q_w!
                attn_mod = self.model.model.layers[l_idx].self_attn
                h_win = win_hidden[l_idx]  # [B, win, hidden]
                win_len = h_win.shape[1]
                q_w = attn_mod.q_proj(h_win)
                D_h = k_l.shape[-1]
                H_q = q_w.shape[-1] // D_h
                q_w = q_w.view(B, win_len, H_q, D_h).transpose(1, 2)
                if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                    q_w = attn_mod.q_norm(q_w)
                # Apply model's native rotary embeddings to last `win_len` query positions!
                if hasattr(self.model.model, "rotary_emb"):
                    pos_w = torch.arange(T - win_len, T, device=device).unsqueeze(0).expand(B, win_len)
                    cos, sin = self.model.model.rotary_emb(q_w, pos_w)
                    cos = cos.unsqueeze(1)
                    sin = sin.unsqueeze(1)
                    half = D_h // 2
                    q1, q2 = q_w[..., :half], q_w[..., half:]
                    q_w = torch.cat([q1 * cos[..., :half] - q2 * sin[..., :half],
                                     q2 * cos[..., half:] + q1 * sin[..., half:]], dim=-1)
                n_rep = H_q // H_kv
                k_rep = k_l[:, :, None, :, :].expand(B, H_kv, n_rep, T, D_h).reshape(B, H_q, T, D_h)
                sc = torch.matmul(q_w.float(), k_rep.float().transpose(-2, -1)) / (D_h ** 0.5)
                aw = F.softmax(sc, dim=-1)  # [B, H_q, win, T]
                aw_kv = aw.view(B, H_kv, n_rep, -1, T).mean(dim=2)
                last_win_attn = aw_kv.mean(dim=-2)
                cum_attn = aw_kv.sum(dim=-2)

            meta = PrefillMeta(
                item_ids=input_ids,
                timestamps=timestamps,
                actions=actions,
                positions=positions,
                attn_type="softmax",
                num_layers=self.num_layers,
                item_probs=probs_d,
                item_clusters=clust_d,
                last_window_attn=last_win_attn,
                cumulative_attn=cum_attn,
                valid_mask=torch.ones((B, T), device=device, dtype=torch.bool),
                token_rarity=rarity_d,
                token_span_ids=span_d,
            )
            k_in = self._apply_rotary_exact(k_l, positions, inverse=True) if pre_rope else k_l
            comp = compressor.compress_layer(l_idx, k_in, v_l, meta)
            compressed_layers.append(comp)
            compressed_layers = compressor.progressive_update(l_idx, compressed_layers, meta)

        comp_ms = (time.perf_counter() - t_c0) * 1000.0

        # Build DynamicCache with uniform pad to max_M across layers (re-applying RoPE if pre_rope!)
        max_m = max(c.k_hat.shape[2] for c in compressed_layers)
        new_cache = DynamicCache()
        for l_idx, c in enumerate(compressed_layers):
            orig_k, orig_v = _cache_get_kv(past, l_idx)
            k_l = c.k_hat.to(orig_k.dtype)
            if pre_rope:
                # Re-apply exact RoPE at each folded cluster's representative position!
                k_l = self._apply_rotary_exact(k_l, c.positions, inverse=False)
                c.k_hat = k_l
            v_l = c.v_hat.to(orig_v.dtype)
            cur_m = k_l.shape[2]
            if cur_m < max_m:
                pad_m = max_m - cur_m
                k_l = F.pad(k_l, (0, 0, 0, pad_m), value=0.0)
                v_l = F.pad(v_l, (0, 0, 0, pad_m), value=0.0)
            new_cache.update(k_l, v_l, l_idx)

        stats = aggregate_layer_stats(compressed_layers)
        stats["prefill_ms"] = prefill_ms
        stats["compress_ms"] = comp_ms
        return new_cache, compressed_layers, stats

    @staticmethod
    def _clone_cache(cache: DynamicCache, batch_repeat: int = 1) -> DynamicCache:
        out = DynamicCache()
        for l_idx in range(_cache_num_layers(cache)):
            k, v = _cache_get_kv(cache, l_idx)
            if batch_repeat > 1:
                k = k.repeat_interleave(batch_repeat, dim=0)
                v = v.repeat_interleave(batch_repeat, dim=0)
            else:
                k = k.clone()
                v = v.clone()
            out.update(k, v, l_idx)
        return out

    def _build_per_layer_masks(
        self,
        compressed_layers: List[CompressedLayerKV],
        K_len: int,
        batch_size: int,
        q_len: int,
        dtype: torch.dtype,
        q_norm2_over_d: Optional[Dict[int, float]] = None,
    ) -> List[torch.Tensor]:
        """Build exact per-layer 4D additive masks (supports BOTH shared-head [B,1,Tq,Tk] AND per-KV-head [B,Hq,Tq,Tk]!)."""
        mask_val = torch.finfo(dtype).min
        num_q_heads = int(getattr(self.model.config, "num_attention_heads", 1))
        causal_base = torch.triu(
            torch.full((q_len, q_len), mask_val, device=self.device, dtype=dtype), diagonal=1
        )

        masks: List[torch.Tensor] = []
        for l_idx, c in enumerate(compressed_layers):
            H_kv = c.multiplicity.shape[1]
            # Check if multiplicity or net_var differs across KV heads (e.g., RecBitFold v2.5 per-head!)
            head_varies = (
                H_kv > 1
                and float((c.multiplicity - c.multiplicity[:, :1, :]).abs().max().item()) > 1e-4
            )
            if head_varies:
                n_rep = max(1, num_q_heads // H_kv)
                mult_h = c.multiplicity[:, :, None, :].expand(1, H_kv, n_rep, -1).reshape(1, H_kv * n_rep, -1)
                lm = torch.log(mult_h.clamp_min(1e-6))
                if q_norm2_over_d is not None and torch.any(c.net_var_coeff != 0):
                    q_scale = float(q_norm2_over_d.get(l_idx, 1.0))
                    nv_h = c.net_var_coeff[:, :, None, :].expand(1, H_kv, n_rep, -1).reshape(1, H_kv * n_rep, -1)
                    lm = lm + (0.5 * q_scale * nv_h).clamp(-2.0, 2.0)
                lm = lm.masked_fill(mult_h < 0.5, mask_val)
                if lm.shape[-1] < K_len:
                    lm = F.pad(lm, (0, K_len - lm.shape[-1]), value=mask_val)
                H_m = lm.shape[1]
                hist_b = lm.view(1, H_m, 1, K_len).expand(batch_size, H_m, q_len, K_len).to(dtype)
                causal_q = causal_base.view(1, 1, q_len, q_len).expand(batch_size, H_m, q_len, q_len)
            else:
                mult_m = c.multiplicity.mean(dim=1)  # [1, M_l]
                lm = torch.log(mult_m.clamp_min(1e-6))
                if q_norm2_over_d is not None and torch.any(c.net_var_coeff != 0):
                    q_scale = float(q_norm2_over_d.get(l_idx, 1.0))
                    curv = (0.5 * q_scale * c.net_var_coeff.mean(dim=1)).clamp(-2.0, 2.0)
                    lm = lm + curv
                lm = lm.masked_fill(mult_m < 0.5, mask_val)
                if lm.shape[-1] < K_len:
                    lm = F.pad(lm, (0, K_len - lm.shape[-1]), value=mask_val)
                hist_b = lm.view(1, 1, 1, K_len).expand(batch_size, 1, q_len, K_len).to(dtype)
                causal_q = causal_base.view(1, 1, q_len, q_len).expand(batch_size, 1, q_len, q_len)
            masks.append(torch.cat([hist_b, causal_q], dim=-1))
        return masks

    def _run_with_layer_masks(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        position_ids: torch.Tensor,
        layer_masks: List[torch.Tensor],
        use_cache: bool = False,
    ):
        """Inject exact per-layer 4D attention masks without cross-layer padding bleed."""
        hooks = []
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            for l_idx, layer_mod in enumerate(self.model.model.layers):
                def _make_mask_hook(idx):
                    def _hook(_mod, args, kwargs):
                        kwargs = dict(kwargs)
                        kwargs["attention_mask"] = layer_masks[idx]
                        return args, kwargs
                    return _hook
                hooks.append(layer_mod.register_forward_pre_hook(_make_mask_hook(l_idx), with_kwargs=True))
        try:
            return self.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                attention_mask=layer_masks[0],
                position_ids=position_ids,
                use_cache=use_cache,
            )
        finally:
            for hk in hooks:
                hk.remove()

    @torch.no_grad()
    def score_continuation_nll(
        self,
        compressed_cache: DynamicCache,
        compressed_layers: List[CompressedLayerKV],
        query_input_ids: torch.Tensor,  # [1, T_q]
        q_norm2_over_d: Optional[Dict[int, float]] = None,
        answer_offset: int = 0,
    ) -> Tuple[float, float]:
        """Compute exact continuation log-likelihood (NLL) & latency against compressed KV cache."""
        query_input_ids = query_input_ids.to(self.device)
        B, T_q = query_input_ids.shape
        k0, _ = _cache_get_kv(compressed_cache, 0)
        K_len = k0.shape[2]
        dtype = k0.dtype

        layer_masks = self._build_per_layer_masks(compressed_layers, K_len, B, T_q, dtype, q_norm2_over_d)
        cache_copy = self._clone_cache(compressed_cache, batch_repeat=1)
        orig_len = compressed_layers[0].orig_len
        pos_ids = torch.arange(orig_len, orig_len + T_q, device=self.device).unsqueeze(0).expand(B, T_q)

        t0 = time.perf_counter()
        out = self._run_with_layer_masks(query_input_ids, cache_copy, pos_ids, layer_masks)
        dec_ms = (time.perf_counter() - t0) * 1000.0

        off = max(0, min(answer_offset, T_q - 2))
        logits = out.logits[:, off:-1, :].float()
        targets = query_input_ids[:, off + 1 :]
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
        return nll, dec_ms

    @torch.no_grad()
    def score_candidate_items_ndcg(
        self,
        compressed_cache: DynamicCache,
        compressed_layers: List[CompressedLayerKV],
        candidate_token_ids: List[torch.Tensor],  # List of [1, L_cand] tokenized candidate items
        chunk_size: int = 16,
        q_norm2_over_d: Optional[Dict[int, float]] = None,
        answer_offset: int = 0,
    ) -> torch.Tensor:
        """Batched candidate scoring with exact per-layer masks reusing compressed KV cache!"""
        pad_id = self.tokenizer.pad_token_id
        k0, _ = _cache_get_kv(compressed_cache, 0)
        K_len = k0.shape[2]
        dtype = k0.dtype
        orig_len = compressed_layers[0].orig_len

        all_scores: List[float] = []
        for start in range(0, len(candidate_token_ids), chunk_size):
            batch_cands = candidate_token_ids[start : start + chunk_size]
            C = len(batch_cands)
            lens = [int(t.shape[1]) for t in batch_cands]
            max_l = max(lens)
            inp = torch.full((C, max_l), pad_id, device=self.device, dtype=torch.long)
            for idx, t in enumerate(batch_cands):
                inp[idx, : lens[idx]] = t[0].to(self.device)

            layer_masks = self._build_per_layer_masks(compressed_layers, K_len, C, max_l, dtype, q_norm2_over_d)
            cache_rep = self._clone_cache(compressed_cache, batch_repeat=C)
            pos_ids = torch.arange(orig_len, orig_len + max_l, device=self.device).unsqueeze(0).expand(C, max_l)

            out = self._run_with_layer_masks(inp, cache_rep, pos_ids, layer_masks)
            logits = out.logits[:, :-1, :].float()
            targets = inp[:, 1:]
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
            ).view(C, max_l - 1)
            for idx in range(C):
                valid_len = max(1, lens[idx] - 1)
                off = max(0, min(answer_offset, valid_len - 1))
                all_scores.append(-float(token_loss[idx, off:valid_len].mean().item()))
        return torch.tensor(all_scores, dtype=torch.float32)

    @torch.no_grad()
    def generate_greedy_with_compressed_kv(
        self,
        compressed_cache: DynamicCache,
        compressed_layers: List[CompressedLayerKV],
        query_input_ids: torch.Tensor,            # [1, T_q] (>= 1 token; e.g., question suffix or last prompt token)
        max_new_tokens: int = 32,
        q_norm2_over_d: Optional[Dict[int, float]] = None,
        stop_token_ids: Optional[List[int]] = None,
        stop_on_newline: bool = False,
    ) -> Tuple[List[int], str]:
        """Exact autoregressive greedy decoding with per-layer additive masks (log(mult) + curv_bias)."""
        q_ids = query_input_ids.to(self.device)
        B, T_q = q_ids.shape
        assert B == 1 and T_q >= 1
        k0, _ = _cache_get_kv(compressed_cache, 0)
        K_len = k0.shape[2]
        dtype = k0.dtype
        orig_len = compressed_layers[0].orig_len

        stops = set(stop_token_ids or [])
        if self.tokenizer.eos_token_id is not None:
            stops.add(int(self.tokenizer.eos_token_id))
        for tok_str in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)

        cache_copy = self._clone_cache(compressed_cache, batch_repeat=1)
        layer_masks_0 = self._build_per_layer_masks(compressed_layers, K_len, 1, T_q, dtype, q_norm2_over_d)
        # Keep exact per-layer history bias slices [1, H_m, 1, K_len] for O(1) decode mask construction
        hist_slices = [m[:, :, :1, :K_len] for m in layer_masks_0]

        pos_0 = torch.arange(orig_len, orig_len + T_q, device=self.device).unsqueeze(0)
        out = self._run_with_layer_masks(q_ids, cache_copy, pos_0, layer_masks_0, use_cache=True)
        cache_copy = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())

        gen_ids: List[int] = []
        cur_pos = orig_len + T_q
        cur_added = T_q
        for _ in range(max_new_tokens):
            if next_tok in stops:
                break
            gen_ids.append(next_tok)
            if stop_on_newline and len(gen_ids) >= 2:
                cur_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if "\n" in cur_txt.lstrip():
                    break
            if len(gen_ids) >= max_new_tokens:
                break
            cur_added += 1
            z_tail = torch.zeros((1, 1, 1, cur_added), device=self.device, dtype=dtype)
            step_masks = [
                torch.cat([hs, z_tail.expand(1, hs.shape[1], 1, cur_added)], dim=-1)
                for hs in hist_slices
            ]
            tok_t = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
            pos_t = torch.tensor([[cur_pos]], device=self.device, dtype=torch.long)
            out = self._run_with_layer_masks(tok_t, cache_copy, pos_t, step_masks, use_cache=True)
            cache_copy = out.past_key_values
            next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
            cur_pos += 1

        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return gen_ids, text

    @torch.no_grad()
    def generate_topk_beam(
        self,
        compressed_cache: DynamicCache,
        query_input_ids: torch.Tensor,
        num_beams: int = 100,
        max_new_tokens: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive Beam Search (e.g., Beam=100 for Semantic-ID NDCG@100 evaluation)."""
        expanded = self._clone_cache(compressed_cache, batch_repeat=num_beams)
        gen_out = self.model.generate(
            input_ids=query_input_ids.to(self.device),
            past_key_values=expanded,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=False,
        )
        return gen_out.sequences, gen_out.sequences_scores
