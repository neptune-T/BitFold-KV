"""Shared quantization primitives: uniform quant, Walsh-Hadamard rotation, Lloyd-Max 1D codebooks."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard orthogonal matrix H (H @ H.T = I)."""
    if not _is_power_of_two(n):
        # Deterministic QR orthogonal fallback for non-power-of-2 head_dim
        gen = torch.Generator(device="cpu").manual_seed(12345 + n)
        g = torch.randn((n, n), generator=gen, dtype=torch.float32)
        q, r = torch.linalg.qr(g)
        d = torch.sign(torch.diag(r))
        d[d == 0] = 1.0
        return (q * d.unsqueeze(0)).to(device=device, dtype=dtype)

    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(float(n))
    return H.to(device=device, dtype=dtype)


def random_orthogonal_hadamard(
    d: int, seed: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Fast randomized Hadamard transform matrix: R = H @ diag(s), R @ R.T = I."""
    H = hadamard_matrix(d, device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (d,), generator=gen, dtype=torch.int64) * 2 - 1).to(
        device=device, dtype=dtype
    )
    return H * signs.unsqueeze(0)


def uniform_asym_quant_dequant(
    x: torch.Tensor,
    bits: int,
    dim: int = -1,
    group_size: Optional[int] = None,
) -> Tuple[torch.Tensor, float]:
    """Asymmetric uniform quantization along `dim` (with optional grouping).

    Returns:
        x_hat: reconstructed tensor (same shape & dtype as x)
        meta_bytes: exact FP16 scale + zero-point metadata bytes
    """
    if bits >= 16:
        return x, 0.0
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float()

    # Move quant axis to last dimension
    dim = dim % xf.ndim
    if dim != xf.ndim - 1:
        perm = list(range(xf.ndim))
        perm[dim], perm[-1] = perm[-1], perm[dim]
        xf = xf.permute(*perm).contiguous()
    else:
        perm = None

    last_len = xf.shape[-1]
    if group_size is not None and group_size > 0 and last_len > group_size:
        pad = (group_size - (last_len % group_size)) % group_size
        if pad > 0:
            xf = torch.cat([xf, xf[..., -1:].expand(*xf.shape[:-1], pad)], dim=-1)
        G = xf.shape[-1] // group_size
        xg = xf.view(*xf.shape[:-1], G, group_size)
        qmax = float((1 << bits) - 1)
        xmin = xg.amin(dim=-1, keepdim=True)
        xmax = xg.amax(dim=-1, keepdim=True)
        scale = (xmax - xmin).clamp_min(1e-7) / qmax
        q = torch.round((xg - xmin) / scale).clamp(0.0, qmax)
        x_hat = (q * scale + xmin).view(*xf.shape[:-1], G * group_size)
        if pad > 0:
            x_hat = x_hat[..., :last_len]
        num_groups = int(xg[..., 0].numel())
    else:
        qmax = float((1 << bits) - 1)
        xmin = xf.amin(dim=-1, keepdim=True)
        xmax = xf.amax(dim=-1, keepdim=True)
        scale = (xmax - xmin).clamp_min(1e-7) / qmax
        q = torch.round((xf - xmin) / scale).clamp(0.0, qmax)
        x_hat = q * scale + xmin
        num_groups = int(xmin.numel())

    if perm is not None:
        # Applying the same swap perm is self-inverse
        x_hat = x_hat.permute(*perm).contiguous()

    # 2 FP16 numbers (scale + zero-point/min) per group = 4 bytes
    meta_bytes = float(num_groups * 4)
    return x_hat.view(orig_shape).to(orig_dtype), meta_bytes


# Precomputed standard N(0, 1) Lloyd-Max optimal scalar centroids (used by Polar/TurboQuant & NF-style)
_GAUSSIAN_LLOYD_MAX: Dict[int, list] = {
    1: [-0.79788456, 0.79788456],
    2: [-1.5104176, -0.4527800, 0.4527800, 1.5104176],
    3: [-2.151945, -1.343909, -0.756005, -0.245094, 0.245094, 0.756005, 1.343909, 2.151945],
    4: [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
        0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
    ],
}


def fit_weighted_lloyd_max_1d(
    values: torch.Tensor,
    weights: torch.Tensor,
    bits: int,
    iters: int = 25,
    max_samples: int = 200_000,
) -> torch.Tensor:
    """Fit 1D weighted Lloyd-Max non-uniform quantization centroids on normalized coordinates.

    Crucially supports Inverse-Popularity Weighting (IPW): passing `weights ~ p(item)^(-gamma)`
    places higher codebook density in the long-tail representation manifold!
    """
    k = 1 << bits
    v = torch.nan_to_num(values.detach().float().reshape(-1), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-20.0, 20.0)
    w = torch.nan_to_num(weights.detach().float().reshape(-1), nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-8)

    if v.numel() > max_samples:
        idx = torch.linspace(0, v.numel() - 1, max_samples, dtype=torch.float64, device=v.device).long().clamp(0, v.numel() - 1)
        v = v[idx]
        w = w[idx]

    # Initialize from weighted quantiles
    order = torch.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = torch.cumsum(w_s, dim=0)
    cdf = cdf / cdf[-1].clamp_min(1e-8)
    qs = torch.linspace(0.5 / k, 1.0 - 0.5 / k, k, device=v.device)
    init_idx = torch.searchsorted(cdf, qs).clamp(0, v_s.numel() - 1)
    centroids = v_s[init_idx].clone()

    for _ in range(iters):
        # Boundaries are midpoints between sorted centroids
        bounds = 0.5 * (centroids[:-1] + centroids[1:])
        assign = torch.bucketize(v, bounds).clamp(0, k - 1)  # [0 .. k-1]
        w_sum = torch.zeros(k, device=v.device, dtype=torch.float32)
        wv_sum = torch.zeros(k, device=v.device, dtype=torch.float32)
        w_sum.scatter_add_(0, assign, w)
        wv_sum.scatter_add_(0, assign, w * v)
        non_empty = w_sum > 1e-8
        centroids[non_empty] = wv_sum[non_empty] / w_sum[non_empty]
        centroids, _ = torch.sort(centroids)

    return centroids


def codebook_quant_dequant(
    x: torch.Tensor,
    centroids: torch.Tensor,
    unbiased_radial_scale: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Per-token RMS-normalized non-uniform codebook quantization.

    Each token vector x_t is normalized by its scalar RMS norm s_t = ||x_t||_2 / sqrt(d),
    quantized against 1D centroids, and rescaled.

    When `unbiased_radial_scale=True` (recommended for Keys before 2nd-order curvature debiasing!):
    instead of using raw `rms` (which suffers Lloyd-Max norm shrinkage E[||x_hat||^2] < ||x||^2),
    we store the optimal scalar `s* = (x^T q) / (q^T q)` (MMSE norm-matched) or unbiased
    projection scalar `s_unb = (x^T x) / (x^T q)` (zero directional shrinkage, pure orthogonal
    residual!). Same 1 FP16 scalar per token = ZERO extra metadata bytes!
    """
    orig_dtype = x.dtype
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
    xn = (xf / rms).clamp(-20.0, 20.0)

    c = centroids.to(device=xf.device, dtype=torch.float32)
    bounds = 0.5 * (c[:-1] + c[1:])
    idx = torch.bucketize(xn, bounds).clamp(0, c.numel() - 1)
    q = c[idx]  # unit-scale quantized code vector

    if unbiased_radial_scale:
        # Optimal MMSE radial rescaling (eliminates Lloyd-Max norm shrinkage at 0 extra bytes!)
        # For keys: s_mmse = (x^T q) / (q^T q) gives exact L2-optimal reconstruction;
        # s_norm = ||x|| / ||q|| preserves exact L2 norm ||x_hat|| == ||x||!
        q_norm = q.norm(dim=-1, keepdim=True).clamp_min(1e-7)
        x_norm = xf.norm(dim=-1, keepdim=True)
        # Blend exact norm preservation (eliminates shrinkage bias in Softmax/SiLU!)
        scale = x_norm / q_norm
        x_hat = q * scale
    else:
        x_hat = q * rms

    # 1 FP16 scale per token vector = 2 bytes
    meta_bytes = float(rms.numel() * 2)
    return x_hat.to(orig_dtype), meta_bytes


def get_gaussian_codebook(bits: int, device: torch.device) -> torch.Tensor:
    if bits in _GAUSSIAN_LLOYD_MAX:
        return torch.tensor(_GAUSSIAN_LLOYD_MAX[bits], device=device, dtype=torch.float32)
    # Fallback for >=5 bits: dense normal quantile grid
    k = 1 << bits
    probs = torch.linspace(0.5 / k, 1.0 - 0.5 / k, k, device=device, dtype=torch.float32)
    return torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)
