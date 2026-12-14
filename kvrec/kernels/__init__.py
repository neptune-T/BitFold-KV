"""Hardware-efficient fused Triton kernels for RecBitFold / BitFold-KV."""

from .triton_bitplane_attn import (
    PackedBitPlaneKV,
    pack_recbitfold_kv,
    ref_bitplane_decode,
    triton_bitplane_flash_decode,
    triton_fused_pin_attn_lse_merge,
)
from .triton_baselines import (
    PackedInt8KV,
    pack_int8_kv,
    triton_bf16_hstu_flash_decode,
    triton_int8_flash_decode,
    unfused_bitfold_decode,
)

__all__ = [
    "PackedBitPlaneKV",
    "pack_recbitfold_kv",
    "ref_bitplane_decode",
    "triton_bitplane_flash_decode",
    "triton_fused_pin_attn_lse_merge",
    "PackedInt8KV",
    "pack_int8_kv",
    "triton_bf16_hstu_flash_decode",
    "triton_int8_flash_decode",
    "unfused_bitfold_decode",
]
