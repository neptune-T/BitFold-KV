"""Hardware-efficient fused Triton kernels for RecBitFold / BitFold-KV."""

from .triton_bitplane_attn import (
    PackedBitPlaneKV,
    pack_recbitfold_kv,
    ref_bitplane_decode,
    triton_bitplane_flash_decode,
)

__all__ = [
    "PackedBitPlaneKV",
    "pack_recbitfold_kv",
    "ref_bitplane_decode",
    "triton_bitplane_flash_decode",
]
