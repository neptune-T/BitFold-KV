"""Track 2B: Elastic Bit-Plane HBM & Embedding Joint Cache Management for Generative Recommendation."""

from kvrec.serving.elastic_hbm_sim import (
    CompressionTier,
    ElasticHBMConfig,
    HBMServingSimulator,
    ModelServingSpec,
    SimResult,
    WorkloadRequest,
    build_amazon_nonstationary_trace,
    get_default_specs,
)

__all__ = [
    "CompressionTier",
    "ElasticHBMConfig",
    "HBMServingSimulator",
    "ModelServingSpec",
    "SimResult",
    "WorkloadRequest",
    "build_amazon_nonstationary_trace",
    "get_default_specs",
]
