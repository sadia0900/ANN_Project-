"""Saliency methods used to check the model against clinical features (E5)."""

from .saliency import integrated_gradients, occlusion_map, qrs_enrichment

__all__ = ["integrated_gradients", "occlusion_map", "qrs_enrichment"]
