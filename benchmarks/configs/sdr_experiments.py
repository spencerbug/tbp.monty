"""Configuration group for SDR (single-column spherical) experiments."""
from __future__ import annotations

from .sdr_single_column_demo import CONFIG as FORMAL_SDR_CONFIG

CONFIGS = {
    "sdr_single_column_spherical_demo": FORMAL_SDR_CONFIG,
}

__all__ = ["CONFIGS"]