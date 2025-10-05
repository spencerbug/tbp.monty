"""Lightweight feature heads for spherical viewer -> encoder vector.

Each head takes the per-step observation dict for the spherical view and returns
either a 1-D feature vector or a dict with a 'vec' field. The builder composes
enabled heads, concatenates their outputs, and returns a float32 vector suitable
for the HebbianSPEncoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

__all__ = [
    "RGBMeanHead",
    "DepthStatsHead",
    "EdgeMagHead",
    "build_feature_vector",
]


def _safe_get_rgb(obs_view: Mapping[str, np.ndarray]) -> np.ndarray:
    rgb = obs_view.get("rgb")
    if rgb is None:
        raise ValueError("RGB channel required for RGBMeanHead or EdgeMagHead")
    return np.asarray(rgb, dtype=np.float32)


@dataclass
class RGBMeanHead:
    name: str = "rgb_mean"

    def __call__(self, view: Mapping[str, np.ndarray]) -> np.ndarray:
        rgb = _safe_get_rgb(view)
        return rgb.mean(axis=(0, 1)).astype(np.float32)  # 3-dim


@dataclass
class DepthStatsHead:
    name: str = "depth_stats"

    def __call__(self, view: Mapping[str, np.ndarray]) -> np.ndarray:
        depth = view.get("depth")
        if depth is None:
            return np.zeros(4, dtype=np.float32)
        d = np.asarray(depth, dtype=np.float32)
        return np.array([
            float(np.nanmean(d)),
            float(np.nanstd(d)),
            float(np.nanmin(d)),
            float(np.nanmax(d)),
        ], dtype=np.float32)


@dataclass
class EdgeMagHead:
    name: str = "edge_mag_hist"
    bins: int = 8

    def __call__(self, view: Mapping[str, np.ndarray]) -> np.ndarray:
        rgb = _safe_get_rgb(view)
        # Sobel-like finite differences (simple & fast)
        gx = np.diff(rgb, axis=1, prepend=rgb[:, :1])
        gy = np.diff(rgb, axis=0, prepend=rgb[:1, :])
        mag = np.sqrt(gx**2 + gy**2).mean(axis=-1)
        hist, _ = np.histogram(mag, bins=self.bins, range=(0.0, 1.0), density=True)
        return hist.astype(np.float32)


def build_feature_vector(
    obs: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    heads: Sequence[object],
    agent_id: str = "agent_id_0",
    view_name: str = "spherical_view",
) -> np.ndarray:
    agent_dict = obs.get(agent_id, {})
    view = agent_dict.get(view_name, {})
    feats: List[np.ndarray] = []
    for head in heads:
        vec = head(view)
        if not isinstance(vec, np.ndarray):  # pragma: no cover
            vec = np.asarray(vec, dtype=np.float32)
        feats.append(vec.astype(np.float32).reshape(-1))
    if feats:
        return np.concatenate(feats, axis=0)
    return np.zeros(0, dtype=np.float32)
