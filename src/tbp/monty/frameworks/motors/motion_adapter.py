# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Motor → phase motion adapter for mapping egomotion to torus velocity.

This relocates the earlier TorusMotionAdapter (previously mis-filed under sensors)
into the motors subpackage per the spherical viewer blueprint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np

__all__ = ["TorusMotionAdapter"]


@dataclass
class TorusMotionAdapter:
    """Adapt 2D (Δazimuth, Δelevation) or 3D (Δx,Δy,Δz) egomotion to 2D torus velocity.

    If a 3D vector is supplied we drop the vertical (y) component and use (x,z).
    For spherical environments that already output (Δφ,Δθ) just pass those two.
    """

    scale: float = 1.0
    max_speed: float = 0.5
    linear_map: Optional[np.ndarray] = None
    epsilon: float = 1e-9

    def __post_init__(self) -> None:
        if self.linear_map is not None:
            arr = np.asarray(self.linear_map, dtype=np.float32)
            if arr.shape != (2, 2):  # pragma: no cover
                raise ValueError("linear_map must be shape (2,2)")
            self.linear_map = arr

    def to_torus_velocity(self, delta: Sequence[float]) -> np.ndarray:
        vec = np.asarray(delta, dtype=np.float32).flatten()
        if vec.size >= 3:
            planar = np.array([vec[0], vec[2]], dtype=np.float32)
        else:
            if vec.size != 2:
                raise ValueError("delta must have 2 (Δφ,Δθ) or ≥3 components")
            planar = vec.astype(np.float32)
        if self.linear_map is not None:
            planar = self.linear_map @ planar
        planar = planar * self.scale
        norm = np.linalg.norm(planar)
        if norm > self.max_speed > 0:
            planar = planar * (self.max_speed / (norm + self.epsilon))
        return planar.astype(np.float32)
