# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Encoders for the single-column SDR stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .counters import topk_binary


@dataclass
class EncoderHyperParams:
    """Hyper-parameters controlling Hebbian updates."""

    permanence_learning_rate: float = 0.05
    permanence_decay: float = 1e-3
    boost_strength: float = 0.1


class FeaturePrototypeBank:
    """Minimal prototype memory supporting Hebbian refresh."""

    def __init__(self, dimension: int, rng: np.random.Generator):
        self._dimension = int(dimension)
        self._rng = rng
        self._prototypes = np.zeros((0, dimension), dtype=np.float32)

    @property
    def size(self) -> int:
        return self._prototypes.shape[0]

    def add(self, vector: np.ndarray) -> None:
        vector = np.asarray(vector, dtype=np.float32)
        if vector.size != self._dimension:
            raise ValueError("Prototype dimensionality mismatch")
        self._prototypes = np.vstack([self._prototypes, vector[None, :]])

    def sample(self, k: int) -> np.ndarray:
        if self.size == 0 or k <= 0:
            return np.zeros((0, self._dimension), dtype=np.float32)
        k = min(k, self.size)
        idx = self._rng.choice(self.size, size=k, replace=False)
        return self._prototypes[idx]


class HebbianSPEncoder:
    """Simple spatial pooler style encoder with Hebbian permanences."""

    def __init__(
        self,
        dimension: int,
        k_active: int,
        seed: Optional[int] = None,
        boost: bool = False,
        params: Optional[EncoderHyperParams] = None,
    ) -> None:
        self.dimension = int(dimension)
        self.k_active = int(k_active)
        self._rng = np.random.default_rng(seed)
        self._boost_enabled = boost
        self._params = params or EncoderHyperParams()
        self._permanences = self._rng.uniform(low=0.45, high=0.55, size=self.dimension).astype(
            np.float32
        )
        # Track activation frequency for boosting.
        self._duty_cycle = np.zeros(self.dimension, dtype=np.float32)
        self._duty_momentum = 0.01

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return a binary SDR by winnertakeall over permanence-modulated overlaps."""

        x = np.asarray(x, dtype=np.float32).flatten()
        if x.size != self.dimension:
            if x.size < self.dimension:
                padded = np.zeros(self.dimension, dtype=np.float32)
                padded[: x.size] = x
                x = padded
            else:
                x = x[: self.dimension]
        overlaps = x * self._permanences
        if self._boost_enabled:
            overlaps = overlaps + self._boost_strength()
        sdr = topk_binary(overlaps, self.k_active)
        self._update_permanences(sdr, overlaps)
        return sdr

    def _boost_strength(self) -> np.ndarray:
        target = float(self.k_active) / float(self.dimension)
        return self._params.boost_strength * (target - self._duty_cycle)

    def _update_permanences(self, sdr: np.ndarray, overlaps: np.ndarray) -> None:
        # Update duty cycle for boosting.
        self._duty_cycle = (1 - self._duty_momentum) * self._duty_cycle + self._duty_momentum * sdr
        # Hebbian permanence update (binary positive reinforcement)
        learning = self._params.permanence_learning_rate * sdr
        decay = self._params.permanence_decay
        self._permanences = (1 - decay) * self._permanences + learning
        # Normalize permanences to bound [0, 1]
        self._permanences = np.clip(self._permanences, 0.0, 1.0)

    def reset(self) -> None:
        self._permanences.fill(0.5)
        self._duty_cycle.fill(0.0)
