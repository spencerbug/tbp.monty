# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Sparse associative arrays used within the single-column SDR stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .counters import row_prune_topk


@dataclass
class AssocHyperParams:
    learning_rate: float
    decay: float
    row_budget: int


class SparseAssocBase:
    """Sparse Hebbian associative memory implemented as dense matrix with pruning."""

    def __init__(
        self,
        out_dim: int,
        in_dim: int,
        learning_rate: float,
        decay: float,
        row_budget: int,
    ) -> None:
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.learning_rate = float(learning_rate)
        self.decay = float(decay)
        self.row_budget = int(row_budget)
        self.matrix = np.zeros((self.out_dim, self.in_dim), dtype=np.float32)

    def predict_logits(self, input_vector: np.ndarray) -> np.ndarray:
        input_vector = np.asarray(input_vector, dtype=np.float32)
        if input_vector.ndim != 1 or input_vector.size != self.in_dim:
            raise ValueError("Input vector shape mismatch")
        return self.matrix @ input_vector

    def hebbian_update(
        self,
        pre_vector: np.ndarray,
        post_vector: np.ndarray,
        learning_rate: Optional[float] = None,
        decay: Optional[float] = None,
    ) -> None:
        pre = np.asarray(pre_vector, dtype=np.float32)
        post = np.asarray(post_vector, dtype=np.float32)
        if pre.ndim != 1 or pre.size != self.in_dim:
            raise ValueError("Pre-synaptic vector shape mismatch")
        if post.ndim != 1 or post.size != self.out_dim:
            raise ValueError("Post-synaptic vector shape mismatch")
        lr = float(self.learning_rate if learning_rate is None else learning_rate)
        gamma = float(self.decay if decay is None else decay)
        if gamma:
            self.matrix *= 1.0 - gamma
        if lr:
            self.matrix += lr * np.outer(post, pre)

    def row_prune_topk(self, row_budget: Optional[int] = None) -> None:
        budget = self.row_budget if row_budget is None else int(row_budget)
        row_prune_topk(self.matrix, budget)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"matrix": self.matrix.copy()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.matrix[...] = state["matrix"]


class AssocA_FP(SparseAssocBase):
    def __init__(self, phase_dim: int, feature_dim: int, params: AssocHyperParams) -> None:
        super().__init__(phase_dim, feature_dim, params.learning_rate, params.decay, params.row_budget)


class AssocA_PF(SparseAssocBase):
    def __init__(self, feature_dim: int, phase_dim: int, params: AssocHyperParams) -> None:
        super().__init__(feature_dim, phase_dim, params.learning_rate, params.decay, params.row_budget)


class AssocA_PP(SparseAssocBase):
    def __init__(self, phase_dim: int, params: AssocHyperParams) -> None:
        super().__init__(phase_dim, phase_dim, params.learning_rate, params.decay, params.row_budget)


class AssocA_FF(SparseAssocBase):
    def __init__(self, feature_dim: int, params: AssocHyperParams) -> None:
        super().__init__(feature_dim, feature_dim, params.learning_rate, params.decay, params.row_budget)
