# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Belief fusion utilities for the SDR single-column stack."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .counters import clip_logits


@dataclass
class PhaseBeliefFusion:
    alpha_prior: float
    beta_feat: float
    logit_clip: float

    def fuse(
        self,
        prior_logits: np.ndarray,
        feature_logits: np.ndarray,
        alpha: float | None = None,
        beta: float | None = None,
    ) -> np.ndarray:
        alpha_val = self.alpha_prior if alpha is None else float(alpha)
        beta_val = self.beta_feat if beta is None else float(beta)
        combined = alpha_val * np.asarray(prior_logits, dtype=np.float32) + beta_val * np.asarray(
            feature_logits, dtype=np.float32
        )
        return clip_logits(combined, self.logit_clip)
