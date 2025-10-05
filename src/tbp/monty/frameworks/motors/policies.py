# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Motor policy used for active sensing in the SDR single-column stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np

from ..sdr.belief import BeliefPacket


@dataclass
class ActiveSensingPolicyConfig:
    action_set: Sequence[Tuple[float, float]]
    lookahead: int = 1
    w_info: float = 1.0
    w_loop: float = 0.3
    w_cost: float = 0.05


class ActiveSensingPolicySingle:
    """Evaluate candidate torus actions based on expected information gain."""

    def __init__(self, config: ActiveSensingPolicyConfig) -> None:
        if not config.action_set:
            raise ValueError("action_set must contain at least one action")
        self.config = config

    def choose(self, belief: BeliefPacket) -> np.ndarray:
        helpers = belief.helpers
        topk_phase = helpers["phase_topk"]
        topk_feat = helpers["feature_topk"]
        entropy = helpers["entropy"]
        peakiness = helpers["peakiness"]
        clipper = helpers["clip"]
        assoc_fp = belief.assoc_maps.get("FP")
        assoc_pf = belief.assoc_maps.get("PF")
        if assoc_fp is None or assoc_pf is None:
            return np.zeros(2, dtype=np.float32)
        best_score = -np.inf
        best_action = np.zeros(2, dtype=np.float32)
        base_entropy = entropy(belief.g_post_logits)
        for action in self.config.action_set:
            action_vec = np.asarray(action, dtype=np.float32)
            logits_next = belief.phase.roll_logits(belief.g_post_logits, action_vec)
            logits_next = clipper(logits_next)
            g_next = topk_phase(logits_next)
            feat_cf_logits = assoc_pf.predict_logits(g_next)
            feat_cf = topk_feat(feat_cf_logits)
            feedback_logits = assoc_fp.predict_logits(feat_cf)
            post2_logits = clipper(logits_next + feedback_logits)
            info_gain = base_entropy - entropy(post2_logits)
            loop_term = self.config.w_loop * peakiness(feedback_logits)
            cost_term = self.config.w_cost * np.linalg.norm(action_vec)
            score = self.config.w_info * info_gain + loop_term - cost_term
            if score > best_score:
                best_score = score
                best_action = action_vec
        return best_action.astype(np.float32)
