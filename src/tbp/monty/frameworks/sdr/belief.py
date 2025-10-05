# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Shared belief container exposed to motor policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

import numpy as np


@dataclass
class BeliefPacket:
    """Container holding the latest fused belief state.

    Attributes:
        g_post_logits: Posterior phase logits after fusion.
        g_sdr: Binary allocentric phase SDR (flattened across modules).
        f_sdr: Binary feature SDR of the current observation.
        phase: Handle to the :class:`PhaseGridSDR` module responsible for kinematics.
        assoc_maps: Optional associative structures that the motor policy may query.
        helpers: Mapping of lightweight helper callables used by the policy (e.g.,
            top-k selection, entropy computation).
    """

    g_post_logits: np.ndarray
    g_sdr: np.ndarray
    f_sdr: np.ndarray
    phase: Any
    assoc_maps: Mapping[str, Any]
    helpers: Dict[str, Any]

    def copy_with(self, **kwargs: Any) -> "BeliefPacket":
        """Return a shallow copy with selected fields replaced."""

        data = {
            "g_post_logits": self.g_post_logits,
            "g_sdr": self.g_sdr,
            "f_sdr": self.f_sdr,
            "phase": self.phase,
            "assoc_maps": self.assoc_maps,
            "helpers": self.helpers,
        }
        data.update(kwargs)
        return BeliefPacket(**data)
