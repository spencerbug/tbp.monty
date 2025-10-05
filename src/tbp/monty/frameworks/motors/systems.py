# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Motor system wiring for the SDR single-column stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .policies import ActiveSensingPolicySingle
from ..sdr.belief import BeliefPacket


@dataclass
class GridTorusMotorConfig:
    max_step: float = 0.1
    jitter: float = 0.0


class GridTorusMotorSystem:
    """Wrapper that applies the motor policy and optionally drives an environment."""

    def __init__(
        self,
        config: GridTorusMotorConfig,
        policy: ActiveSensingPolicySingle,
        env: Optional[object] = None,
    ) -> None:
        self.config = config
        self.policy = policy
        self.env = env
        self._rng = np.random.default_rng()

    def step(self, belief: BeliefPacket) -> tuple[object, np.ndarray, np.ndarray]:
        action = self.policy.choose(belief)
        action = self._apply_constraints(action)
        if self.env is not None and hasattr(self.env, "move_and_sense"):
            obs, velocity = self.env.move_and_sense(action)
        else:
            obs = {"action": action.tolist()}
            velocity = action
        return obs, velocity, action

    def _apply_constraints(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        norm = np.linalg.norm(action)
        if norm > self.config.max_step > 0:
            action = action * (self.config.max_step / norm)
        if self.config.jitter > 0:
            noise = self._rng.normal(scale=self.config.jitter, size=action.shape)
            action = action + noise.astype(np.float32)
        return action.astype(np.float32)

    def install_environment(self, env: object) -> None:
        self.env = env
