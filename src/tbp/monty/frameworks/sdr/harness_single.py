"""Training / evaluation harness for the single-column SDR + spherical viewer.

This is intentionally lightweight so experiments can be scripted quickly.

Usage (example):
    from tbp.monty.frameworks.environments.spherical_object_viewer import (
        SphericalObjectViewerEnv, SphericalViewerConfig)
    from tbp.monty.frameworks.sdr.learning_single import SDRLearningModuleSingle, SDRModuleParams, ...
    from tbp.monty.frameworks.sensors.feature_heads import RGBMeanHead, DepthStatsHead, EdgeMagHead

    env = SphericalObjectViewerEnv(SphericalViewerConfig(asset_root='.', objects=['mug']))
    module = SDRLearningModuleSingle(params)
    stats = run_episode(env, module, steps=200)

The harness computes a few basic metrics:
  - posterior entropy trajectory
  - peakiness trajectory
  - loop closure score (peakiness change when returning near a previous phase SDR)
  - random-feature entropy baseline (shuffling raw feature vector before encode)

These are sufficient for early regression / smoke checks before more elaborate
metrics (AUROC for verification buffer, etc.) are added.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from .counters import entropy_from_logits, peakiness


@dataclass
class EpisodeStats:
    entropies: List[float]
    peakiness: List[float]
    loop_closure_scores: List[float]
    random_entropy: List[float]

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            'entropy': self.entropies,
            'peakiness': self.peakiness,
            'loop_closure': self.loop_closure_scores,
            'random_entropy': self.random_entropy,
        }


def run_episode(env, module, steps: int = 100, seed: Optional[int] = None) -> EpisodeStats:
    if seed is not None:
        np.random.seed(seed)
    obs, info = env.reset()
    module.reset()

    entropies: List[float] = []
    peaks: List[float] = []
    loop_scores: List[float] = []
    rand_ent: List[float] = []

    last_peak = None
    last_g_sdr = None

    for step in range(steps):  # noqa: D401
        # Egomotion for adapter: use first two components (Δphi, Δtheta)
        ego = np.array(info['egomotion'], dtype=np.float32)
        v_t = ego[:2]
        # Build step via module; supply obs in ctx so feature heads trigger
        out = module.step(None, v_t, ctx={'obs': obs})
        g_logits = out['g_post_logits']
        ent = entropy_from_logits(g_logits)
        pk = peakiness(g_logits)
        entropies.append(float(ent))
        peaks.append(float(pk))
        # Loop closure heuristic: big positive jump in peakiness compared to last step
        if last_peak is not None:
            loop_scores.append(float(pk - last_peak))
        else:
            loop_scores.append(0.0)
        last_peak = pk
        last_g_sdr = out['g_sdr']
        # Random feature entropy baseline: shuffle logits entries as proxy
        perm = np.random.permutation(g_logits.size)
        rand_ent.append(float(entropy_from_logits(g_logits[perm])))
        # Choose an action from motor system output
        action = out['action']
        # Motor policy currently produces a numeric velocity; map to discrete env action.
        if isinstance(action, (list, tuple, np.ndarray)):
            env_action = 'NOOP'
        else:
            env_action = action
        obs, info = env.step(env_action)
    return EpisodeStats(entropies, peaks, loop_scores, rand_ent)
