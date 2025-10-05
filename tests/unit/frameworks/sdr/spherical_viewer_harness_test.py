from __future__ import annotations

import numpy as np

from tbp.monty.frameworks.environments.spherical_object_viewer import (
    SphericalObjectViewerEnv, SphericalViewerConfig)
from tbp.monty.frameworks.sdr.learning_single import (
    SDRLearningModuleSingle, SDRModuleParams, EncoderParams, PhaseGridParams, AssocParams, FusionParams, ActiveSensingPolicyParams, MotorParams, LoggerParams)
from tbp.monty.frameworks.sdr.harness_single import run_episode


def make_params():
    return SDRModuleParams(
        encoder=EncoderParams(D=32, k_active=8, boost=False, seed=0),
        phase=PhaseGridParams(M=2, B_per_module=16, K_per_module=2, dt=0.05, orientations=[0.0, 0.5], scales=[1.0, 1.3]),
        assoc=AssocParams(K_FP=8, K_PF=8, K_PP_neighbors=4, K_FF=4,
                          eta_fp=0.1, eta_pf=0.1, eta_pp=0.1, eta_ff=0.1,
                          gamma_fp=0.0, gamma_pf=0.0, gamma_pp=0.0, gamma_ff=0.0,
                          use_ff=False),
        fusion=FusionParams(alpha_prior=1.0, beta_feat=1.0, logit_clip=8.0),
        motor_policy=ActiveSensingPolicyParams(action_set=[(0.0,0.0)], lookahead=1, w_info=1.0, w_loop=0.0, w_cost=0.0),
        motor=MotorParams(max_step=0.0, jitter=0.0),
        logger=LoggerParams(realtime=False, topk_phase_for_canvas=4, topk_features_per_cell=4, out_dir=None),
    )


def test_episode_runs_and_entropy_nonnegative():
    env = SphericalObjectViewerEnv(SphericalViewerConfig(asset_root='.', objects=['objA','objB'], H=32, W=32))
    module = SDRLearningModuleSingle(make_params())
    stats = run_episode(env, module, steps=15, seed=123)
    d = stats.to_dict()
    assert len(d['entropy']) == 15
    assert all(e >= 0.0 for e in d['entropy'])
    # Peakiness (max - mean) should be non-negative and not explode absurdly for this small test (~< 20)
    assert all(0.0 <= p <= 20.0 for p in d['peakiness'])
    # Random entropy baseline should not systematically be lower than true entropy for every step
    assert any(r >= e for r, e in zip(d['random_entropy'], d['entropy']))
