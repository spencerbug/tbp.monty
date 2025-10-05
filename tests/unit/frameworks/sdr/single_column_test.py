# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Unit tests for the single-column SDR prototype."""

from __future__ import annotations

import numpy as np
import pytest

from tbp.monty.frameworks.sdr.assoc import AssocA_FP, AssocHyperParams
from tbp.monty.frameworks.sdr.counters import block_slices, entropy_from_logits, topk_block
from tbp.monty.frameworks.sdr.fusion import PhaseBeliefFusion
from tbp.monty.frameworks.sdr.learning_single import (
    ActiveSensingPolicyParams,
    AssocParams,
    EncoderParams,
    FusionParams,
    LoggerParams,
    MotorParams,
    PhaseGridParams,
    SDRLearningModuleSingle,
    SDRModuleParams,
)
from tbp.monty.frameworks.sdr.phase import PhaseGridSDR


def make_module_params(feature_dim: int, phase_cells: int, k_phase: int | None = None) -> SDRModuleParams:
    modules = 1
    cells_per_module = phase_cells
    k_phase = k_phase or min(3, cells_per_module)
    return SDRModuleParams(
        encoder=EncoderParams(D=feature_dim, k_active=min(3, feature_dim), boost=False, seed=1),
        phase=PhaseGridParams(
            M=modules,
            B_per_module=cells_per_module,
            K_per_module=k_phase,
            dt=0.05,
            orientations=[0.0],
            scales=[1.0],
        ),
        assoc=AssocParams(
            K_FP=min(3, feature_dim),
            K_PF=min(3, phase_cells),
            K_PP_neighbors=min(2, phase_cells),
            K_FF=min(3, feature_dim),
            eta_fp=0.5,
            eta_pf=0.5,
            eta_pp=0.5,
            eta_ff=0.5,
            gamma_fp=0.0,
            gamma_pf=0.0,
            gamma_pp=0.0,
            gamma_ff=0.0,
            use_ff=False,
        ),
        fusion=FusionParams(alpha_prior=1.0, beta_feat=1.0, logit_clip=12.0),
        motor_policy=ActiveSensingPolicyParams(action_set=[(0.0, 0.0)], lookahead=1, w_info=1.0, w_loop=0.0, w_cost=0.0),
        motor=MotorParams(max_step=0.0, jitter=0.0),
        logger=LoggerParams(realtime=False, topk_phase_for_canvas=3, topk_features_per_cell=3, out_dir=None),
    )


def test_topk_block_respects_budget() -> None:
    logits = np.array([0.1, 0.9, 0.3, 0.2, 2.0, 1.5, 0.7, 0.6], dtype=np.float32)
    slices = block_slices([4, 4])
    mask = topk_block(logits, slices, 2)
    assert mask.sum() == 4
    for slc in slices:
        assert mask[slc].sum() == 2


def test_hebbian_row_prune_limits_degree() -> None:
    assoc = AssocA_FP(phase_dim=3, feature_dim=5, params=AssocHyperParams(learning_rate=1.0, decay=0.0, row_budget=2))
    pre = np.array([1, 1, 1, 1, 1], dtype=np.float32)
    post = np.array([1, 1, 1], dtype=np.float32)
    for _ in range(3):
        assoc.hebbian_update(pre, post)
    assoc.row_prune_topk(2)
    assert np.all(np.count_nonzero(assoc.matrix, axis=1) <= 2)


def test_phase_roll_wraps_around() -> None:
    phase = PhaseGridSDR(module_sizes=[6], k_per_module=2, dt=0.1, orientations=[0.0], scales=[1.0])
    logits = np.arange(6, dtype=np.float32)
    rolled = phase.roll_logits(logits, (0.5, 0.0))
    # Rolling forward by 0.5 wraps the array roughly half way.
    assert np.isclose(rolled[0], logits[3])


def test_fusion_entropy_decreases_on_agreement() -> None:
    fusion = PhaseBeliefFusion(alpha_prior=1.0, beta_feat=1.0, logit_clip=12.0)
    prior = np.array([1.5, 0.2, -0.5], dtype=np.float32)
    feature = np.array([1.0, -0.4, -0.8], dtype=np.float32)
    fused = fusion.fuse(prior, feature)
    assert entropy_from_logits(fused) < entropy_from_logits(prior)


def test_smoke_pose_from_features() -> None:
    feature_dim = 8
    phase_cells = 4
    params = make_module_params(feature_dim, phase_cells)
    params.assoc.use_ff = False
    module = SDRLearningModuleSingle(params)
    module.A_FP.matrix[2, :2] = 2.0
    module.A_PF.matrix[:2, 2] = 3.0
    x_t = np.array([0.9, 0.8] + [0.1] * (feature_dim - 2), dtype=np.float32)
    v_t = np.zeros(2, dtype=np.float32)
    output = module.step(x_t, v_t)
    assert output["g_sdr"][2] == 1.0
    assert int(np.argmax(output["g_post_logits"])) == 2


def test_smoke_loop_closure_snap() -> None:
    feature_dim = 6
    phase_cells = 5
    params = make_module_params(feature_dim, phase_cells, k_phase=1)
    module = SDRLearningModuleSingle(params)
    module.A_PP.matrix[3, 1] = 2.0
    module.A_FP.matrix[0, 0] = 5.0
    module.A_PF.matrix[0, 0] = 5.0
    module.g_prev_sdr = np.zeros(phase_cells, dtype=np.float32)
    module.g_prev_sdr[1] = 1.0
    module.f_prev_sdr = np.zeros(feature_dim, dtype=np.float32)
    x_t = np.zeros(feature_dim, dtype=np.float32)
    x_t[0] = 1.0
    v_t = np.zeros(2, dtype=np.float32)
    output = module.step(x_t, v_t)
    assert int(np.argmax(output["g_post_logits"])) == 0
    assert output["g_sdr"][0] == 1.0
    assert output["g_sdr"][1] == 0.0
