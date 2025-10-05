# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Formal MontyExperiment configuration for SDR single-column spherical demo."""

from __future__ import annotations

from dataclasses import asdict
import os

from tbp.monty.frameworks.experiments.sdr_single_column_experiment import (
    SDRSingleColumnExperiment,
    SDRExperimentParams,
    SDRModuleParams,
    EncoderParams,
    PhaseGridParams,
    AssocParams,
    FusionParams,
    ActiveSensingPolicyParams,
    MotorParams,
    LoggerParams,
)
from tbp.monty.frameworks.environments.spherical_object_viewer import SphericalViewerConfig
from tbp.monty.frameworks.config_utils.config_args import LoggingConfig
from tbp.monty.frameworks.config_utils.make_dataset_configs import ExperimentArgs


def _default_sdr_params() -> SDRExperimentParams:
    module_params = SDRModuleParams(
        encoder=EncoderParams(D=1024, k_active=32, boost=False, seed=7),
        phase=PhaseGridParams(
            M=3,
            B_per_module=256,
            K_per_module=8,
            dt=0.05,
            orientations=[0.0, 0.4, 0.8],
            scales=[1.0, 1.3, 1.7],
        ),
        assoc=AssocParams(
            K_FP=24,
            K_PF=24,
            K_PP_neighbors=10,
            K_FF=0,
            eta_fp=0.10,
            eta_pf=0.10,
            eta_pp=0.05,
            eta_ff=0.0,
            gamma_fp=5e-4,
            gamma_pf=5e-4,
            gamma_pp=5e-4,
            gamma_ff=0.0,
            use_ff=False,
        ),
        fusion=FusionParams(alpha_prior=1.0, beta_feat=1.0, logit_clip=12.0),
        motor_policy=ActiveSensingPolicyParams(
            action_set=[
                (0.0, 0.0), # no movement
                (0.08, 0.0), # right
                (-0.08, 0.0), # left
                (0.0, 0.05), # up
                (0.0, -0.05), # down
                (0.08, 0.05), # up-right
                (-0.08, 0.05), # up-left
                (0.08, -0.05), # down-right
                (-0.08, -0.05), # down-left
            ],
            lookahead=1,
            w_info=1.0,
            w_loop=0.3,
            w_cost=0.05,
        ),
        motor=MotorParams(max_step=0.12, jitter=0.0),
        logger=LoggerParams(
            realtime=False,
            topk_phase_for_canvas=5,
            topk_features_per_cell=48,
            out_dir=None,
        ),
        feature_heads=("RGBMeanHead", "DepthStatsHead", "EdgeMagHead"),
    )
    env_cfg = SphericalViewerConfig(
        asset_root="${MONTY_DATA:-~/tbp/data}/habitat",
        objects=["025_mug", "011_banana"],
        H=96,
        W=96,
        dphi=0.08,
        dtheta=0.05,
        renderers=("rgb", "depth"),
    )
    return SDRExperimentParams(
        module=module_params,
        env=env_cfg,
        episodes=4,
        steps_per_episode=64,
    )


def build_formal_sdr_config():
    return dict(
        experiment_class=SDRSingleColumnExperiment,
        experiment_args=ExperimentArgs(
            do_train=True,
            do_eval=False,
            max_train_steps=0,  # Unused by custom loop
            max_eval_steps=0,
            n_train_epochs=1,  # Interpreted as a single pass over episodes
            n_eval_epochs=0,
        ),
        logging_config=LoggingConfig(
            output_dir=os.path.expanduser("~/tbp/results/monty/sdr/sdr_single_column_demo"),
            run_name="sdr_single_column_spherical_demo",
            python_log_level="INFO",
        ),
        # Custom payload parsed by SDRSingleColumnExperiment
        sdr_experiment_params=_default_sdr_params(),
    )


# Export CONFIGS dict consumed by loader
CONFIG = build_formal_sdr_config()

