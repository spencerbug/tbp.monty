"""SDR single-column spherical viewer experiment (formal MontyExperiment wrapper).

This wraps the lightweight `SphericalObjectViewerEnv` + `SDRLearningModuleSingle`
inside a MontyExperiment-compatible interface so it can be launched through the
standard `benchmarks/run.py` entrypoint without bespoke bypass logic.

Design notes:
 - We bypass the standard Monty model/dataloader stack and instead manage the
   environment + learning module directly. The base MontyExperiment methods
   that assume presence of a monty model & dataloaders are overridden.
 - Logging: we still instantiate the python + monty data loggers so that output
   directory conventions and CLI flags remain consistent. The SDR module keeps
   its own internal per-step logger (`CounterfactualCanvasLogger`); we surface
   episode summaries through a CSV written in this experiment's output_dir.
 - Future extensions (loop closure events, additional metrics) can hook into
   `_log_step_metrics` where we already compute overlaps, reconstruction, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

from .monty_experiment import MontyExperiment
from ..sdr.learning_single import (
    SDRLearningModuleSingle,
    SDRModuleParams,
    EncoderParams,
    PhaseGridParams,
    AssocParams,
    FusionParams,
    ActiveSensingPolicyParams,
    MotorParams,
    LoggerParams,
)
from ..sdr.counters import entropy_from_logits, peakiness
from ..environments.spherical_object_viewer import (
    SphericalObjectViewerEnv,
    SphericalViewerConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class SDRExperimentParams:
    """Top-level params for configuring the formal SDR experiment."""

    module: SDRModuleParams
    env: SphericalViewerConfig
    episodes: int = 4
    steps_per_episode: int = 64
    episode_summary_csv: str = "episode_summaries.csv"
    per_step_csv: str = "step_metrics.csv"


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def _avg_row_degree(mat: np.ndarray) -> float:
    if mat.size == 0:
        return 0.0
    return float(np.count_nonzero(mat) / mat.shape[0])


class SDRSingleColumnExperiment(MontyExperiment):
    """MontyExperiment-conforming wrapper for the single-column SDR demo."""

    def __init__(self, config: Dict[str, Any]):  # noqa: D401
        # Extract and stash SDR-specific params before parent init mutates config
        self._raw_config = config
        raw = config.get("sdr_experiment_params")
        if isinstance(raw, SDRExperimentParams):
            self.sdr_params = raw
        else:
            # Reconstruct dataclasses from nested dicts (robust to prior asdict usage)
            def _to_dataclass(dc_cls, data):
                if isinstance(data, dc_cls):
                    return data
                if not isinstance(data, dict):
                    raise TypeError(f"Expected dict for {dc_cls.__name__}, got {type(data)}")
                # Map kwargs: if field type itself is a dataclass we recurse manually based on name
                kwargs = {}
                for field_name, field_def in dc_cls.__dataclass_fields__.items():  # type: ignore
                    if field_name not in data:
                        continue
                    val = data[field_name]
                    # Identify nested SDR module param classes by name match
                    nested_cls_map = {
                        'encoder': EncoderParams,
                        'phase': PhaseGridParams,
                        'assoc': AssocParams,
                        'fusion': FusionParams,
                        'motor_policy': ActiveSensingPolicyParams,
                        'motor': MotorParams,
                        'logger': LoggerParams,
                        'module': SDRModuleParams,
                        'env': SphericalViewerConfig,
                    }
                    if field_name in nested_cls_map and isinstance(val, dict):
                        kwargs[field_name] = _to_dataclass(nested_cls_map[field_name], val)
                    else:
                        kwargs[field_name] = val
                return dc_cls(**kwargs)
            # First reconstruct module/env then top-level params
            if isinstance(raw, dict) and 'module' in raw and isinstance(raw['module'], dict):
                raw['module'] = _to_dataclass(SDRModuleParams, raw['module'])
            if isinstance(raw, dict) and 'env' in raw and isinstance(raw['env'], dict):
                raw['env'] = _to_dataclass(SphericalViewerConfig, raw['env'])
            self.sdr_params = _to_dataclass(SDRExperimentParams, raw)
        super().__init__(config)

    # ---- Overridden setup -------------------------------------------------
    def setup_experiment(self, config: Dict[str, Any]):  # noqa: D401
        # Only initialize python + monty data loggers (for directory + handlers)
        self.init_loggers(config["logging_config"])
        # Minimal dummy monty logger infra (empty learning_modules list replaced later)
        # Provide a placeholder monty logger so callback handler works.
        self.model = type("_SDRShim", (), {  # simple shim object
            "LOGGING_REGISTRY": {},
            "learning_modules": [],
            "sensor_modules": [],
            "motor_system": None,
            "experiment_mode": "train",
            "set_experiment_mode": lambda _self, mode: setattr(_self, "experiment_mode", mode),
            "pre_episode": lambda *_a, **_k: None,
            "post_episode": lambda *_a, **_k: None,
            "state_dict": lambda *_a, **_k: {},
        })()
        # Initialize monty data loggers (will attach to shim)
        self.init_monty_data_loggers(config["logging_config"])
        # Replace shim learning_modules with our SDR module for any handlers that inspect it
        self.module = SDRLearningModuleSingle(self.sdr_params.module)
        self.model.learning_modules = [self.module]
        # Environment
        self.env = SphericalObjectViewerEnv(self.sdr_params.env)
        # Counters
        self.init_counters()
        self.total_steps_global = 0
        # Provide attributes expected by parent close()/context manager
        self.dataset = None  # type: ignore
        self.eval_dataset = None  # type: ignore
        # CSV writers prepared lazily
        self._step_csv_path = Path(self.output_dir) / self.sdr_params.per_step_csv
        self._episode_csv_path = (
            Path(self.output_dir) / self.sdr_params.episode_summary_csv
        )
        self._step_header_written = False
        self._episode_header_written = False

    # ---- Training / Eval loops -------------------------------------------
    def train(self):  # noqa: D401
        self.module.set_experiment_mode("train")
        self.logger_handler.pre_train(self.logger_args)
        for ep in range(self.sdr_params.episodes):
            self._run_episode(ep)
        self.logger_handler.post_train(self.logger_args)

    def evaluate(self):  # noqa: D401
        # For now reuse same loop (could separate metrics later)
        self.module.set_experiment_mode("eval")
        self.logger_handler.pre_eval(self.logger_args)
        for ep in range(self.sdr_params.episodes):
            self._run_episode(ep, eval_mode=True)
        self.logger_handler.post_eval(self.logger_args)

    # ---- Episode execution -----------------------------------------------
    def _run_episode(self, ep: int, eval_mode: bool = False):
        mode = "eval" if eval_mode else "train"
        self.model.set_experiment_mode(mode)
        self.logger_handler.pre_episode(self.logger_args)
        obs, info = self.env.reset()
        self.module.reset()
        f_prev = None
        g_prev = None
        prev_entropy: Optional[float] = None
        step_rows = []
        for t in range(self.sdr_params.steps_per_episode):
            eg = info["egomotion"]
            v_t = np.asarray(eg[:2], dtype=np.float32)
            out = self.module.step(None, v_t, ctx={"obs": obs})
            g_logits = out["g_post_logits"]
            f_sdr = out["f_sdr"]
            g_sdr = out["g_sdr"]
            f_hat = out["f_hat_sdr"]
            ent = entropy_from_logits(g_logits)
            pk = peakiness(g_logits)
            recon_j = _jaccard(f_sdr, f_hat)
            Og = _jaccard(g_prev, g_sdr) if g_prev is not None else 0.0
            Of = _jaccard(f_prev, f_sdr) if f_prev is not None else 0.0
            loop_score = (prev_entropy - ent) if prev_entropy is not None else 0.0
            A_FP_deg = _avg_row_degree(self.module.A_FP.matrix)
            A_PF_deg = _avg_row_degree(self.module.A_PF.matrix)
            A_PP_deg = _avg_row_degree(self.module.A_PP.matrix)
            cf = out["clip_frac"]
            step_rows.append([
                ep,
                t,
                mode,
                ent,
                pk,
                recon_j,
                Og,
                Of,
                A_FP_deg,
                A_PF_deg,
                A_PP_deg,
                cf,
                loop_score,
            ])
            f_prev = f_sdr
            g_prev = g_sdr
            prev_entropy = ent
            # Advance environment using motor action
            action_vec = out["action"]
            # Map continuous Δφ,Δθ to nearest discrete env action
            env_action = self._nearest_action(
                action_vec[0], action_vec[1], self.env.dphi, self.env.dtheta
            )
            obs, info = self.env.step(env_action)

        # Write per-step metrics
        self._write_step_rows(step_rows)
        # Episode summary from module logger
        ep_summary = self.module.logger.finalize_episode() or {}
        self._write_episode_summary(ep, ep_summary)
        self.logger_handler.post_episode(self.logger_args)

    # ---- CSV helpers -----------------------------------------------------
    def _write_step_rows(self, rows):
        header = [
            "episode",
            "step",
            "mode",
            "entropy",
            "peakiness",
            "recon_jaccard",
            "Og",
            "Of",
            "A_FP_deg",
            "A_PF_deg",
            "A_PP_deg",
            "clip_frac",
            "loop_closure_score",
        ]
        self._step_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self._step_csv_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if not self._step_header_written:
                writer.writerow(header)
                self._step_header_written = True
            writer.writerows(rows)

    def _write_episode_summary(self, ep: int, summary: Dict[str, Any]):
        header = [
            "episode",
            "start_entropy",
            "end_entropy",
            "entropy_drop",
            "mean_recon_j",
            "mean_recon_f1",
            "mean_Og",
            "mean_f_active",
            "mean_g_active",
            "steps",
        ]
        values = [
            ep,
            summary.get("start_entropy"),
            summary.get("end_entropy"),
            summary.get("entropy_drop"),
            summary.get("mean_recon_j"),
            summary.get("mean_recon_f1"),
            summary.get("mean_Og"),
            summary.get("mean_f_active"),
            summary.get("mean_g_active"),
            summary.get("steps"),
        ]
        self._episode_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self._episode_csv_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if not self._episode_header_written:
                writer.writerow(header)
                self._episode_header_written = True
            writer.writerow(values)

    # ---- Utilities -------------------------------------------------------
    @staticmethod
    def _nearest_action(dphi: float, dtheta: float, dphi_step: float, dtheta_step: float) -> str:
        def _sign(delta, step):
            if abs(delta) < 0.5 * step:
                return 0
            return 1 if delta > 0 else -1

        sx = _sign(dphi, dphi_step)
        sy = _sign(dtheta, dtheta_step)
        if sx == 0 and sy == 0:
            return "NOOP"
        if sx == 1 and sy == 0:
            return "TURN_LEFT"
        if sx == -1 and sy == 0:
            return "TURN_RIGHT"
        if sx == 0 and sy == 1:
            return "TILT_UP"
        if sx == 0 and sy == -1:
            return "TILT_DOWN"
        # Fallback to dominant axis
        return "TURN_LEFT" if abs(dphi) >= abs(dtheta) and sx != 0 else ("TILT_UP" if sy > 0 else "TILT_DOWN")

    # ---- Disabled Monty paths (not used) ---------------------------------
    def load_dataset_and_dataloaders(self, config):  # noqa: D401
        # Override to skip dataset creation.
        self.train_dataloader = None
        self.eval_dataloader = None

    def init_monty_data_loggers(self, logging_config):  # noqa: D401
        # Reuse parent implementation but guard against missing LOGGING_REGISTRY entries.
        super().init_monty_data_loggers(logging_config)

    def save_state_dict(self, output_dir=None):  # noqa: D401
        # Optionally persist SDR module weights (future extension)
        pass

__all__ = [
    "SDRSingleColumnExperiment",
    "SDRExperimentParams",
    "SDRModuleParams",
    "EncoderParams",
    "PhaseGridParams",
    "AssocParams",
    "FusionParams",
    "ActiveSensingPolicyParams",
    "MotorParams",
    "LoggerParams",
]
