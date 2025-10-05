# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Single-column SDR learning module implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..sensors import (
    build_feature_vector,
    RGBMeanHead,
    DepthStatsHead,
    EdgeMagHead,
)

from ..models.abstract_monty_classes import LearningModule
from ..motors.policies import ActiveSensingPolicyConfig, ActiveSensingPolicySingle
from ..motors.systems import GridTorusMotorConfig, GridTorusMotorSystem
from ..motors.motion_adapter import TorusMotionAdapter
from .assoc import AssocA_FF, AssocA_FP, AssocA_PF, AssocA_PP, AssocHyperParams
from .belief import BeliefPacket
from .counters import clip_logits, entropy_from_logits, peakiness, topk_binary, topk_block
from .encoders import HebbianSPEncoder
from .fusion import PhaseBeliefFusion
from .logger_counterfactual import CounterfactualCanvasLogger
from .phase import PhaseGridSDR


@dataclass
class EncoderParams:
    D: int
    k_active: int
    boost: bool = False
    seed: Optional[int] = None


@dataclass
class PhaseGridParams:
    M: int
    B_per_module: int
    K_per_module: int
    dt: float
    orientations: Sequence[float]
    scales: Sequence[float]


@dataclass
class AssocParams:
    K_FP: int
    K_PF: int
    K_PP_neighbors: int
    K_FF: int
    eta_fp: float
    eta_pf: float
    eta_pp: float
    eta_ff: float
    gamma_fp: float
    gamma_pf: float
    gamma_pp: float
    gamma_ff: float
    use_ff: bool = True


@dataclass
class FusionParams:
    alpha_prior: float
    beta_feat: float
    logit_clip: float


@dataclass
class ActiveSensingPolicyParams(ActiveSensingPolicyConfig):
    pass


@dataclass
class MotorParams(GridTorusMotorConfig):
    pass


@dataclass
class LoggerParams:
    realtime: bool
    topk_phase_for_canvas: int
    topk_features_per_cell: int
    out_dir: Optional[str] = None


@dataclass
class SDRModuleParams:
    encoder: EncoderParams
    phase: PhaseGridParams
    assoc: AssocParams
    fusion: FusionParams
    motor_policy: ActiveSensingPolicyParams
    motor: MotorParams
    logger: LoggerParams
    feature_heads: Optional[Sequence[str]] = None  # names resolved at runtime


class SDRLearningModuleSingle(LearningModule):
    """Implements the single-column SDR stack described in the blueprint."""

    def __init__(self, params: SDRModuleParams) -> None:
        super().__init__()
        self.params = params
        self.encoder = HebbianSPEncoder(
            dimension=params.encoder.D,
            k_active=params.encoder.k_active,
            seed=params.encoder.seed,
            boost=params.encoder.boost,
        )
        module_sizes = [params.phase.B_per_module for _ in range(params.phase.M)]
        self.phase = PhaseGridSDR(
            module_sizes=module_sizes,
            k_per_module=params.phase.K_per_module,
            dt=params.phase.dt,
            orientations=params.phase.orientations,
            scales=params.phase.scales,
        )
        phase_dim = self.phase.total_cells
        feature_dim = params.encoder.D
        self.A_FP = AssocA_FP(
            phase_dim,
            feature_dim,
            AssocHyperParams(params.assoc.eta_fp, params.assoc.gamma_fp, params.assoc.K_FP),
        )
        self.A_PF = AssocA_PF(
            feature_dim,
            phase_dim,
            AssocHyperParams(params.assoc.eta_pf, params.assoc.gamma_pf, params.assoc.K_PF),
        )
        self.A_PP = AssocA_PP(
            phase_dim,
            AssocHyperParams(params.assoc.eta_pp, params.assoc.gamma_pp, params.assoc.K_PP_neighbors),
        )
        self.A_FF: Optional[AssocA_FF]
        if params.assoc.use_ff and params.assoc.K_FF > 0:
            self.A_FF = AssocA_FF(
                feature_dim,
                AssocHyperParams(params.assoc.eta_ff, params.assoc.gamma_ff, params.assoc.K_FF),
            )
        else:
            self.A_FF = None
        self.fusion = PhaseBeliefFusion(
            alpha_prior=params.fusion.alpha_prior,
            beta_feat=params.fusion.beta_feat,
            logit_clip=params.fusion.logit_clip,
        )
        self.logger = CounterfactualCanvasLogger(
            realtime=params.logger.realtime,
            topk_phase_for_canvas=params.logger.topk_phase_for_canvas,
            topk_features_per_cell=params.logger.topk_features_per_cell,
            out_dir=params.logger.out_dir,
        )
        self.policy = ActiveSensingPolicySingle(params.motor_policy)
        self.motor_system = GridTorusMotorSystem(params.motor, self.policy)
        self.g_prev_sdr = np.zeros(phase_dim, dtype=np.float32)
        self.f_prev_sdr = np.zeros(feature_dim, dtype=np.float32)
        self._last_step_output: Optional[Dict[str, Any]] = None
        self._mode = "train"
        self._pending_inputs: Optional[Tuple[np.ndarray, np.ndarray, Optional[dict[str, Any]]]] = None

    # --- Experiment integration ---
    def reset(self) -> None:
        self.phase.reset()
        self.encoder.reset()
        self.g_prev_sdr.fill(0.0)
        self.f_prev_sdr.fill(0.0)
        self._last_step_output = None
        self._pending_inputs = None

    def pre_episode(self, *_: Any, **__: Any) -> None:  # noqa: ANN002, ANN003, D401
        """Reset internal buffers at the start of an episode."""

        self.reset()

    def post_episode(self) -> None:  # noqa: D401
        """No-op for single-column prototype."""

    def set_experiment_mode(self, mode: str) -> None:
        self._mode = mode

    def matching_step(self, *_sensory_inputs) -> Optional[Dict[str, Any]]:  # type: ignore[override]
        """Perform a matching/inference step.

        The base Monty pipeline (MontyBase._step_learning_modules) passes a
        "sensory_inputs" argument to each learning module's matching /
        exploratory step. The single-column SDR prototype internally queues
        (x_t, v_t, ctx) via queue_inputs before the experiment loop invokes
        matching_step. To remain compatible with both the standalone runner
        and any future integration into the generic MontyExperiment loop we
        accept and ignore any positional arguments here.
        """
        if self._pending_inputs is None:
            return None
        x_t, v_t, ctx = self._pending_inputs
        result = self.step(x_t, v_t, ctx)
        self._pending_inputs = None
        return result

    def exploratory_step(self, *_sensory_inputs) -> Optional[Dict[str, Any]]:  # type: ignore[override]
        return self.matching_step()

    def receive_votes(self, votes: Any) -> None:  # noqa: D401
        """Prototype ignores inter-column votes."""

    def send_out_vote(self) -> set[str]:  # noqa: D401
        """No votes emitted by the single-column prototype."""

        return set()

    def propose_goal_state(self) -> None:  # noqa: D401
        """Goal-state planning is out of scope for the prototype."""

        return None

    def get_output(self) -> Optional[Dict[str, Any]]:
        return self._last_step_output

    def queue_inputs(self, observation: np.ndarray, velocity: np.ndarray, ctx: Optional[dict[str, Any]] = None) -> None:
        self._pending_inputs = (np.asarray(observation, dtype=np.float32), np.asarray(velocity, dtype=np.float32), ctx)

    # --- Core algorithm ---
    def step(
        self,
        x_t: Sequence[float] | None,
        v_t: Sequence[float],
        ctx: Optional[dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # If raw feature vector not supplied, attempt to build from observational context (spherical env path)
        if x_t is None and ctx is not None and "obs" in ctx:
            try:
                obs = ctx["obs"]
                # Build vector using configured heads (fallback to defaults)
                head_objs = []
                registry = {
                    "RGBMeanHead": RGBMeanHead,
                    "DepthStatsHead": DepthStatsHead,
                    "EdgeMagHead": EdgeMagHead,
                }
                names = self.params.feature_heads or ("RGBMeanHead", "DepthStatsHead", "EdgeMagHead")
                for n in names:
                    if n in registry:
                        head_objs.append(registry[n]())
                feature_vec = build_feature_vector(
                    obs,
                    heads=head_objs,
                    agent_id="agent_id_0",
                    view_name="spherical_view",
                )
                x_arr = feature_vec
            except Exception:  # pragma: no cover - fallback to zeros
                x_arr = np.zeros(self.params.encoder.D, dtype=np.float32)
        else:
            x_arr = np.asarray(x_t if x_t is not None else np.zeros(self.params.encoder.D), dtype=np.float32)
        f_sdr = self.encoder.encode(x_arr)
        # If caller passed a 3D egomotion vector, adapt it to 2D phase velocity.
        v_arr = np.asarray(v_t, dtype=np.float32)
        if v_arr.size >= 3:
            # Lazy-init a default motion adapter (identity planar mapping)
            if not hasattr(self, "_motion_adapter"):
                self._motion_adapter = TorusMotionAdapter(scale=1.0, max_speed=0.5)  # noqa: SLF001
            v_eff = self._motion_adapter.to_phase_velocity(v_arr)
        else:
            v_eff = v_arr
        self.phase.update_with_velocity(v_eff)
        g_prior = self.A_PP.predict_logits(self.g_prev_sdr)
        g_feat = self.A_FP.predict_logits(f_sdr)
        g_post = self.fusion.fuse(g_prior, g_feat)
        g_sdr = topk_block(g_post, self.phase.module_slices, self.phase.k_per_module)
        f_hat_logits = self.A_PF.predict_logits(g_sdr)
        f_hat_sdr = topk_binary(f_hat_logits, self.params.encoder.k_active)

        self.A_FP.hebbian_update(f_sdr, g_sdr)
        self.A_FP.row_prune_topk(self.params.assoc.K_FP)
        self.A_PF.hebbian_update(g_sdr, f_sdr)
        self.A_PF.row_prune_topk(self.params.assoc.K_PF)
        self.A_PP.hebbian_update(self.g_prev_sdr, g_sdr)
        self.A_PP.row_prune_topk(self.params.assoc.K_PP_neighbors)
        if self.A_FF is not None and self.f_prev_sdr.any():
            self.A_FF.hebbian_update(self.f_prev_sdr, f_sdr)
            self.A_FF.row_prune_topk(self.params.assoc.K_FF)

        # Compute clip counts / fraction before logging
        clipped_logits = np.abs(g_post) >= self.params.fusion.logit_clip
        clip_frac = float(clipped_logits.sum()) / float(g_post.size)
        # Enrich context with additional per-step metrics expected downstream
        step_ctx = dict(ctx or {})
        step_ctx.update({
            "clip_frac": clip_frac,
        })
        self.logger.tick(
            f_sdr,
            g_sdr,
            g_post,
            {"PF": self.A_PF, "PP": self.A_PP, "FP": self.A_FP},
            step_ctx,
            f_hat_sdr=f_hat_sdr,
            g_prev_sdr=self.g_prev_sdr,
            f_prev_sdr=self.f_prev_sdr,
            logit_clip=self.params.fusion.logit_clip,
        )

        helpers = {
            "phase_topk": lambda logits: topk_block(logits, self.phase.module_slices, self.phase.k_per_module),
            "feature_topk": lambda logits: topk_binary(logits, self.params.encoder.k_active),
            "entropy": entropy_from_logits,
            "peakiness": peakiness,
            "clip": lambda logits: clip_logits(np.asarray(logits, dtype=np.float32), self.params.fusion.logit_clip),
        }
        belief = BeliefPacket(
            g_post_logits=g_post,
            g_sdr=g_sdr,
            f_sdr=f_sdr,
            phase=self.phase,
            assoc_maps={"FP": self.A_FP, "PF": self.A_PF},
            helpers=helpers,
        )
        # Motor system step
        obs, v_eff_motor, action = self.motor_system.step(belief)
        self.g_prev_sdr = g_sdr
        self.f_prev_sdr = f_sdr

        output = {
            "obs": obs,
            "v_t": v_eff_motor,
            "action": action,
            "g_sdr": g_sdr,
            "f_sdr": f_sdr,
            "g_post_logits": g_post,
            "f_hat_sdr": f_hat_sdr,
            "clip_frac": clip_frac,
        }
        self._last_step_output = output
        return output

    # --- Persistence ---
    def state_dict(self) -> Dict[str, Any]:
        state = {
            "encoder": {
                "permanences": self.encoder._permanences.copy(),  # noqa: SLF001
                "duty": self.encoder._duty_cycle.copy(),  # noqa: SLF001
            },
            "A_FP": self.A_FP.state_dict(),
            "A_PF": self.A_PF.state_dict(),
            "A_PP": self.A_PP.state_dict(),
            "g_prev": self.g_prev_sdr.copy(),
            "f_prev": self.f_prev_sdr.copy(),
        }
        if self.A_FF is not None:
            state["A_FF"] = self.A_FF.state_dict()
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.encoder._permanences = state["encoder"]["permanences"].copy()  # noqa: SLF001
        self.encoder._duty_cycle = state["encoder"]["duty"].copy()  # noqa: SLF001
        self.A_FP.load_state_dict(state["A_FP"])
        self.A_PF.load_state_dict(state["A_PF"])
        self.A_PP.load_state_dict(state["A_PP"])
        if self.A_FF is not None and "A_FF" in state:
            self.A_FF.load_state_dict(state["A_FF"])
        self.g_prev_sdr = state["g_prev"].copy()
        self.f_prev_sdr = state["f_prev"].copy()
