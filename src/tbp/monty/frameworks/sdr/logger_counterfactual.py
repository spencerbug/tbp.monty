# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Counterfactual / introspection logger for the single-column SDR stack.

Rewritten clean version (removes prior nested class duplication)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Optional
import json
import numpy as np

from .counters import entropy_from_logits, topk_binary


@dataclass
class CounterfactualCanvasLogger:
    realtime: bool
    topk_phase_for_canvas: int
    topk_features_per_cell: int
    out_dir: Optional[str] = None

    def __post_init__(self) -> None:  # noqa: D401
        self._history: list[dict[str, Any]] = []
        self._path = Path(self.out_dir) if self.out_dir else None
        if self._path is not None:
            self._path.mkdir(parents=True, exist_ok=True)

    def tick(
        self,
        f_sdr: np.ndarray,
        g_sdr: np.ndarray,
        g_logits: np.ndarray,
        maps: Mapping[str, Any],
        ctx: Optional[MutableMapping[str, Any]] = None,
        *,
        f_hat_sdr: Optional[np.ndarray] = None,
        g_prev_sdr: Optional[np.ndarray] = None,
        f_prev_sdr: Optional[np.ndarray] = None,
        logit_clip: Optional[float] = None,
    ) -> None:
        assoc_pf = maps.get("PF")
        if assoc_pf is None:
            return
        topk_cells = self._topk_indices(g_logits, self.topk_phase_for_canvas)
        canvas_entries = []
        for cell_idx in topk_cells:
            one_hot = np.zeros_like(g_logits)
            one_hot[cell_idx] = 1.0
            feat_logits = assoc_pf.predict_logits(one_hot)
            feat_mask = topk_binary(feat_logits, self.topk_features_per_cell)
            canvas_entries.append(
                dict(
                    cell=int(cell_idx),
                    weight=float(g_logits[cell_idx]),
                    features=feat_mask.nonzero()[0].tolist(),
                )
            )
        f_active = int((f_sdr > 0).sum())
        g_active = int((g_sdr > 0).sum())
        ent = entropy_from_logits(g_logits)
        recon_j = recon_f1 = recon_cos = None
        if f_hat_sdr is not None:
            inter = float(np.logical_and(f_sdr > 0, f_hat_sdr > 0).sum())
            union = float(np.logical_or(f_sdr > 0, f_hat_sdr > 0).sum())
            recon_j = inter / union if union > 0 else 0.0
            prec = inter / float((f_hat_sdr > 0).sum() or 1)
            rec = inter / float((f_sdr > 0).sum() or 1)
            recon_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            denom = np.sqrt(float((f_sdr > 0).sum() or 1) * float((f_hat_sdr > 0).sum() or 1))
            if denom > 0:
                recon_cos = inter / denom
        Og = Of = None
        if g_prev_sdr is not None:
            inter_g = float(np.logical_and(g_prev_sdr > 0, g_sdr > 0).sum())
            union_g = float(np.logical_or(g_prev_sdr > 0, g_sdr > 0).sum())
            Og = inter_g / union_g if union_g > 0 else 0.0
        if f_prev_sdr is not None:
            inter_f = float(np.logical_and(f_prev_sdr > 0, f_sdr > 0).sum())
            union_f = float(np.logical_or(f_prev_sdr > 0, f_sdr > 0).sum())
            Of = inter_f / union_f if union_f > 0 else 0.0
        ell_PP = None
        assoc_pp = maps.get("PP")
        if assoc_pp is not None and g_prev_sdr is not None:
            try:
                mat = getattr(assoc_pp, "matrix", None)
                if mat is not None:
                    prev_ix = np.nonzero(g_prev_sdr)[0]
                    cur_ix = set(np.nonzero(g_sdr)[0].tolist())
                    hits = tot = 0
                    for i in prev_ix:
                        row = mat[i]
                        if hasattr(row, "nonzero"):
                            neigh = set(row.nonzero()[0].tolist())
                        else:
                            neigh = set(np.nonzero(row)[0].tolist())
                        hits += len(neigh & cur_ix)
                        tot += len(neigh) or 1
                    ell_PP = hits / tot if tot > 0 else None
            except Exception:  # pragma: no cover
                ell_PP = None
        ell_FPF = None
        assoc_fp = maps.get("FP")
        if assoc_fp is not None and assoc_pf is not None and f_prev_sdr is not None:
            try:
                feat_logits_cycle = assoc_pf.predict_logits(g_sdr)
                hat_f = topk_binary(feat_logits_cycle, self.topk_features_per_cell)
                back_logits = assoc_fp.predict_logits(hat_f)
                back_phase = topk_binary(back_logits, g_sdr.size)
                inter_cycle = float(np.logical_and(g_sdr > 0, back_phase > 0).sum())
                union_cycle = float(np.logical_or(g_sdr > 0, back_phase > 0).sum())
                j_cycle = inter_cycle / union_cycle if union_cycle > 0 else 0.0
                if g_prev_sdr is not None:
                    inter_prev = float(np.logical_and(g_prev_sdr > 0, g_sdr > 0).sum())
                    union_prev = float(np.logical_or(g_prev_sdr > 0, g_sdr > 0).sum())
                    j_prev = inter_prev / union_prev if union_prev > 0 else 0.0
                    ell_FPF = j_cycle - j_prev
            except Exception:  # pragma: no cover
                ell_FPF = None
        def _avg_deg(mm):
            try:
                mat = getattr(mm, "matrix", None)
                if mat is None:
                    return None
                return float(np.count_nonzero(mat) / mat.shape[0])
            except Exception:  # pragma: no cover
                return None
        deg_FP = _avg_deg(maps.get("FP"))
        deg_PF = _avg_deg(maps.get("PF"))
        deg_PP = _avg_deg(maps.get("PP"))
        clip_frac = None
        if logit_clip is not None and logit_clip > 0:
            clip_frac = float(np.mean((g_logits >= logit_clip) | (g_logits <= -logit_clip)))
        snapshot = dict(
            entropy=ent,
            f_active=f_active,
            g_active=g_active,
            recon_j=recon_j,
            recon_f1=recon_f1,
            recon_cos=recon_cos,
            Og=Og,
            Of=Of,
            ell_PP=ell_PP,
            ell_FPF=ell_FPF,
            deg_FP=deg_FP,
            deg_PF=deg_PF,
            deg_PP=deg_PP,
            clip_frac=clip_frac,
            canvas=canvas_entries,
        )
        if ctx is not None:
            snapshot.update(ctx)
        self._history.append(snapshot)
        if self._path is not None:
            file_path = self._path / f"tick_{len(self._history):05d}.json"
            file_path.write_text(json.dumps(self._to_jsonable(snapshot), indent=2))

    @staticmethod
    def _topk_indices(logits: np.ndarray, k: int) -> Iterable[int]:
        if k <= 0:
            return []
        k = min(k, logits.size)
        idx = np.argpartition(-logits, k - 1)[:k]
        return np.array(sorted(idx, key=lambda i: -logits[i]))

    @staticmethod
    def _to_jsonable(obj):  # type: ignore[explicit-any]
        if isinstance(obj, (int, float, str)) or obj is None:
            return obj
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            if obj.ndim == 0:
                return obj.item()
            return obj.tolist()
        if isinstance(obj, list):
            return [CounterfactualCanvasLogger._to_jsonable(x) for x in obj]
        if isinstance(obj, dict):
            return {k: CounterfactualCanvasLogger._to_jsonable(v) for k, v in obj.items()}
        return str(obj)

    @property
    def history(self) -> list[dict[str, Any]]:
        return self._history

    def finalize_episode(self) -> dict[str, Any]:
        if not self._history:
            return {}
        entropies = [h.get("entropy", 0.0) for h in self._history]
        start_ent, end_ent = entropies[0], entropies[-1]
        drop_ent = start_ent - end_ent
        def _mean(key: str):
            vals = [h[key] for h in self._history if h.get(key) is not None]
            return float(np.mean(vals)) if vals else None
        summary = dict(
            start_entropy=start_ent,
            end_entropy=end_ent,
            entropy_drop=drop_ent,
            mean_recon_j=_mean("recon_j"),
            mean_recon_f1=_mean("recon_f1"),
            mean_Og=_mean("Og"),
            mean_f_active=_mean("f_active"),
            mean_g_active=_mean("g_active"),
            steps=len(self._history),
        )
        self._history = []
        return summary

__all__ = ["CounterfactualCanvasLogger"]
