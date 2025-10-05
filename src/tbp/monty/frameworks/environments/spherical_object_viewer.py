"""Spherical object viewer environment (minimal, renderer-agnostic stub).

The camera orbits a centered object on a spherical shell with fixed (or slowly
adjustable) radius. We parameterize pose by (rho, phi, theta) with:
  - rho   : radial distance from object center.
  - phi   : azimuth   in [-π, π)  (wraps)
  - theta : elevation in [theta_min, theta_max] (clamped)

Each step applies a discrete action producing egomotion (Δphi, Δtheta, Δrho)
and returns synthetic RGB/Depth arrays (placeholder random data unless a user
provided render callback is supplied) plus an info dict containing egomotion
and current view parameters. This keeps the interface aligned with the SDR
single-column blueprint without introducing heavy rendering dependencies.

Intended usage: feed `info['egomotion'][:2]` (Δphi, Δtheta) into the
`TorusMotionAdapter` -> phase integration; derive features from rgb/depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from tbp.monty.frameworks.environments.embodied_environment import (
    EmbodiedEnvironment,
    ActionSpace,
)

ActionType = str


@dataclass
class SphericalViewerConfig:
    asset_root: str
    objects: Sequence[str]
    H: int = 128
    W: int = 128
    rho_bounds: Tuple[float, float] = (0.8, 1.2)
    theta_bounds: Tuple[float, float] = (-0.6, 0.6)
    dphi: float = 0.05
    dtheta: float = 0.03
    drho: float = 0.02
    seed: int = 0
    renderers: Tuple[str, ...] = ("rgb", "depth")
    # Optional user-supplied callable: (obj_name, rho, phi, theta, H, W, channels)-> dict[str,np.ndarray]
    render_fn: Optional[Callable[[str, float, float, float, int, int, Tuple[str, ...]], Dict[str, np.ndarray]]] = None


class SphericalObjectViewerEnv(EmbodiedEnvironment):
    """Camera orbit environment with lightweight synthetic rendering."""

    DEFAULT_ACTIONS: Tuple[ActionType, ...] = (
        "TURN_LEFT",
        "TURN_RIGHT",
        "TILT_UP",
        "TILT_DOWN",
        "ZOOM_IN",
        "ZOOM_OUT",
        "NOOP",
        "NEXT_OBJECT",
    )

    def __init__(self, config: Union[SphericalViewerConfig, Dict]):
        if isinstance(config, dict):  # convenience
            config = SphericalViewerConfig(**config)
        self.cfg = config
        self.asset_root = config.asset_root
        self.objects = list(config.objects)
        self.H, self.W = config.H, config.W
        (self.rho_min, self.rho_max) = config.rho_bounds
        (self.theta_min, self.theta_max) = config.theta_bounds
        self.dphi = config.dphi
        self.dtheta = config.dtheta
        self.drho = config.drho
        self.renderers = config.renderers
        self.render_fn = config.render_fn
        self.rng = np.random.default_rng(config.seed)
        self._init_view(first=True)
    
    @property
    def action_space(self) -> ActionSpace:  # type: ignore[override]
        return list(self.DEFAULT_ACTIONS)
    
    def reset(self, object_name: Optional[str] = None, seed: Optional[int] = None):  # type: ignore[override]
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.obj = object_name or self.rng.choice(self.objects)
        self._init_view()
        obs = self._obs()
        info = self._info(egomotion=(0.0, 0.0, 0.0))
        return obs, info
    
    def step(self, action: ActionType):  # type: ignore[override]
        dphi = dtheta = drho = 0.0
        if action == "TURN_LEFT":
            dphi = +self.dphi
        elif action == "TURN_RIGHT":
            dphi = -self.dphi
        elif action == "TILT_UP":
            dtheta = +self.dtheta
        elif action == "TILT_DOWN":
            dtheta = -self.dtheta
        elif action == "ZOOM_IN":
            drho = -self.drho
        elif action == "ZOOM_OUT":
            drho = +self.drho
        elif action == "NOOP":
            pass
        elif action == "NEXT_OBJECT":
            return self.reset()
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unknown action: {action}")

        prev_phi, prev_theta, prev_rho = self.phi, self.theta, self.rho
        # Update spherical params
        self.phi = (self.phi + dphi) % (2 * np.pi)
        self.theta = np.clip(self.theta + dtheta, self.theta_min, self.theta_max)
        self.rho = float(np.clip(self.rho + drho, self.rho_min, self.rho_max))

        obs = self._obs()
        egomotion = (self.phi - prev_phi, self.theta - prev_theta, self.rho - prev_rho)
        info = self._info(egomotion=egomotion)
        return obs, info

    # --- Core helpers --------------------------------------------------
    def _init_view(self, first: bool = False) -> None:
        self.obj = getattr(self, "obj", self.rng.choice(self.objects))
        self.rho = float(self.rng.uniform(self.rho_min, self.rho_max))
        self.phi = float(self.rng.uniform(-np.pi, np.pi))
        self.theta = float(self.rng.uniform(self.theta_min, self.theta_max))
        if first:
            self._step_counter = 0
        else:
            self._step_counter = 0

    def _info(self, egomotion: Tuple[float, float, float]) -> Dict[str, object]:
        return {
            "egomotion": egomotion,  # (Δphi, Δtheta, Δrho)
            "view_params": (self.rho, self.phi, self.theta),
            "object": self.obj,
            "step": self._step_counter,
        }

    def _obs(self) -> Dict[str, Dict[str, np.ndarray]]:
        # Placeholder synthetic rendering. Users can supply render_fn for real data.
        if self.render_fn is not None:
            rendered = self.render_fn(
                self.obj, self.rho, self.phi, self.theta, self.H, self.W, self.renderers
            )
        else:
            rendered = {}
            if "rgb" in self.renderers:
                # Simple deterministic pattern: object hash seeded stripes + noise
                base = (hash(self.obj) % 255) / 255.0
                xs = np.linspace(0, 1, self.W, dtype=np.float32)
                ys = np.linspace(0, 1, self.H, dtype=np.float32)
                grid_x, grid_y = np.meshgrid(xs, ys)
                rgb = np.stack(
                    [
                        (base + 0.3 * np.sin(4 * np.pi * grid_x + self.phi)) % 1.0,
                        (base + 0.3 * np.sin(4 * np.pi * grid_y + self.theta)) % 1.0,
                        (base + 0.3 * np.sin(4 * np.pi * (grid_x + grid_y))) % 1.0,
                    ],
                    axis=-1,
                ).astype(np.float32)
                rendered["rgb"] = rgb
            if "depth" in self.renderers:
                # Depth approximated by a smooth function of elevation & azimuth.
                depth = (
                    self.rho
                    + 0.05 * np.sin(self.phi + np.linspace(0, 2 * np.pi, self.W))
                    + 0.05 * np.sin(self.theta + np.linspace(0, np.pi, self.H))[:, None]
                )
                depth = depth.astype(np.float32)
                rendered["depth"] = depth
        self._step_counter += 1
        return {"agent_id_0": {"spherical_view": rendered}}

    # --- Unused abstract methods (not needed for minimal orbit env) ----
    def add_object(self, *args, **kwargs):  # type: ignore[override]
        raise NotImplementedError("Dynamic object addition not supported in minimal env")

    def get_state(self):  # type: ignore[override]
        return {
            "agent_id_0": {
                "rotation": np.array([0, 0, 0, 1], dtype=np.float32),
                "position": np.array([0, 0, 0], dtype=np.float32),
            }
        }

    def remove_all_objects(self):  # type: ignore[override]
        pass

    def close(self):  # type: ignore[override]
        pass

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"SphericalObjectViewerEnv(obj={self.obj}, rho={self.rho:.2f}, phi={self.phi:.2f}, "
            f"theta={self.theta:.2f}, HxW={self.H}x{self.W}, renderers={self.renderers})"
        )