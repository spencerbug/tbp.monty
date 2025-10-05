# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Grid-module based phase representation for single-column SDR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .counters import block_slices, topk_block


@dataclass
class ModuleLayout:
    module_sizes: Sequence[int]
    k_per_module: Sequence[int] | int


class PhaseToWorldMapper:
    """Lightweight mapper from phase cell indices to allocentric coordinates."""

    def __init__(self, orientations: Sequence[float]):
        self._orientations = tuple(float(o) for o in orientations)

    def coords(self, module_index: int, cell_index: int, module_size: int) -> np.ndarray:
        phase_fraction = (cell_index + 0.5) / float(module_size)
        theta = math.radians(self._orientations[module_index])
        # Project onto the unit circle for visualization.
        x = math.cos(2 * math.pi * phase_fraction)
        y = math.sin(2 * math.pi * phase_fraction)
        return np.array([x, y, theta], dtype=np.float32)


class PhaseGridSDR:
    """Maintains grid-module phases, path integration, and k-WTA."""

    def __init__(
        self,
        module_sizes: Sequence[int],
        k_per_module: Sequence[int] | int,
        dt: float,
        orientations: Sequence[float],
        scales: Sequence[float],
    ) -> None:
        if len(module_sizes) != len(orientations) or len(module_sizes) != len(scales):
            raise ValueError("module_sizes, orientations, and scales must align")
        self.module_sizes = tuple(int(s) for s in module_sizes)
        self.total_cells = int(sum(self.module_sizes))
        self.module_slices = block_slices(self.module_sizes)
        self._k_per_module = k_per_module
        self.dt = float(dt)
        self._orientations = np.asarray(orientations, dtype=np.float32)
        self._scales = np.asarray(scales, dtype=np.float32)
        self._rotation_mats = self._build_rotation_mats(self._orientations)
        self._phases = np.zeros((len(self.module_sizes), 2), dtype=np.float32)
        self._mapper = PhaseToWorldMapper(self._orientations)
        self._module_positions = [
            np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
            for size in self.module_sizes
        ]

    @staticmethod
    def _build_rotation_mats(orientations: Iterable[float]) -> List[np.ndarray]:
        mats: List[np.ndarray] = []
        for angle_deg in orientations:
            angle = math.radians(float(angle_deg))
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            mats.append(np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32))
        return mats

    @property
    def mapper(self) -> PhaseToWorldMapper:
        return self._mapper

    @property
    def k_per_module(self) -> Sequence[int] | int:
        return self._k_per_module

    def reset(self) -> None:
        self._phases.fill(0.0)

    def update_with_velocity(self, velocity: Sequence[float], dt: float | None = None) -> None:
        dt = float(self.dt if dt is None else dt)
        vel = np.asarray(velocity, dtype=np.float32)
        if vel.size != 2:
            raise ValueError("Velocity must be a 2-D vector")
        for idx, (rot, scale) in enumerate(zip(self._rotation_mats, self._scales)):
            rotated = rot @ vel
            self._phases[idx] = (self._phases[idx] + scale * rotated * dt) % 1.0

    def _module_logits(self, module_index: int, phase_center: float) -> np.ndarray:
        positions = self._module_positions[module_index]
        # Circular distance on unit interval.
        delta = np.abs(((positions - phase_center + 0.5) % 1.0) - 0.5)
        logits = 1.0 - (delta / delta.max(initial=1.0 + 1e-6))
        return logits.astype(np.float32)

    def current_logits(self) -> np.ndarray:
        logits = np.zeros(self.total_cells, dtype=np.float32)
        for m, slc in enumerate(self.module_slices):
            phase_center = self._phases[m, 0]
            logits[slc] = self._module_logits(m, phase_center)
        return logits

    def current_sdr(self) -> np.ndarray:
        logits = self.current_logits()
        return topk_block(logits, self.module_slices, self._k_per_module)

    def roll_logits(self, logits: np.ndarray, action: Sequence[float]) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float32)
        if logits.size != self.total_cells:
            raise ValueError("Logit vector size mismatch")
        action_vec = np.asarray(action, dtype=np.float32)
        result = np.zeros_like(logits)
        for m, slc in enumerate(self.module_slices):
            rotated = self._rotation_mats[m] @ action_vec
            shift = int(np.round(rotated[0] * self.module_sizes[m]))
            result[slc] = np.roll(logits[slc], shift)
        return result

    def module_index_and_offset(self, cell_index: int) -> Tuple[int, int]:
        for idx, slc in enumerate(self.module_slices):
            if slc.start <= cell_index < slc.stop:
                return idx, cell_index - slc.start
        raise IndexError("cell_index out of range")

    def coords(self, cell_index: int) -> np.ndarray:
        module_idx, offset = self.module_index_and_offset(cell_index)
        module_size = self.module_sizes[module_idx]
        return self._mapper.coords(module_idx, offset, module_size)
