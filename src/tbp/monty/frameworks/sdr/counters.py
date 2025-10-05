# Copyright 2025 Thousand Brains Project
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Utility counters, sparsity helpers, and entropy/peakiness metrics."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def topk_binary(values: np.ndarray, k: int) -> np.ndarray:
    """Return a binary mask with the top-k entries set to 1.

    Args:
        values: 1-D array of scores or logits.
        k: Number of winners to keep. If ``k`` is ``0`` the returned mask
            is all zeros.

    Returns:
        Binary NumPy array (float32) with ones at the indices of the largest ``k``
        items (ties are broken by value order via ``argpartition``).
    """

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("topk_binary expects a 1-D array")
    if k <= 0:
        return np.zeros_like(values, dtype=np.float32)
    k = min(k, values.size)
    # ``argpartition`` produces indices of the top-k elements in arbitrary order.
    idx = np.argpartition(-values, k - 1)[:k]
    mask = np.zeros_like(values, dtype=np.float32)
    mask[idx] = 1.0
    return mask


def _normalize_k_per_block(k_per_block: Sequence[int] | int, num_blocks: int) -> np.ndarray:
    if isinstance(k_per_block, int):
        return np.full(num_blocks, k_per_block, dtype=np.int64)
    arr = np.asarray(list(k_per_block), dtype=np.int64)
    if arr.size != num_blocks:
        raise ValueError("k_per_block sequence length must match number of blocks")
    return arr


def topk_block(values: np.ndarray, block_slices: Sequence[slice], k_per_block: Sequence[int] | int) -> np.ndarray:
    """Apply ``topk_binary`` independently across disjoint slices.

    Args:
        values: 1-D array containing concatenated blocks.
        block_slices: Iterable of slices that partition ``values``.
        k_per_block: Either a single integer applied to every block, or a sequence
            providing the budget for each block.

    Returns:
        Binary mask with the same shape as ``values`` and at most ``k`` active
        entries per block.
    """

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("topk_block expects a 1-D array")
    slices = list(block_slices)
    budgets = _normalize_k_per_block(k_per_block, len(slices))
    mask = np.zeros_like(values, dtype=np.float32)
    for k_budget, slc in zip(budgets, slices):
        if k_budget <= 0:
            continue
        block_values = values[slc]
        block_mask = topk_binary(block_values, k_budget)
        mask[slc.start : slc.start + block_mask.size] = block_mask
    return mask


def clip_logits(logits: np.ndarray, limit: float) -> np.ndarray:
    """Clip logits in-place-safe and return the clipped array."""

    logits = np.asarray(logits, dtype=np.float32)
    if not np.isfinite(limit):
        return logits
    return np.clip(logits, -limit, limit, out=logits.copy())


def entropy_from_logits(logits: np.ndarray) -> float:
    """Compute Shannon entropy of a logit vector using softmax normalisation."""

    logits = np.asarray(logits, dtype=np.float32)
    logits = logits - logits.max(initial=0.0)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum()
    probs = np.maximum(probs, 1e-12)  # Guard against log(0).
    return float(-np.sum(probs * np.log(probs)))


def peakiness(logits: np.ndarray) -> float:
    """Simple peakiness metric: max minus mean."""

    logits = np.asarray(logits, dtype=np.float32)
    return float(logits.max(initial=0.0) - logits.mean())


def row_prune_topk(matrix: np.ndarray, k: int) -> None:
    """Prune each row of ``matrix`` to keep only the top-k magnitudes in-place."""

    if k <= 0:
        matrix[...] = 0.0
        return
    k = min(k, matrix.shape[1])
    for row in range(matrix.shape[0]):
        row_values = matrix[row]
        if np.count_nonzero(row_values) <= k:
            continue
        idx = np.argpartition(np.abs(row_values), -k)[-k:]
        keep = np.zeros_like(row_values, dtype=bool)
        keep[idx] = True
        row_values[~keep] = 0.0


def block_slices(sizes: Iterable[int]) -> tuple[slice, ...]:
    """Return tuple of ``slice`` objects partitioning a vector of cumulative sizes."""

    slices = []
    start = 0
    for size in sizes:
        end = start + int(size)
        slices.append(slice(start, end))
        start = end
    return tuple(slices)
