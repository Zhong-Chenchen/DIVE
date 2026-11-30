"""Training-free block-level information-density scores.

Two metrics are available and switchable:

* ``dispersion`` -- feature spread inside a block, either the per-dimension
  variance (default) or the mean pairwise cosine distance.
* ``highfreq``   -- high-frequency / edge response: the mean amplitude of the
  differences between horizontally and vertically adjacent tokens in a block.

Scores are returned normalised to ``[0, 1]`` (min-max over blocks by default).
Degenerate inputs (single-token blocks, all-zero features, a single block)
produce zeros instead of NaNs, and the budget allocator treats zero density as
a valid (lowest-priority) signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .blocks import Block, plan_blocks

_EPS = 1e-8
_METRICS = ("dispersion", "highfreq")
_DISPERSION_MODES = ("variance", "cosine")
_NORMALIZATIONS = ("minmax", "rank", "none")


@dataclass
class BlockDensity:
    """Per-block density scores.

    Attributes
    ----------
    scores          : ``[B]`` float tensor in ``[0, 1]``.
    raw             : ``[B]`` un-normalised metric values.
    metric          : metric name.
    dispersion_mode : sub-mode for the dispersion metric (unused for highfreq).
    """

    scores: torch.Tensor
    raw: torch.Tensor
    metric: str
    dispersion_mode: str

    def ranking(self) -> torch.Tensor:
        """Block indices from highest to lowest density (stable)."""
        return torch.argsort(self.scores, descending=True, stable=True)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "dispersion_mode": self.dispersion_mode,
            "min": float(self.scores.min().item()) if self.scores.numel() else 0.0,
            "max": float(self.scores.max().item()) if self.scores.numel() else 0.0,
            "mean": float(self.scores.mean().item()) if self.scores.numel() else 0.0,
        }


def _check_features(features: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    if features.dim() != 2:
        raise ValueError(
            "features must be [H*W, D], got shape {}".format(tuple(features.shape))
        )
    expected = int(grid_h) * int(grid_w)
    if int(features.shape[0]) != expected:
        raise ValueError(
            "features has {} tokens but grid {}x{} implies {}".format(
                features.shape[0], grid_h, grid_w, expected
            )
        )
    return features.reshape(int(grid_h), int(grid_w), features.shape[-1])


def _block_flat(block: Block, grid: torch.Tensor) -> torch.Tensor:
    """Block features as ``[n, D]`` (row-major inside the block)."""
    return grid[block.row_start:block.row_end, block.col_start:block.col_end, :].reshape(
        -1, grid.shape[-1]
    )


def _dispersion_score(x: torch.Tensor, mode: str) -> torch.Tensor:
    n = int(x.shape[0])
    if n <= 1:
        return x.new_zeros(())
    if float(x.abs().max().item()) <= _EPS:
        return x.new_zeros(())
    if mode == "variance":
        return x.var(dim=0, unbiased=False).mean()
    if mode == "cosine":
        unit = F.normalize(x, dim=-1, eps=_EPS)
        sim = unit @ unit.t()
        off_diag = (sim.sum() - sim.diagonal().sum()) / float(n * (n - 1))
        return (1.0 - off_diag).clamp_min(0.0)
    raise ValueError(
        "dispersion_mode must be one of {}, got {!r}".format(_DISPERSION_MODES, mode)
    )


def _highfreq_score(block: Block, grid: torch.Tensor, aggregate: str) -> torch.Tensor:
    x = _block_flat(block, grid)
    h, w = block.height, block.width
    if h * w <= 1:
        return x.new_zeros(())
    if float(x.abs().max().item()) <= _EPS:
        return x.new_zeros(())
    views = grid[block.row_start:block.row_end, block.col_start:block.col_end, :]
    total = views.new_zeros(())
    count = 0
    if w > 1:
        total = total + (views[:, 1:, :] - views[:, :-1, :]).norm(dim=-1).sum()
        count += h * (w - 1)
    if h > 1:
        total = total + (views[1:, :, :] - views[:-1, :, :]).norm(dim=-1).sum()
        count += (h - 1) * w
    if count == 0:
        return total
    if aggregate == "sum":
        return total
    return total / float(count)


def _normalize(raw: torch.Tensor, mode: str) -> torch.Tensor:
    if raw.numel() == 0:
        return raw
    if mode == "none":
        return raw.clamp(0.0, 1.0)
    if mode == "rank":
        order = torch.argsort(raw, descending=True, stable=True)
        ranks = torch.empty_like(raw)
        ranks[order] = torch.arange(raw.numel(), dtype=raw.dtype, device=raw.device)
        if raw.numel() == 1:
            return torch.zeros_like(raw)
        return ranks / float(raw.numel() - 1)
    # minmax
    lo = raw.min()
    hi = raw.max()
    if float((hi - lo).abs().item()) <= _EPS:
        return torch.zeros_like(raw)
    return ((raw - lo) / (hi - lo + _EPS)).clamp(0.0, 1.0)


def block_density(
    features: torch.Tensor,
    grid_h: int,
    grid_w: int,
    block_size: int,
    metric: str = "dispersion",
    dispersion_mode: str = "variance",
    block_size_w: Optional[int] = None,
    normalize: str = "minmax",
    aggregate: str = "mean",
) -> BlockDensity:
    """Compute normalised ``[0, 1]`` per-block information density.

    Parameters
    ----------
    features        : ``[H*W, D]`` visual tokens in row-major grid order.
    grid_h, grid_w  : visual-token grid shape.
    block_size      : block height (also width unless ``block_size_w`` given).
    metric          : ``"dispersion"`` or ``"highfreq"``.
    dispersion_mode : ``"variance"`` or ``"cosine"`` (dispersion only).
    normalize       : ``"minmax"`` (default), ``"rank"`` or ``"none"``.
    aggregate       : ``"mean"`` or ``"sum"`` edge amplitude for highfreq.
    """
    metric = str(metric).lower()
    if metric not in _METRICS:
        raise ValueError("metric must be one of {}, got {!r}".format(_METRICS, metric))
    dispersion_mode = str(dispersion_mode).lower()
    if dispersion_mode not in _DISPERSION_MODES:
        raise ValueError(
            "dispersion_mode must be one of {}, got {!r}".format(
                _DISPERSION_MODES, dispersion_mode
            )
        )
    normalize = str(normalize).lower()
    if normalize not in _NORMALIZATIONS:
        raise ValueError(
            "normalize must be one of {}, got {!r}".format(_NORMALIZATIONS, normalize)
        )
    aggregate = str(aggregate).lower()
    if aggregate not in ("mean", "sum"):
        raise ValueError("aggregate must be 'mean' or 'sum', got {!r}".format(aggregate))

    grid = _check_features(features, grid_h, grid_w)
    blocks = plan_blocks(grid_h, grid_w, block_size, block_size_w)

    values = []
    for block in blocks:
        if metric == "dispersion":
            values.append(_dispersion_score(_block_flat(block, grid), dispersion_mode))
        else:
            values.append(_highfreq_score(block, grid, aggregate))

    raw = torch.stack([v.to(dtype=torch.float32) for v in values])
    scores = _normalize(raw, normalize)
    return BlockDensity(
        scores=scores,
        raw=raw,
        metric=metric,
        dispersion_mode=dispersion_mode,
    )
