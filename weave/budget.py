"""Greedy block-granularity allocation under a total visual-token budget K.

The allocator starts from the coarsest allowed granularity for every block and
performs incremental upgrades.  Each candidate upgrade is ranked by

    density_gain / extra_token
    density_gain = density * (n_next ** alpha - n_cur ** alpha)

with ``alpha = 0.5`` by default (diminishing returns, so a cheap upgrade of a
medium-density block can beat an expensive upgrade of a high-density block).
Upgrades that do not fit the remaining budget are skipped; because the priority
order is fixed and affordability is monotone in K, the total kept-token count
is non-decreasing in K.

Fallbacks
---------
* ``K`` below the all-coarse total: the coarsest representation is one mean
  token per block, so the highest-density ``K`` blocks are kept and the rest
  are dropped (``truncated=True``, total ``min(K, B)``).  This is the only path
  that produces inactive blocks.
* ``K`` above the all-fine total: every block becomes fine and the leftover
  budget is reported in ``unused_budget``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from .blocks import FINE, LEVEL_NAMES, NUM_LEVELS, level_name, parse_levels


@dataclass
class BudgetResult:
    """Result of a block-granularity budget allocation."""

    levels: torch.Tensor  # [B] int64, per-block granularity level
    active: torch.Tensor  # [B] bool, False only in the sub-coarse fallback
    token_counts: torch.Tensor  # [B] int64, kept tokens per block
    total_tokens: int
    budget: int
    coarse_total: int
    fine_total: int
    unused_budget: int
    truncated: bool
    feasible: bool
    steps: int
    levels_allowed: Tuple[int, ...]
    alpha: float
    coarse_mode_override: Optional[str] = None

    @property
    def compression_ratio(self) -> float:
        if self.fine_total <= 0:
            return 0.0
        return 1.0 - float(self.total_tokens) / float(self.fine_total)

    def histogram(self) -> Dict[str, int]:
        return level_histogram(self.levels, self.active)

    def summary(self) -> dict:
        return {
            "total_tokens": self.total_tokens,
            "budget": self.budget,
            "coarse_total": self.coarse_total,
            "fine_total": self.fine_total,
            "unused_budget": self.unused_budget,
            "truncated": self.truncated,
            "feasible": self.feasible,
            "compression_ratio": self.compression_ratio,
            "levels": self.histogram(),
            "allowed_levels": [level_name(l) for l in self.levels_allowed],
            "alpha": self.alpha,
            "steps": self.steps,
        }


def level_histogram(
    levels: Union[Sequence[int], torch.Tensor],
    active: Optional[Union[Sequence[bool], torch.Tensor]] = None,
) -> Dict[str, int]:
    """Count blocks per granularity, optionally excluding inactive blocks."""
    levels_list = [int(x) for x in torch.as_tensor(levels).flatten().tolist()]
    if active is None:
        active_list = [True] * len(levels_list)
    else:
        active_list = [bool(x) for x in torch.as_tensor(active).flatten().tolist()]
    hist = {name: 0 for name in LEVEL_NAMES}
    for level, is_active in zip(levels_list, active_list):
        if is_active:
            name = level_name(level)
            hist[name] = hist.get(name, 0) + 1
    return hist


def _as_counts(block_counts: Union[torch.Tensor, Sequence[Sequence[int]]]) -> torch.Tensor:
    counts = torch.as_tensor(block_counts, dtype=torch.long)
    if counts.dim() != 2 or counts.shape[1] != NUM_LEVELS:
        raise ValueError(
            "block_counts must be [B, {}], got shape {}".format(
                NUM_LEVELS, tuple(counts.shape)
            )
        )
    if counts.numel() == 0:
        raise ValueError("block_counts must not be empty")
    if bool((counts < 0).any()):
        raise ValueError("block_counts must be non-negative")
    for level in range(NUM_LEVELS - 1):
        if bool((counts[:, level] < counts[:, level + 1]).any()):
            raise ValueError(
                "block_counts must be non-increasing from fine to coarse"
            )
    return counts.cpu()


def _as_scores(density: Union[torch.Tensor, Sequence[float]]) -> torch.Tensor:
    scores = torch.as_tensor(density, dtype=torch.float32).flatten().cpu()
    if scores.numel() == 0:
        raise ValueError("density must not be empty")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("density contains NaN/Inf")
    return scores.clamp(0.0, 1.0)


def allocate_granularity(
    density: Union[torch.Tensor, Sequence[float]],
    block_counts: Union[torch.Tensor, Sequence[Sequence[int]]],
    budget: int,
    levels: Union[None, str, int, Sequence[int]] = None,
    alpha: float = 0.5,
) -> BudgetResult:
    """Allocate a granularity level to every block under total budget ``K``.

    Parameters
    ----------
    density      : ``[B]`` block density in ``[0, 1]``.
    block_counts : ``[B, 3]`` token counts at fine/medium/coarse granularity.
    budget       : total visual-token budget ``K``.
    levels       : allowed granularities (default: all three).
    alpha        : diminishing-returns exponent for the upgrade utility.
    """
    scores = _as_scores(density)
    counts = _as_counts(block_counts)
    if int(scores.numel()) != int(counts.shape[0]):
        raise ValueError(
            "density has {} entries but block_counts has {} blocks".format(
                scores.numel(), counts.shape[0]
            )
        )
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    alpha = float(alpha)
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    allowed = parse_levels(levels)
    coarse_level = max(allowed)

    num_blocks = int(counts.shape[0])
    coarse_total = int(counts[:, coarse_level].sum().item())
    fine_total = int(counts[:, FINE].sum().item())

    if budget <= 0:
        levels_t = torch.full((num_blocks,), coarse_level, dtype=torch.long)
        active = torch.zeros(num_blocks, dtype=torch.bool)
        block_kept = torch.zeros(num_blocks, dtype=torch.long)
        return BudgetResult(
            levels=levels_t,
            active=active,
            token_counts=block_kept,
            total_tokens=0,
            budget=budget,
            coarse_total=coarse_total,
            fine_total=fine_total,
            unused_budget=0,
            truncated=coarse_total > 0,
            feasible=True,
            steps=0,
            levels_allowed=allowed,
            alpha=alpha,
            coarse_mode_override="mean",
        )

    # ---- Sub-coarse fallback: keep one mean token for the top-K blocks ----
    if coarse_total > budget:
        order = torch.argsort(scores, descending=True, stable=True)
        keep = order[: min(budget, num_blocks)]
        active = torch.zeros(num_blocks, dtype=torch.bool)
        active[keep] = True
        levels_t = torch.full((num_blocks,), coarse_level, dtype=torch.long)
        block_kept = torch.zeros(num_blocks, dtype=torch.long)
        block_kept[keep] = 1
        total = int(block_kept.sum().item())
        return BudgetResult(
            levels=levels_t,
            active=active,
            token_counts=block_kept,
            total_tokens=total,
            budget=budget,
            coarse_total=coarse_total,
            fine_total=fine_total,
            unused_budget=budget - total,
            truncated=True,
            feasible=total <= budget,
            steps=0,
            levels_allowed=allowed,
            alpha=alpha,
            coarse_mode_override="mean",
        )

    # ---- Greedy upgrades, one block/level at a time ----
    levels_t = torch.full((num_blocks,), coarse_level, dtype=torch.long)
    remaining = budget - coarse_total
    positions = [len(allowed) - 1] * num_blocks

    def _priority(block: int, pos: int) -> Tuple[float, int]:
        if pos <= 0:
            return float("-inf"), 0
        cur_level = allowed[pos]
        next_level = allowed[pos - 1]  # one step finer
        cost = int(counts[block, next_level].item() - counts[block, cur_level].item())
        if cost <= 0:
            return float("inf"), 0
        cur_val = float(scores[block].item()) * float(counts[block, cur_level].item()) ** alpha
        next_val = float(scores[block].item()) * float(counts[block, next_level].item()) ** alpha
        gain = max(0.0, next_val - cur_val)
        return gain / float(cost), cost

    heap = []
    for block in range(num_blocks):
        priority, cost = _priority(block, positions[block])
        if positions[block] > 0:
            heapq.heappush(heap, (-priority, cost, block, positions[block]))

    steps = 0
    while heap:
        neg_priority, _cost_hint, block, pos = heapq.heappop(heap)
        if positions[block] != pos or pos <= 0:
            continue
        cur_level = allowed[pos]
        next_level = allowed[pos - 1]
        cost = int(counts[block, next_level].item() - counts[block, cur_level].item())
        if cost > remaining:
            continue
        levels_t[block] = next_level
        remaining -= cost
        positions[block] = pos - 1
        steps += 1
        if positions[block] > 0:
            priority, _ = _priority(block, positions[block])
            heapq.heappush(heap, (-priority, 0, block, positions[block]))

    block_kept = counts[torch.arange(num_blocks), levels_t]
    total = int(block_kept.sum().item())
    return BudgetResult(
        levels=levels_t,
        active=torch.ones(num_blocks, dtype=torch.bool),
        token_counts=block_kept,
        total_tokens=total,
        budget=budget,
        coarse_total=coarse_total,
        fine_total=fine_total,
        unused_budget=budget - total,
        truncated=False,
        feasible=total <= budget,
        steps=steps,
        levels_allowed=allowed,
        alpha=alpha,
        coarse_mode_override=None,
    )
