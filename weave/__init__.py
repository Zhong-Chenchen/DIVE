"""Training-free block-level granularity weaving (prototype).

This package is self-contained: it never mutates the existing DIVE code paths
unless ``weave.hooks.install_*`` is called explicitly by an evaluation script.

Modules
-------
blocks  : grid -> blocks (sub-tiles) -> fine/medium/coarse token sequences.
density : training-free per-block information-density scores.
budget  : greedy token-budget allocation across block granularities.
hooks   : reuse of the repository DIVE prune insertion point and mask/position
          synchronisation, for LLaVA-style decoder models.
"""

from .blocks import (
    COARSE,
    FINE,
    LEVEL_NAMES,
    MEDIUM,
    Block,
    WeaveOutput,
    block_token_counts,
    infer_grid,
    level_name,
    materialize_blocks,
    parse_levels,
    plan_blocks,
    weave_grid,
)
from .budget import BudgetResult, allocate_granularity, level_histogram
from .density import BlockDensity, block_density

__all__ = [
    "COARSE",
    "FINE",
    "LEVEL_NAMES",
    "MEDIUM",
    "Block",
    "WeaveOutput",
    "block_token_counts",
    "infer_grid",
    "level_name",
    "materialize_blocks",
    "parse_levels",
    "plan_blocks",
    "weave_grid",
    "BudgetResult",
    "allocate_granularity",
    "level_histogram",
    "BlockDensity",
    "block_density",
]
