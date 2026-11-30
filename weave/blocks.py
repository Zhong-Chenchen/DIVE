"""Block (sub-tile) partitioning and granularity materialisation.

Tensor convention
-----------------
Visual tokens are a row-major grid ``[H, W, D]`` (LLaVA/CLIP flattening order),
represented in the language-model sequence as ``[H * W, D]``.  A grid is cut
into rectangular blocks of ``block_size`` rows/columns (``block_size_w`` can
differ).  The last block in a row/column is clipped when ``H`` or ``W`` is not
divisible by the block size; partial blocks are still dense rectangles.

Granularity levels (ascending coarseness)
-----------------------------------------
``FINE``    : keep every token of the block.
``MEDIUM``  : 2:1 pooling per spatial axis (2x2 cells -> 1 token, 4x fewer).
``COARSE``  : one token per block, the mean of the block ("mean" mode), or
              4:1 pooling per axis ("pool" mode, 16x fewer).

The materialised sequence is always sorted by the original flat index of each
output token (the top-left anchor of its pooling group).  This keeps the
"retained token sequence + original index order" invariant required to splice
the result back into the language-model sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import torch

FINE = 0
MEDIUM = 1
COARSE = 2
NUM_LEVELS = 3
LEVEL_NAMES = ("fine", "medium", "coarse")
LEVEL_TO_INDEX = {name: idx for idx, name in enumerate(LEVEL_NAMES)}

MEDIUM_POOL = 2
COARSE_POOL = 4

_COARSE_MODES = ("mean", "pool")


def level_name(level: int) -> str:
    """Return the human-readable name of a granularity level."""
    level = int(level)
    if 0 <= level < NUM_LEVELS:
        return LEVEL_NAMES[level]
    return "level{}".format(level)


def parse_levels(spec: Union[None, str, int, Iterable[Union[int, str]]]) -> Tuple[int, ...]:
    """Parse a granularity-level specification into sorted level indices.

    Accepted forms: ``None`` (all levels), ``"fine,medium,coarse"``,
    ``"0,1,2"``, ``"coarse"``, an int, or any iterable of names/indices.
    """
    if spec is None:
        return (FINE, MEDIUM, COARSE)

    raw: List[Union[int, str]] = []
    if isinstance(spec, int):
        raw = [spec]
    elif isinstance(spec, str):
        for chunk in spec.replace(";", ",").replace(" ", ",").split(","):
            if chunk:
                raw.append(chunk)
    else:
        raw = list(spec)

    levels = set()
    for item in raw:
        if isinstance(item, str):
            key = item.strip().lower()
            if not key:
                continue
            if key in LEVEL_TO_INDEX:
                levels.add(LEVEL_TO_INDEX[key])
                continue
            try:
                item = int(key)
            except ValueError:
                raise ValueError(
                    "Unknown granularity level {!r}; expected one of {} or 0/1/2".format(
                        item, ", ".join(LEVEL_NAMES)
                    )
                )
        item = int(item)
        if item < 0 or item >= NUM_LEVELS:
            raise ValueError("Granularity level {} out of range [0, {}]".format(item, NUM_LEVELS - 1))
        levels.add(item)

    if not levels:
        raise ValueError("Empty granularity level specification")
    return tuple(sorted(levels))


def _normalize_coarse_mode(coarse_mode: str) -> str:
    mode = str(coarse_mode).lower()
    if mode not in _COARSE_MODES:
        raise ValueError(
            "coarse_mode must be one of {}, got {!r}".format(_COARSE_MODES, coarse_mode)
        )
    return mode


def infer_grid(
    num_tokens: int,
    grid_h: Optional[int] = None,
    grid_w: Optional[int] = None,
) -> Tuple[int, int]:
    """Infer the ``(H, W)`` grid of ``num_tokens`` visual tokens.

    Both, one, or neither of ``grid_h`` / ``grid_w`` may be supplied.  With
    neither, a perfect square is assumed; otherwise the grid is ``(1, N)``
    (the non-square fallback used by the existing DIVE selector).
    """
    n = int(num_tokens)
    if n <= 0:
        raise ValueError("num_tokens must be positive, got {}".format(num_tokens))

    h = None if grid_h in (None, 0) else int(grid_h)
    w = None if grid_w in (None, 0) else int(grid_w)

    if h is not None and w is not None:
        if h <= 0 or w <= 0 or h * w != n:
            raise ValueError(
                "grid {}x{} does not match num_tokens={}".format(h, w, n)
            )
        return h, w
    if h is not None:
        if h <= 0 or n % h != 0:
            raise ValueError("num_tokens={} is not divisible by grid_h={}".format(n, h))
        return h, n // h
    if w is not None:
        if w <= 0 or n % w != 0:
            raise ValueError("num_tokens={} is not divisible by grid_w={}".format(n, w))
        return n // w, w

    side = math.isqrt(n)
    if side * side == n:
        return side, side
    return 1, n


@dataclass(frozen=True)
class Block:
    """A rectangular block of the visual-token grid (row-major order)."""

    index: int
    row: int
    col: int
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    grid_h: int
    grid_w: int

    @property
    def height(self) -> int:
        return self.row_end - self.row_start

    @property
    def width(self) -> int:
        return self.col_end - self.col_start

    @property
    def area(self) -> int:
        return self.height * self.width

    def flat_indices(self) -> torch.Tensor:
        """Original flat indices of this block, row-major (CPU tensor)."""
        rows = torch.arange(self.row_start, self.row_end, dtype=torch.long)
        cols = torch.arange(self.col_start, self.col_end, dtype=torch.long)
        return (rows.unsqueeze(1) * self.grid_w + cols.unsqueeze(0)).reshape(-1)

    def token_counts(self, coarse_mode: str = "mean") -> Tuple[int, int, int]:
        """Number of output tokens at ``(fine, medium, coarse)`` granularity."""
        mode = _normalize_coarse_mode(coarse_mode)
        h, w = self.height, self.width
        fine = h * w
        medium = int(math.ceil(h / MEDIUM_POOL)) * int(math.ceil(w / MEDIUM_POOL))
        if mode == "mean":
            coarse = 1
        else:
            coarse = int(math.ceil(h / COARSE_POOL)) * int(math.ceil(w / COARSE_POOL))
        return fine, medium, coarse

    def absolute_anchor(self, grid_w: Optional[int] = None) -> int:
        width = self.grid_w if grid_w is None else int(grid_w)
        return self.row_start * width + self.col_start


def plan_blocks(
    grid_h: int,
    grid_w: int,
    block_size: int,
    block_size_w: Optional[int] = None,
) -> List[Block]:
    """Partition an ``H x W`` grid into row-major rectangular blocks.

    ``H`` or ``W`` not divisible by ``block_size`` is handled by clipping the
    last block(s); no padding is inserted and every grid cell belongs to
    exactly one block.
    """
    grid_h = int(grid_h)
    grid_w = int(grid_w)
    block_h = int(block_size)
    block_w = int(block_size if block_size_w is None else block_size_w)

    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("grid dimensions must be positive, got {}x{}".format(grid_h, grid_w))
    if block_h <= 0 or block_w <= 0:
        raise ValueError("block size must be positive, got {}x{}".format(block_h, block_w))

    blocks: List[Block] = []
    index = 0
    for row in range(0, grid_h, block_h):
        for col in range(0, grid_w, block_w):
            blocks.append(
                Block(
                    index=index,
                    row=row // block_h,
                    col=col // block_w,
                    row_start=row,
                    row_end=min(row + block_h, grid_h),
                    col_start=col,
                    col_end=min(col + block_w, grid_w),
                    grid_h=grid_h,
                    grid_w=grid_w,
                )
            )
            index += 1
    return blocks


def block_token_counts(
    blocks: Sequence[Block],
    coarse_mode: str = "mean",
) -> torch.Tensor:
    """Stack per-block ``(fine, medium, coarse)`` token counts -> ``[B, 3]``."""
    rows = [block.token_counts(coarse_mode=coarse_mode) for block in blocks]
    return torch.tensor(rows, dtype=torch.long)


def _empty_tokens(features: torch.Tensor) -> torch.Tensor:
    return features.new_empty((0, features.shape[-1]))


def _pool_block(
    block_features: torch.Tensor,
    block: Block,
    factor: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool a block by ``factor`` cells per axis.

    Returns padded tokens, flat anchor indices and source sizes.
    """
    h, w, dim = block_features.shape
    tokens: List[torch.Tensor] = []
    anchors: List[int] = []
    sizes: List[int] = []
    for r0 in range(0, h, factor):
        r1 = min(r0 + factor, h)
        for c0 in range(0, w, factor):
            c1 = min(c0 + factor, w)
            group = block_features[r0:r1, c0:c1].reshape(-1, dim)
            tokens.append(group.mean(dim=0))
            anchors.append(
                (block.row_start + r0) * block.grid_w + (block.col_start + c0)
            )
            sizes.append(int(group.shape[0]))
    return torch.stack(tokens, dim=0), torch.tensor(anchors, dtype=torch.long), torch.tensor(sizes, dtype=torch.long)


@dataclass
class WeaveOutput:
    """Materialised visual-token sequence at per-block granularities.

    Attributes
    ----------
    tokens        : ``[N, D]`` retained/pooled tokens, sorted by anchor.
    anchor_indices: ``[N]`` original flat index each output token anchors to
                    (top-left cell of its pooling group / block).
    source_sizes  : ``[N]`` how many original tokens each output token covers.
    levels        : ``[B]`` granularity level per block.
    active        : ``[B]`` bool, False for blocks dropped by the budget
                    fallback (only possible when the budget is below the
                    all-coarse total).
    """

    tokens: torch.Tensor
    anchor_indices: torch.Tensor
    source_sizes: torch.Tensor
    levels: torch.Tensor
    active: torch.Tensor
    grid_h: int
    grid_w: int
    block_size: int
    block_size_w: int
    coarse_mode: str

    @property
    def num_tokens(self) -> int:
        return int(self.tokens.shape[0])

    def absolute_anchors(self, image_token_start: int) -> torch.Tensor:
        """Anchors in the language-model sequence coordinate system."""
        return self.anchor_indices + int(image_token_start)

    def level_histogram(self) -> dict:
        """Count of blocks at each granularity (dropped blocks excluded)."""
        hist = {"fine": 0, "medium": 0, "coarse": 0}
        for level, active in zip(self.levels.tolist(), self.active.tolist()):
            if active:
                hist[level_name(level)] = hist.get(level_name(level), 0) + 1
        return hist

    def to_dense(
        self,
        original_num_tokens: Optional[int] = None,
        fill: float = float("nan"),
    ) -> torch.Tensor:
        """Scatter tokens back onto the original grid (row-major).

        Dropped positions are filled with ``fill``.  A fine-only output is an
        exact round-trip of the source features at the retained indices.
        """
        n = int(original_num_tokens if original_num_tokens is not None else self.grid_h * self.grid_w)
        if not self.tokens.is_floating_point():
            dense = self.tokens.new_zeros((n, self.tokens.shape[-1]))
        else:
            dense = self.tokens.new_full((n, self.tokens.shape[-1]), float(fill))
        if self.num_tokens:
            dense[self.anchor_indices] = self.tokens.to(dense.dtype)
        return dense


def materialize_blocks(
    features: torch.Tensor,
    blocks: Sequence[Block],
    levels: Sequence[int],
    active: Optional[Sequence[bool]] = None,
    coarse_mode: str = "mean",
) -> WeaveOutput:
    """Build the woven visual-token sequence from per-block levels.

    ``features`` is ``[H * W, D]`` in row-major grid order.  ``levels`` and
    ``active`` are per-block (length ``len(blocks)``).
    """
    if features.dim() != 2:
        raise ValueError(
            "features must be [H*W, D], got shape {}".format(tuple(features.shape))
        )
    if not blocks:
        raise ValueError("blocks must not be empty")
    grid_h = blocks[0].grid_h
    grid_w = blocks[0].grid_w
    expected = grid_h * grid_w
    if int(features.shape[0]) != expected:
        raise ValueError(
            "features has {} tokens but the block grid implies {}".format(
                features.shape[0], expected
            )
        )

    levels_t = torch.as_tensor(levels, dtype=torch.long).flatten()
    if levels_t.numel() != len(blocks):
        raise ValueError(
            "levels has {} entries but there are {} blocks".format(
                levels_t.numel(), len(blocks)
            )
        )
    if active is None:
        active_t = torch.ones(len(blocks), dtype=torch.bool)
    else:
        active_t = torch.as_tensor(active, dtype=torch.bool).flatten()
        if active_t.numel() != len(blocks):
            raise ValueError(
                "active has {} entries but there are {} blocks".format(
                    active_t.numel(), len(blocks)
                )
            )

    mode = _normalize_coarse_mode(coarse_mode)
    grid = features.reshape(grid_h, grid_w, features.shape[-1])

    tokens: List[torch.Tensor] = []
    anchors: List[int] = []
    sizes: List[int] = []

    for block, level, is_active in zip(blocks, levels_t.tolist(), active_t.tolist()):
        if not is_active:
            continue
        if level not in (FINE, MEDIUM, COARSE):
            raise ValueError("invalid granularity level {}".format(level))
        block_features = grid[
            block.row_start:block.row_end, block.col_start:block.col_end, :
        ]
        h, w, dim = block_features.shape

        if level == FINE:
            block_tokens = block_features.reshape(h * w, dim)
            rows = torch.arange(block.row_start, block.row_end, dtype=torch.long)
            cols = torch.arange(block.col_start, block.col_end, dtype=torch.long)
            block_anchors = (
                rows.unsqueeze(1) * grid_w + cols.unsqueeze(0)
            ).reshape(-1)
            block_sizes = torch.ones(h * w, dtype=torch.long)
        elif level == MEDIUM:
            block_tokens, block_anchors, block_sizes = _pool_block(
                block_features, block, MEDIUM_POOL
            )
        else:  # COARSE
            if mode == "mean" or (h <= COARSE_POOL and w <= COARSE_POOL):
                block_tokens = block_features.reshape(h * w, dim).mean(dim=0, keepdim=True)
                block_anchors = torch.tensor(
                    [block.absolute_anchor()], dtype=torch.long
                )
                block_sizes = torch.tensor([h * w], dtype=torch.long)
            else:
                block_tokens, block_anchors, block_sizes = _pool_block(
                    block_features, block, COARSE_POOL
                )

        tokens.append(block_tokens.to(features.dtype))
        anchors.append(block_anchors)
        sizes.append(block_sizes)

    if tokens:
        cat_tokens = torch.cat(tokens, dim=0)
        cat_anchors = torch.cat(anchors, dim=0)
        cat_sizes = torch.cat(sizes, dim=0)
        order = torch.argsort(cat_anchors, stable=True)
        cat_tokens = cat_tokens[order.to(cat_tokens.device)]
        cat_anchors = cat_anchors[order].to(device=features.device)
        cat_sizes = cat_sizes[order]
    else:
        cat_tokens = _empty_tokens(features)
        cat_anchors = torch.empty(0, dtype=torch.long, device=features.device)
        cat_sizes = torch.empty(0, dtype=torch.long, device=features.device)

    return WeaveOutput(
        tokens=cat_tokens,
        anchor_indices=cat_anchors,
        source_sizes=cat_sizes,
        levels=levels_t,
        active=active_t,
        grid_h=grid_h,
        grid_w=grid_w,
        block_size=blocks[0].height,
        block_size_w=blocks[0].width,
        coarse_mode=mode,
    )


def weave_grid(
    features: torch.Tensor,
    grid_h: int,
    grid_w: int,
    block_size: int,
    levels: Sequence[int],
    active: Optional[Sequence[bool]] = None,
    block_size_w: Optional[int] = None,
    coarse_mode: str = "mean",
) -> WeaveOutput:
    """Convenience wrapper: plan blocks then materialise the woven sequence."""
    blocks = plan_blocks(grid_h, grid_w, block_size, block_size_w)
    output = materialize_blocks(
        features, blocks, levels, active=active, coarse_mode=coarse_mode
    )
    output.block_size = int(block_size)
    output.block_size_w = int(block_size if block_size_w is None else block_size_w)
    return output
