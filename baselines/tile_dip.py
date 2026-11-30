"""Tile-level token-reduction baseline.

简化实现，仅用于内部对照；未从 VisionXLab/LRS-VQA 或任何外部仓库拷贝代码。

The baseline is intentionally training-free and simple:

1. cut the visual-token grid into a fixed tile grid (``tile_size``);
2. score each tile with the same training-free density used by the weave
   prototype (block density over the tile);
3. keep the highest-density tiles until the token budget is covered, then
   spread the budget uniformly inside every selected tile (evenly spaced
   positions, original order preserved).

Tiles are therefore the allocation unit: a tile is either selected and gets a
uniform subset of its tokens, or it is dropped entirely.  This is the tile-level
counterpart to the block-level (sub-tile) weave allocation in ``weave/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from weave.blocks import infer_grid, plan_blocks
from weave.density import block_density


@dataclass
class TileDIPConfig:
    """Configuration of the tile-level baseline."""

    tile_size: int = 4
    tile_size_w: Optional[int] = None
    budget: int = 0
    keep_ratio: float = 0.2222
    layer: int = 2
    image_token_start_index: int = 35
    image_token_length: int = 576
    grid_h: Optional[int] = None
    grid_w: Optional[int] = None
    density_metric: str = "dispersion"
    dispersion_mode: str = "variance"

    def __post_init__(self) -> None:
        if int(self.tile_size) <= 0:
            raise ValueError("tile_size must be positive")
        if not (0.0 <= float(self.keep_ratio) <= 1.0):
            raise ValueError("keep_ratio must be in [0, 1]")
        if int(self.budget) < 0:
            raise ValueError("budget must be non-negative")


@dataclass
class TileDIPResult:
    indices: torch.Tensor  # absolute flat indices, sorted ascending
    tile_indices: torch.Tensor  # selected tile indices in density order
    tile_scores: torch.Tensor  # [B] tile density
    per_tile_counts: torch.Tensor  # [B] kept tokens per tile (0 if not selected)
    budget: int
    grid_h: int
    grid_w: int
    total_tokens: int

    def summary(self) -> dict:
        return {
            "method": "tile",
            "grid": [self.grid_h, self.grid_w],
            "budget": self.budget,
            "selected_tiles": int(self.tile_indices.numel()),
            "total_tokens": self.total_tokens,
            "compression_ratio": 1.0 - float(self.total_tokens) / float(
                self.grid_h * self.grid_w
            ),
        }


def resolve_budget(num_tokens: int, budget: int = 0, keep_ratio: Optional[float] = None) -> int:
    """Resolve the kept-token budget: explicit K wins, else ratio * N."""
    num_tokens = int(num_tokens)
    if int(budget) > 0:
        return min(int(budget), num_tokens)
    ratio = 0.0 if keep_ratio is None else float(keep_ratio)
    ratio = min(max(ratio, 0.0), 1.0)
    if ratio >= 1.0:
        return num_tokens
    if ratio <= 0.0:
        return 0
    return max(1, min(num_tokens, int(round(num_tokens * ratio))))


def _uniform_positions(count: int, area: int, device: torch.device) -> torch.Tensor:
    """Evenly spaced positions in ``[0, area)`` (strictly increasing, unique)."""
    count = int(count)
    area = int(area)
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if count >= area:
        return torch.arange(area, dtype=torch.long, device=device)
    steps = (torch.arange(count, dtype=torch.float64, device=device) + 0.5) * (
        float(area) / float(count)
    )
    positions = steps.floor().long().clamp_(0, area - 1)
    # Guard against floating-point duplicates (e.g. very large area/count).
    if torch.unique(positions).numel() != count:
        positions = torch.linspace(0, area - 1, count, device=device).round().long()
    return positions


def tile_dip_select(
    features: torch.Tensor,
    grid_h: Optional[int] = None,
    grid_w: Optional[int] = None,
    tile_size: int = 4,
    tile_size_w: Optional[int] = None,
    budget: int = 0,
    keep_ratio: Optional[float] = None,
    density_metric: str = "dispersion",
    dispersion_mode: str = "variance",
) -> TileDIPResult:
    """Select tokens with the tile-level baseline.

    ``features`` is ``[H * W, D]`` in row-major grid order.  The returned
    indices are absolute flat grid indices (add ``image_token_start_index`` to
    obtain language-model sequence positions).
    """
    if features.dim() != 2:
        raise ValueError(
            "features must be [H*W, D], got shape {}".format(tuple(features.shape))
        )
    num_tokens, dim = int(features.shape[0]), int(features.shape[1])
    grid_h, grid_w = infer_grid(num_tokens, grid_h, grid_w)
    device = features.device
    blocks = plan_blocks(grid_h, grid_w, tile_size, tile_size_w)
    tile_scores = block_density(
        features.detach().float(),
        grid_h,
        grid_w,
        tile_size,
        metric=density_metric,
        dispersion_mode=dispersion_mode,
        block_size_w=tile_size_w,
    ).scores.to(device)

    kept_budget = resolve_budget(num_tokens, budget=budget, keep_ratio=keep_ratio)
    if kept_budget <= 0:
        return TileDIPResult(
            indices=torch.empty(0, dtype=torch.long, device=device),
            tile_indices=torch.empty(0, dtype=torch.long, device=device),
            tile_scores=tile_scores,
            per_tile_counts=torch.zeros(len(blocks), dtype=torch.long, device=device),
            budget=0,
            grid_h=grid_h,
            grid_w=grid_w,
            total_tokens=0,
        )

    if kept_budget >= num_tokens:
        indices = torch.arange(num_tokens, dtype=torch.long, device=device)
        per_tile_counts = torch.tensor(
            [block.area for block in blocks], dtype=torch.long, device=device
        )
        return TileDIPResult(
            indices=indices,
            tile_indices=torch.arange(len(blocks), dtype=torch.long, device=device),
            tile_scores=tile_scores,
            per_tile_counts=per_tile_counts,
            budget=kept_budget,
            grid_h=grid_h,
            grid_w=grid_w,
            total_tokens=num_tokens,
        )

    order = torch.argsort(tile_scores, descending=True, stable=True).tolist()
    selected: List[int] = []
    cumulative = 0
    for tile_idx in order:
        if cumulative >= kept_budget:
            break
        # Never select more tiles than tokens: every selected tile keeps >= 1.
        if len(selected) >= kept_budget:
            break
        selected.append(int(tile_idx))
        cumulative += int(blocks[tile_idx].area)

    selected_t = torch.tensor(selected, dtype=torch.long, device=device)
    areas = torch.tensor([blocks[i].area for i in selected], dtype=torch.float64, device=device)
    total_area = float(areas.sum().item())

    counts = torch.clamp(
        torch.floor(kept_budget * areas / total_area).long(), min=1
    )
    counts = torch.minimum(counts, areas.long())
    total = int(counts.sum().item())

    # Water-fill down/up to exactly the budget (capacity >= budget by selection).
    guard = 0
    while total > kept_budget and guard < 10 * num_tokens:
        guard += 1
        candidates = torch.nonzero(counts > 1, as_tuple=False).flatten()
        if candidates.numel() == 0:
            break
        # Shave the tile with the most tokens, lowest density first on ties.
        max_count = counts[candidates].max()
        tied = candidates[counts[candidates] == max_count]
        victim = tied[torch.argmin(tile_scores[selected_t[tied]])]
        counts[victim] -= 1
        total -= 1
    guard = 0
    while total < kept_budget and guard < 10 * num_tokens:
        guard += 1
        capacity = areas.long() - counts
        candidates = torch.nonzero(capacity > 0, as_tuple=False).flatten()
        if candidates.numel() == 0:
            break
        # Give the next token to the highest-density tile with spare capacity.
        best = candidates[torch.argmax(tile_scores[selected_t[candidates]])]
        counts[best] += 1
        total += 1

    per_tile_counts = torch.zeros(len(blocks), dtype=torch.long, device=device)
    per_tile_counts[selected_t] = counts

    pieces: List[torch.Tensor] = []
    for tile_pos, block_idx in enumerate(selected):
        block = blocks[block_idx]
        count = int(counts[tile_pos].item())
        local_positions = _uniform_positions(count, block.area, device)
        flat = block.flat_indices().to(device)
        pieces.append(flat[local_positions])
    if pieces:
        indices = torch.unique(torch.cat(pieces), sorted=True)
    else:
        indices = torch.empty(0, dtype=torch.long, device=device)
    # The water-fill guarantees this, but keep the invariant explicit.
    if indices.numel() > kept_budget:
        indices = indices[:kept_budget]

    return TileDIPResult(
        indices=indices,
        tile_indices=selected_t,
        tile_scores=tile_scores,
        per_tile_counts=per_tile_counts,
        budget=kept_budget,
        grid_h=grid_h,
        grid_w=grid_w,
        total_tokens=int(indices.numel()),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tile-level training-free baseline (internal comparison only)"
    )
    parser.add_argument("--grid-h", type=int, default=24)
    parser.add_argument("--grid-w", type=int, default=24)
    parser.add_argument("--tile-size", type=int, default=4)
    parser.add_argument("--tile-size-w", type=int, default=0)
    parser.add_argument("--budget", type=int, default=0, help="total kept tokens (0: use ratio)")
    parser.add_argument("--tile-ratio", type=float, default=0.2222, help="keep ratio when budget=0")
    parser.add_argument("--density", default="dispersion", choices=["dispersion", "highfreq"])
    parser.add_argument("--density-mode", default="variance", choices=["variance", "cosine"])
    parser.add_argument("--hidden", type=int, default=16, help="synthetic feature width")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default="", help="optional output JSON path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(int(args.seed))
    num_tokens = int(args.grid_h) * int(args.grid_w)
    features = torch.randn(num_tokens, int(args.hidden))
    result = tile_dip_select(
        features,
        grid_h=args.grid_h,
        grid_w=args.grid_w,
        tile_size=args.tile_size,
        tile_size_w=args.tile_size_w or None,
        budget=args.budget,
        keep_ratio=args.tile_ratio,
        density_metric=args.density,
        dispersion_mode=args.density_mode,
    )
    payload = result.summary()
    payload["indices_head"] = result.indices[:16].tolist()
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
