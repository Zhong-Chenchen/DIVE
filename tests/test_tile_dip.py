import json
import os
import subprocess
import sys

import pytest
import torch

from baselines.tile_dip import (
    TileDIPConfig,
    build_parser,
    main,
    resolve_budget,
    tile_dip_select,
)
from weave.blocks import plan_blocks

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _features(num_tokens, dim=6, seed=0):
    return torch.randn(num_tokens, dim, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("budget", [0, 1, 5, 17, 100, 576])
def test_selection_respects_budget_and_order(budget):
    features = _features(576)
    result = tile_dip_select(
        features, grid_h=24, grid_w=24, tile_size=4, budget=budget
    )
    assert result.indices.numel() <= budget
    assert result.indices.numel() == result.total_tokens
    assert torch.equal(result.indices, torch.sort(result.indices).values)
    assert torch.unique(result.indices).numel() == result.indices.numel()
    if result.indices.numel():
        assert int(result.indices.min()) >= 0
        assert int(result.indices.max()) < 576


def test_deterministic_and_tile_level():
    features = _features(64)
    first = tile_dip_select(features, grid_h=8, grid_w=8, tile_size=4, budget=20)
    second = tile_dip_select(features, grid_h=8, grid_w=8, tile_size=4, budget=20)
    assert torch.equal(first.indices, second.indices)

    blocks = plan_blocks(8, 8, 4)
    selected = set(first.tile_indices.tolist())
    for tile_idx, block in enumerate(blocks):
        kept = first.indices[torch.isin(first.indices, block.flat_indices())]
        if tile_idx in selected:
            assert kept.numel() == int(first.per_tile_counts[tile_idx])
            assert kept.numel() >= 1
        else:
            assert kept.numel() == 0


def test_non_divisible_and_single_token():
    features = _features(35)
    result = tile_dip_select(features, grid_h=7, grid_w=5, tile_size=3, budget=10)
    assert result.total_tokens == 10
    assert bool(torch.all(result.indices < 35))

    single = torch.tensor([[1.0, 2.0]])
    result = tile_dip_select(single, grid_h=1, grid_w=1, tile_size=4, budget=1)
    assert result.indices.tolist() == [0]
    assert result.total_tokens == 1


def test_keep_ratio_budget_resolution():
    assert resolve_budget(100, budget=0, keep_ratio=None) == 0
    assert resolve_budget(100, budget=0, keep_ratio=0.2) == 20
    assert resolve_budget(100, budget=0, keep_ratio=0.0) == 0
    assert resolve_budget(100, budget=25, keep_ratio=0.9) == 25
    assert resolve_budget(100, budget=500, keep_ratio=0.9) == 100
    assert resolve_budget(3, budget=0, keep_ratio=0.01) == 1


def test_config_validation_and_cli(tmp_path):
    with pytest.raises(ValueError):
        TileDIPConfig(tile_size=0)
    with pytest.raises(ValueError):
        TileDIPConfig(keep_ratio=1.5)

    args = build_parser().parse_args(
        ["--grid-h", "6", "--grid-w", "6", "--tile-size", "4", "--budget", "10"]
    )
    assert args.tile_size == 4
    assert args.budget == 10

    output = tmp_path / "tile.json"
    main(
        [
            "--grid-h",
            "6",
            "--grid-w",
            "6",
            "--tile-size",
            "4",
            "--budget",
            "10",
            "--json",
            str(output),
        ]
    )
    payload = json.loads(output.read_text())
    assert payload["method"] == "tile"
    assert payload["total_tokens"] <= 10


def test_module_cli_runs(tmp_path):
    output = tmp_path / "tile_cli.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "baselines.tile_dip",
            "--grid-h",
            "6",
            "--grid-w",
            "6",
            "--tile-size",
            "4",
            "--tile-ratio",
            "0.2",
            "--json",
            str(output),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text())
    assert payload["method"] == "tile"
