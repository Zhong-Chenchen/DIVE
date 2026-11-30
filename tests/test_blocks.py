import math

import pytest
import torch

from weave.blocks import (
    COARSE,
    FINE,
    MEDIUM,
    block_token_counts,
    infer_grid,
    materialize_blocks,
    parse_levels,
    plan_blocks,
    weave_grid,
)


def _features(num_tokens=64, dim=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(num_tokens, dim, generator=generator)


def test_plan_blocks_divisible():
    blocks = plan_blocks(8, 8, 4)
    assert len(blocks) == 4
    assert [b.area for b in blocks] == [16, 16, 16, 16]
    all_indices = torch.cat([b.flat_indices() for b in blocks])
    assert torch.equal(torch.sort(all_indices).values, torch.arange(64))


def test_plan_blocks_non_divisible_covers_every_cell():
    blocks = plan_blocks(7, 5, 3)
    assert len(blocks) == math.ceil(7 / 3) * math.ceil(5 / 3) == 6
    assert sum(b.area for b in blocks) == 35
    all_indices = torch.cat([b.flat_indices() for b in blocks])
    assert torch.equal(torch.sort(all_indices).values, torch.arange(35))
    assert {tuple((b.row_start, b.row_end, b.col_start, b.col_end)) for b in blocks} == {
        (0, 3, 0, 3),
        (0, 3, 3, 5),
        (3, 6, 0, 3),
        (3, 6, 3, 5),
        (6, 7, 0, 3),
        (6, 7, 3, 5),
    }


def test_token_counts_per_level():
    counts = block_token_counts(plan_blocks(4, 4, 4))
    assert counts.tolist() == [[16, 4, 1]]

    counts = block_token_counts(plan_blocks(3, 2, 4))
    assert counts.tolist() == [[6, 2, 1]]

    counts = block_token_counts(plan_blocks(8, 8, 8), coarse_mode="pool")
    assert counts.tolist() == [[64, 16, 4]]

    counts = block_token_counts(plan_blocks(8, 8, 8), coarse_mode="mean")
    assert counts.tolist() == [[64, 16, 1]]


def test_fine_restores_original_order_and_values():
    features = _features()
    output = weave_grid(features, 8, 8, 4, levels=[FINE] * 4)
    assert output.num_tokens == 64
    assert torch.equal(output.anchor_indices, torch.arange(64))
    assert torch.equal(output.tokens, features)
    assert torch.equal(output.to_dense(), features)


def test_medium_pool_is_blockwise_2x2_mean():
    features = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    output = weave_grid(features, 4, 4, 4, levels=[MEDIUM])
    assert output.num_tokens == 4
    assert output.anchor_indices.tolist() == [0, 2, 8, 10]
    expected = torch.tensor([[2.5], [4.5], [10.5], [12.5]])
    assert torch.allclose(output.tokens, expected)
    assert torch.equal(output.source_sizes, torch.full((4,), 4))


def test_coarse_mean_is_whole_block_mean():
    features = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    output = weave_grid(features, 4, 4, 4, levels=[COARSE])
    assert output.num_tokens == 1
    assert output.anchor_indices.tolist() == [0]
    assert torch.allclose(output.tokens, torch.tensor([[7.5]]))
    assert output.source_sizes.tolist() == [16]


def test_mixed_levels_keep_original_index_order():
    features = _features()
    blocks = plan_blocks(8, 8, 4)
    levels = [FINE, COARSE, MEDIUM, COARSE]
    output = materialize_blocks(features, blocks, levels)
    assert output.num_tokens == 16 + 1 + 4 + 1
    assert bool(torch.all(output.anchor_indices[1:] > output.anchor_indices[:-1]))
    dense = output.to_dense()
    assert torch.allclose(dense[output.anchor_indices], output.tokens)
    # Fine block round-trips its own cells exactly.
    fine_indices = blocks[0].flat_indices()
    assert torch.equal(dense[fine_indices], features[fine_indices])


def test_single_token_grid_all_levels():
    features = torch.tensor([[1.0, 2.0]])
    for level in (FINE, MEDIUM, COARSE):
        output = weave_grid(features, 1, 1, 4, levels=[level])
        assert output.num_tokens == 1
        assert torch.allclose(output.tokens, features)
        assert output.anchor_indices.tolist() == [0]


def test_nondivisible_materialisation_counts_match():
    features = _features(35, dim=4)
    blocks = plan_blocks(7, 5, 3)
    counts = block_token_counts(blocks)
    for level in (FINE, MEDIUM, COARSE):
        output = materialize_blocks(features, blocks, [level] * len(blocks))
        assert output.num_tokens == int(counts[:, level].sum())
        assert bool(torch.all(output.anchor_indices[1:] > output.anchor_indices[:-1]))
        assert int(output.anchor_indices.max()) <= 34


def test_parse_levels_and_infer_grid():
    assert parse_levels(None) == (0, 1, 2)
    assert parse_levels("fine,coarse") == (0, 2)
    assert parse_levels(["medium", 0]) == (0, 1)
    with pytest.raises(ValueError):
        parse_levels("bogus")
    assert infer_grid(576) == (24, 24)
    assert infer_grid(35) == (1, 35)
    assert infer_grid(35, grid_h=7) == (7, 5)
    assert infer_grid(35, grid_w=5) == (7, 5)
    with pytest.raises(ValueError):
        infer_grid(35, grid_h=6)
