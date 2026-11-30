import pytest
import torch

from weave.blocks import COARSE, FINE, MEDIUM, block_token_counts, materialize_blocks, plan_blocks
from weave.budget import allocate_granularity
from weave.density import block_density


def _setup():
    grid_h, grid_w, block = 7, 5, 3
    features = torch.randn(35, 6, generator=torch.Generator().manual_seed(0))
    blocks = plan_blocks(grid_h, grid_w, block)
    counts = block_token_counts(blocks)
    scores = block_density(features, grid_h, grid_w, block).scores
    return blocks, counts, scores


def test_total_never_exceeds_budget_and_is_monotone():
    blocks, counts, scores = _setup()
    fine_total = int(counts[:, FINE].sum())
    previous = -1
    for budget in range(0, fine_total + 5):
        result = allocate_granularity(scores, counts, budget)
        assert result.total_tokens <= budget
        assert result.total_tokens >= previous
        assert result.feasible
        assert int(result.token_counts.sum()) == result.total_tokens
        assert result.levels.shape == (len(blocks),)
        assert result.active.shape == (len(blocks),)
        previous = result.total_tokens


def test_budget_above_fine_total_keeps_everything():
    blocks, counts, scores = _setup()
    fine_total = int(counts[:, FINE].sum())
    result = allocate_granularity(scores, counts, fine_total + 100)
    assert result.total_tokens == fine_total
    assert result.truncated is False
    assert result.unused_budget == 100
    assert result.histogram()["fine"] == len(blocks)


def test_budget_equal_to_coarse_total_is_all_coarse():
    # Use 4x4 blocks so no block has a zero-cost upgrade (area-1 blocks would
    # legitimately reach fine with no extra tokens).
    features = torch.randn(64, 6, generator=torch.Generator().manual_seed(1))
    blocks = plan_blocks(8, 8, 4)
    counts = block_token_counts(blocks)
    scores = block_density(features, 8, 8, 4).scores
    coarse_total = int(counts[:, COARSE].sum())
    result = allocate_granularity(scores, counts, coarse_total)
    assert result.total_tokens == coarse_total
    assert result.histogram()["coarse"] == len(blocks)
    assert bool(result.active.all())


def test_budget_below_coarse_total_drops_low_density_blocks():
    blocks, counts, scores = _setup()
    coarse_total = int(counts[:, COARSE].sum())
    for budget in range(1, coarse_total):
        result = allocate_granularity(scores, counts, budget)
        assert result.truncated
        assert result.total_tokens == budget
        assert int(result.active.sum()) == budget
        assert result.coarse_mode_override == "mean"
        # Highest-density blocks are the survivors.
        kept = set(result.active.nonzero(as_tuple=False).flatten().tolist())
        assert min(scores[list(kept)]) >= max(
            scores[result.active.logical_not().nonzero(as_tuple=False).flatten().tolist()]
        )


def test_zero_budget_is_empty_and_does_not_crash():
    blocks, counts, scores = _setup()
    result = allocate_granularity(scores, counts, 0)
    assert result.total_tokens == 0
    assert not bool(result.active.any())
    output = materialize_blocks(
        torch.randn(35, 4), blocks, result.levels, active=result.active
    )
    assert output.num_tokens == 0


def test_restricted_levels_are_respected():
    blocks, counts, scores = _setup()
    result = allocate_granularity(scores, counts, 20, levels=(FINE, COARSE))
    assert set(result.levels.tolist()) <= {FINE, COARSE}
    assert MEDIUM not in set(result.levels.tolist())
    assert result.total_tokens <= 20


def test_alpha_zero_and_zero_density_do_not_crash():
    blocks, counts, _ = _setup()
    zeros = torch.zeros(len(blocks))
    for alpha in (0.0, 0.5, 1.0):
        result = allocate_granularity(zeros, counts, 20, alpha=alpha)
        assert result.total_tokens <= 20
        assert int(result.token_counts.sum()) == result.total_tokens


def test_invalid_inputs_raise():
    blocks, counts, scores = _setup()
    with pytest.raises(ValueError):
        allocate_granularity(scores, counts, -1)
    with pytest.raises(ValueError):
        allocate_granularity(scores[:-1], counts, 10)
    with pytest.raises(ValueError):
        allocate_granularity(scores, counts[:, :2], 10)
    bad = counts.clone()
    bad[0, 0] = 0  # fine < medium violates monotonicity
    with pytest.raises(ValueError):
        allocate_granularity(scores, bad, 10)
