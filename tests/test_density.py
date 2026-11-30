import pytest
import torch

from weave.density import block_density


def _structured_features():
    """8x8 grid, 4x4 blocks: block 0 checkerboard, block 1 constant."""
    grid = torch.ones(8, 8, 4)
    sign = torch.ones(4, 4)
    sign[::2, ::2] = -1.0
    sign[1::2, 1::2] = -1.0
    grid[0:4, 0:4, :] = sign.unsqueeze(-1)
    grid[0:4, 4:8, :] = 0.0
    grid[4:8, 0:4, :] = torch.randn(
        4, 4, 4, generator=torch.Generator().manual_seed(3)
    )
    grid[4:8, 4:8, :] = 0.5
    return grid.reshape(64, 4)


@pytest.mark.parametrize("metric", ["dispersion", "highfreq"])
def test_scores_are_normalized(metric):
    features = _structured_features()
    density = block_density(features, 8, 8, 4, metric=metric)
    assert density.scores.shape == (4,)
    assert torch.isfinite(density.raw).all()
    assert float(density.scores.min()) >= 0.0
    assert float(density.scores.max()) <= 1.0
    assert float(density.scores.min()) == 0.0
    assert float(density.scores.max()) == 1.0


def test_highfreq_prefers_edge_block():
    features = _structured_features()
    density = block_density(features, 8, 8, 4, metric="highfreq")
    # Block 0 is a checkerboard (strong edges), block 1 is constant.
    assert float(density.raw[0]) > float(density.raw[1])
    assert float(density.scores[0]) > float(density.scores[1])


def test_dispersion_variance_prefers_spread_block():
    features = _structured_features()
    density = block_density(
        features, 8, 8, 4, metric="dispersion", dispersion_mode="variance"
    )
    assert float(density.raw[0]) > float(density.raw[1])
    assert float(density.raw[2]) > float(density.raw[3])


def test_dispersion_cosine_constant_block_is_zero_distance():
    features = torch.zeros(4, 3)
    features[0, 0] = 1.0
    features[1, 0] = 1.0
    features[2, 1] = 1.0  # orthogonal direction -> distance 1
    features[3, 1] = 1.0
    density = block_density(
        features, 2, 2, 2, metric="dispersion", dispersion_mode="cosine"
    )
    assert density.scores.shape == (1,)
    assert torch.isfinite(density.scores).all()
    assert 0.0 <= float(density.scores[0]) <= 1.0


def test_all_zero_features_are_degenerate_zero_scores():
    features = torch.zeros(16, 5)
    for metric in ("dispersion", "highfreq"):
        density = block_density(features, 4, 4, 2, metric=metric)
        assert torch.equal(density.scores, torch.zeros(4))
        assert torch.isfinite(density.raw).all()


def test_single_block_and_single_token():
    one = torch.randn(1, 5)
    density = block_density(one, 1, 1, 4)
    assert density.scores.tolist() == [0.0]

    block = torch.randn(4, 5)
    density = block_density(block, 2, 2, 4)
    assert density.scores.numel() == 1
    assert float(density.scores[0]) == 0.0


def test_rank_normalization_and_errors():
    features = _structured_features()
    density = block_density(features, 8, 8, 4, normalize="rank")
    assert float(density.scores.min()) >= 0.0
    assert float(density.scores.max()) <= 1.0
    with pytest.raises(ValueError):
        block_density(features, 8, 8, 4, metric="nope")
    with pytest.raises(ValueError):
        block_density(features, 8, 8, 4, dispersion_mode="nope")
    with pytest.raises(ValueError):
        block_density(features, 8, 8, 4, normalize="nope")
