import types

import pytest
import torch

from weave.hooks import (
    GranularityRecorder,
    WeaveConfig,
    build_keep_indices,
    install_tile,
    install_vanilla,
    install_weave,
    weave_hidden_states,
)
from baselines.tile_dip import TileDIPConfig


def _case(grid_h=4, grid_w=4, img_start=3, text_tokens=2, dim=6, seed=1):
    img_len = grid_h * grid_w
    seq_len = img_start + img_len + text_tokens
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(1, seq_len, dim, generator=generator)
    mask = torch.zeros(1, 1, seq_len, seq_len)
    mask[:, :, torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))] = 1.0
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    return hidden, mask, position_ids, img_start, img_len, text_tokens


def _config(grid_h=4, grid_w=4, img_start=3, img_len=16, budget=10, **kwargs):
    values = dict(
        block_size=2,
        budget=budget,
        image_token_start_index=img_start,
        image_token_length=img_len,
        grid_h=grid_h,
        grid_w=grid_w,
        layer=2,
    )
    values.update(kwargs)
    return WeaveConfig(**values)


def test_weave_hidden_states_shapes_order_and_mask_sync():
    hidden, mask, position_ids, img_start, img_len, text_tokens = _case()
    cfg = _config()
    result = weave_hidden_states(
        hidden, mask, position_ids, cfg, image_token_start=img_start
    )
    step = result.step
    new_len = img_start + step.num_tokens + text_tokens
    assert result.hidden_states.shape == (1, new_len, hidden.shape[-1])
    assert result.attention_mask.shape == (1, 1, new_len, new_len)
    assert result.position_ids.shape == (1, new_len)
    assert step.num_tokens <= cfg.budget

    # Repository convention: position ids are the original absolute indices.
    expected_keep = build_keep_indices(
        img_start, img_len, hidden.shape[1], step.keep_visual_indices
    )
    assert torch.equal(step.keep_indices, expected_keep)
    assert torch.equal(result.position_ids, expected_keep.unsqueeze(0))
    assert torch.equal(step.keep_indices, torch.sort(step.keep_indices).values)

    # Prefix and suffix tokens are untouched, in original order.
    assert torch.equal(result.hidden_states[:, :img_start], hidden[:, :img_start])
    assert torch.equal(result.hidden_states[:, -text_tokens:], hidden[:, -text_tokens:])
    assert torch.equal(
        result.hidden_states[:, img_start:new_len - text_tokens],
        step.output.tokens.unsqueeze(0),
    )


def test_weave_handles_non_divisible_grid_and_2d_mask():
    hidden, _, position_ids, img_start, img_len, text_tokens = _case(
        grid_h=5, grid_w=3, img_start=2, text_tokens=1
    )
    seq_len = hidden.shape[1]
    mask2d = torch.ones(1, seq_len, dtype=torch.long)
    cfg = _config(grid_h=5, grid_w=3, img_start=2, img_len=15, budget=7)
    result = weave_hidden_states(
        hidden, mask2d, position_ids, cfg, image_token_start=img_start
    )
    new_len = img_start + result.step.num_tokens + text_tokens
    assert result.attention_mask.shape == (1, new_len)
    assert result.step.num_tokens <= 7


def test_weave_zero_budget_drops_all_visual_tokens():
    hidden, mask, position_ids, img_start, img_len, text_tokens = _case()
    cfg = _config(budget=0)
    result = weave_hidden_states(hidden, mask, position_ids, cfg)
    assert result.step.num_tokens == 0
    new_len = img_start + text_tokens
    assert result.hidden_states.shape == (1, new_len, hidden.shape[-1])
    assert torch.equal(
        result.hidden_states,
        torch.cat((hidden[:, :img_start], hidden[:, img_start + img_len:]), dim=1),
    )
    assert torch.equal(
        result.position_ids,
        torch.cat(
            (
                torch.arange(img_start),
                torch.arange(img_start + img_len, hidden.shape[1]),
            )
        ).unsqueeze(0),
    )


class _FakeDiveModel:
    """Minimal stand-in exposing the DIVE insertion surface."""

    def __init__(self):
        self.config = types.SimpleNamespace(DIVE_config=None, text_length=None)
        self.layers = []

    def _merge_dropped_tokens(
        self, hidden_states, keep_indices, retained_idx, img_start, img_len, last_layer_state
    ):
        return hidden_states[:, keep_indices, :]


def test_install_weave_binds_methods_and_matches_pure_step():
    hidden, mask, position_ids, img_start, img_len, text_tokens = _case()
    cfg = _config()
    pure = weave_hidden_states(hidden, mask, position_ids, cfg)

    model = _FakeDiveModel()
    recorder = install_weave(model, cfg)
    assert model.config.DIVE_config["K"] == 2
    assert model.config.DIVE_config["image_token_length"] == img_len
    assert isinstance(recorder, GranularityRecorder)

    normed = torch.nn.functional.normalize(hidden, dim=-1)
    retained = model._select_tokens(model.config, normed, (hidden,))
    assert torch.equal(retained, pure.step.keep_visual_indices)
    keep_indices = build_keep_indices(
        img_start, img_len, hidden.shape[1], retained, device=hidden.device
    )
    merged = model._merge_dropped_tokens(
        hidden, keep_indices, retained, img_start, img_len, normed
    )
    assert torch.equal(merged, pure.hidden_states)
    summary = recorder.summary()
    assert summary["calls"] == 1
    assert summary["avg_kept_tokens"] == float(pure.step.num_tokens)

    install_vanilla(model)
    assert model.config.DIVE_config is None
    assert "_select_tokens" not in model.__dict__


def test_install_tile_baseline_on_fake_model():
    hidden, mask, position_ids, img_start, img_len, text_tokens = _case()
    model = _FakeDiveModel()
    tile_cfg = TileDIPConfig(
        tile_size=2,
        budget=9,
        layer=2,
        image_token_start_index=img_start,
        image_token_length=img_len,
        grid_h=4,
        grid_w=4,
    )
    recorder = install_tile(model, tile_cfg=tile_cfg)
    normed = torch.nn.functional.normalize(hidden, dim=-1)
    retained = model._select_tokens(model.config, normed, (hidden,))
    assert retained.numel() == 9
    assert retained.numel() <= tile_cfg.budget
    assert torch.equal(retained, torch.sort(retained).values)
    assert torch.equal(retained, retained.unique())
    assert int(retained.min()) >= img_start
    assert int(retained.max()) < img_start + img_len
    assert recorder.summary()["avg_kept_tokens"] == 9.0


def test_real_dive_forward_uses_weave_hook():
    """Synthetic-input integration test against the repository DIVE forward."""
    pytest.importorskip("transformers")
    try:
        from llava.model.language_model.llava_llama import (
            LlavaConfig,
            LlavaLlamaForCausalLM,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip("llava model import unavailable: {}".format(exc))

    torch.manual_seed(0)
    config = LlavaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        use_cache=False,
    )
    img_start, img_len, text_tokens = 3, 16, 2
    # The repository convention: text_length counts *all* non-image tokens.
    config.text_length = img_start + text_tokens
    config.DIVE_config = None
    model = LlavaLlamaForCausalLM(config).eval()

    seq_len = img_start + img_len + text_tokens
    hidden = torch.randn(1, seq_len, config.hidden_size)
    mask = torch.zeros(1, 1, seq_len, seq_len)
    mask[:, :, torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))] = 1.0
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        vanilla = model(inputs_embeds=hidden, attention_mask=mask, position_ids=position_ids)
    assert vanilla.logits.shape[:2] == (1, seq_len)

    cfg = WeaveConfig(
        block_size=2,
        budget=8,
        image_token_start_index=img_start,
        image_token_length=img_len,
        grid_h=4,
        grid_w=4,
        layer=2,
    )
    recorder = install_weave(model, cfg)
    with torch.no_grad():
        woven = model(inputs_embeds=hidden, attention_mask=mask, position_ids=position_ids)
    kept = int(recorder.summary()["avg_kept_tokens"])
    assert kept <= cfg.budget
    assert woven.logits.shape[:2] == (1, img_start + kept + text_tokens)

    tile_cfg = TileDIPConfig(
        tile_size=2,
        budget=8,
        layer=2,
        image_token_start_index=img_start,
        image_token_length=img_len,
        grid_h=4,
        grid_w=4,
    )
    tile_recorder = install_tile(model, tile_cfg=tile_cfg)
    with torch.no_grad():
        tiled = model(inputs_embeds=hidden, attention_mask=mask, position_ids=position_ids)
    tile_kept = int(tile_recorder.summary()["avg_kept_tokens"])
    assert tiled.logits.shape[:2] == (1, img_start + tile_kept + text_tokens)

    install_vanilla(model)
    with torch.no_grad():
        restored = model(inputs_embeds=hidden, attention_mask=mask, position_ids=position_ids)
    assert restored.logits.shape[:2] == (1, seq_len)
    assert model.config.DIVE_config is None
