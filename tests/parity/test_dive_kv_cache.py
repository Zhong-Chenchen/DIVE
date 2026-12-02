"""CPU regression tests for DIVE issue #4: KV cache lengths and positions.

GitHub issue #4: after pruning at layer ``K`` the cache used to be mixed - layers
``< K`` held the full unpruned prefill while layers ``>= K`` held the pruned
sequence. Layers ``< K`` therefore attended over the uncompressed visual span for
the whole generation, the memory win of pruning only applied to layers ``>= K``,
and a decode step that builds a 4-D causal mask (``output_attentions=True``,
eager attention, any caller-supplied 4-D mask) raised
``ValueError: Attention mask should be of size (1, 1, 1, 120), but is
torch.Size([1, 1, 1, 632])`` because no mask length fits both cache sizes.

The fix (option A, ``uniform_kv_cache=True`` by default) slices the cache of
layers ``< K`` by ``keep_indices`` and records the next *original* position so
decode keeps the RoPE axis the cached keys already use. The tiny 3-layer probe
reproduces the numbers from the issue exactly:

* prefill: ``[631, 119, 119]`` before, ``[119, 119, 119]`` after
* one decode step: ``[632, 120, 120]`` before, ``[120, 120, 120]`` after

``uniform_kv_cache=False`` restores the historical mixed cache and the old
cache-length-based positions so old numbers stay reproducible for debugging.
Prefill logits must be byte-identical either way; decode logits are allowed to
change because layers ``< K`` no longer see the tokens that were pruned. The
``generate`` integration tests drive the real
``LlavaLlamaForCausalLM.generate``/``prepare_inputs_for_generation`` path on tiny
weights, because a real-weight GPU run showed the harness resending cached ids
when the pruned cache is shorter than the token history. No GPU, weights or
datasets are needed.
"""

import contextlib
import logging

import pytest

torch = pytest.importorskip("torch", reason="DIVE KV cache tests require CPU torch")

from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.generation import GenerationConfig, GenerationMixin  # noqa: E402
from transformers.modeling_outputs import CausalLMOutputWithPast  # noqa: E402

from tests.parity import dive_parity_common as common  # noqa: E402
from llava.model.language_model.configuration_llama import LlamaConfig  # noqa: E402
from llava.model.language_model.dive import DIVE  # noqa: E402
from llava.model.language_model.llava_llama import (  # noqa: E402
    LlavaLlamaForCausalLM,
)

IMG_START = 35
IMG_LEN = 576
TEXT_SUFFIX = 20
BUDGET = 64
FULL_LEN = IMG_START + IMG_LEN + TEXT_SUFFIX  # 631, the unpruned prefill
PRUNED_LEN = IMG_START + BUDGET + TEXT_SUFFIX  # 119, the pruned sequence
# One past the last original position of the prefill (the text suffix keeps its
# original positions, so the last input position is FULL_LEN - 1).
NEXT_POSITION = FULL_LEN
DIVE_LOGGER = "llava.model.language_model.dive.dive"


def _build_model(
    uniform=True,
    num_layers=3,
    use_cache=True,
    seed=0,
    img_start=IMG_START,
    text_length=IMG_START + TEXT_SUFFIX,
    prune_layer=1,
):
    """Seeded tiny model: the weights must not change between runs (issue B1)."""
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    config.use_cache = use_cache
    config.bos_token_id = 1
    config.eos_token_id = None
    config.DIVE_config = {
        "K": prune_layer,
        "image_token_start_index": img_start,
        "image_token_length": IMG_LEN,
        "max_num_trunction": BUDGET,
        "reduction_ratio": common.DEFAULT_RATIO,
        "pivot_image_token": 4,
        "pivot_text_token": 4,
        "uniform_kv_cache": uniform,
    }
    config.text_length = text_length
    return DIVE(config).eval()


def _prefill_embeds(length=FULL_LEN):
    return common.make_tiny_model_state(length, 16)


def _cache_lengths(past_key_values):
    return [cache[0].shape[2] for cache in past_key_values]


def _decode(model, past_key_values, steps=1, **kwargs):
    outputs = []
    with torch.no_grad():
        for _ in range(steps):
            out = model(
                inputs_embeds=torch.zeros(1, 1, 16),
                past_key_values=past_key_values,
                use_cache=True,
                **kwargs,
            )
            past_key_values = out.past_key_values
            outputs.append(out)
    return past_key_values, outputs


def _prefill(model, length=FULL_LEN, **kwargs):
    with torch.no_grad():
        return model(inputs_embeds=_prefill_embeds(length), use_cache=True, **kwargs)


@contextlib.contextmanager
def _capture_positions(model):
    """Record the ``position_ids`` each decoder layer actually receives."""
    records = []
    originals = []
    for layer in model.layers:
        original = layer.forward
        originals.append((layer, original))

        def wrapped(*args, _original=original, **kwargs):
            position_ids = kwargs.get("position_ids")
            if position_ids is None and len(args) > 2:
                position_ids = args[2]
            records.append(None if position_ids is None else position_ids.detach().clone())
            return _original(*args, **kwargs)

        layer.forward = wrapped
    try:
        yield records
    finally:
        for layer, original in originals:
            layer.forward = original


# --------------------------------------------------------------------------- #
#  Cache lengths                                                              #
# --------------------------------------------------------------------------- #
def test_prefill_cache_is_uniform_at_pruned_length():
    model = _build_model(uniform=True)
    out = _prefill(model)

    assert out.last_hidden_state.shape[:2] == (1, PRUNED_LEN)
    assert _cache_lengths(out.past_key_values) == [PRUNED_LEN] * 3


def test_decode_cache_is_uniform_at_pruned_length_plus_one():
    model = _build_model(uniform=True)
    out = _prefill(model)
    past_key_values, _ = _decode(model, out.past_key_values)

    assert _cache_lengths(past_key_values) == [PRUNED_LEN + 1] * 3


def test_max_cache_length_equals_pruned_length():
    """The memory win of pruning must apply to every layer, not just layers >= K."""
    model = _build_model(uniform=True)
    out = _prefill(model)

    lengths = _cache_lengths(out.past_key_values)
    assert max(lengths) == PRUNED_LEN
    assert max(lengths) < FULL_LEN
    assert sum(lengths) == 3 * PRUNED_LEN


def test_uniform_kv_cache_false_reproduces_mixed_lengths():
    """The opt-out must reproduce the historical numbers from issue #4."""
    model = _build_model(uniform=False)
    out = _prefill(model)
    assert _cache_lengths(out.past_key_values) == [FULL_LEN, PRUNED_LEN, PRUNED_LEN]

    past_key_values, _ = _decode(model, out.past_key_values)
    assert _cache_lengths(past_key_values) == [FULL_LEN + 1, PRUNED_LEN + 1, PRUNED_LEN + 1]


def test_uniform_kv_cache_none_keeps_the_fix():
    """``None`` from a YAML/JSON template must not silently disable the fix."""
    model = _build_model(uniform=None)
    out = _prefill(model)
    assert _cache_lengths(out.past_key_values) == [PRUNED_LEN] * 3


@pytest.mark.parametrize("value,disabled", [(False, True), (0, True), (0.0, True), (1, False)])
def test_uniform_kv_cache_switch_truthiness(value, disabled):
    model = _build_model(uniform=value)
    out = _prefill(model)
    if disabled:
        assert _cache_lengths(out.past_key_values) == [FULL_LEN, PRUNED_LEN, PRUNED_LEN]
    else:
        assert _cache_lengths(out.past_key_values) == [PRUNED_LEN] * 3


def test_uniform_kv_cache_non_bool_keeps_fix_and_warns(caplog):
    """A JSON/YAML string ``"false"`` must not disable the fix by truthiness."""
    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        model = _build_model(uniform="false")
        out = _prefill(model)
    assert _cache_lengths(out.past_key_values) == [PRUNED_LEN] * 3
    assert [r for r in caplog.records if "uniform_kv_cache" in r.getMessage()]


def test_prefill_logits_unchanged_by_switch():
    """Prefill numerics do not depend on the cache-length fix (parity with main)."""
    fixed = _build_model(uniform=True)
    legacy = _build_model(uniform=False)
    legacy.load_state_dict(fixed.state_dict())

    fixed_out = _prefill(fixed)
    legacy_out = _prefill(legacy)

    assert fixed_out.last_hidden_state.shape == legacy_out.last_hidden_state.shape
    assert torch.equal(fixed_out.last_hidden_state, legacy_out.last_hidden_state), (
        "prefill logits must not change: option A only rewrites the cache after "
        "the pruning math"
    )


def test_decode_runs_under_both_modes():
    """A decode step must not raise under either cache scheme (shapes/mask)."""
    for uniform in (True, False):
        model = _build_model(uniform=uniform)
        out = _prefill(model)
        past_key_values, decoded = _decode(model, out.past_key_values, steps=1)
        assert decoded[0].last_hidden_state.shape == (1, 1, 16)
        expected_past = PRUNED_LEN if uniform else FULL_LEN
        assert _cache_lengths(past_key_values)[0] == expected_past + 1


def test_prune_layer_above_one_only_slices_earlier_layers():
    """End-to-end version of the layer-range check (K=2, four layers)."""
    model = _build_model(uniform=True, num_layers=4, prune_layer=2)
    out = _prefill(model)
    assert _cache_lengths(out.past_key_values) == [PRUNED_LEN] * 4

    legacy = _build_model(uniform=False, num_layers=4, prune_layer=2)
    out = _prefill(legacy)
    assert _cache_lengths(out.past_key_values) == [FULL_LEN, FULL_LEN, PRUNED_LEN, PRUNED_LEN]


def test_decode_with_4d_attention_mask_after_pruned_prefill():
    """Issue #4's user-visible failure: no mask length fits both cache sizes.

    On base ``16473a3`` this raises ``ValueError: Attention mask should be of
    size (1, 1, 1, 120), but is torch.Size([1, 1, 1, 632])``: layer 0 has 632
    keys, layer 1 has 120, and the 4-D mask is built from layer 0's length.
    A 2-D mask never exposed it because ``_ASSUME_NO_PADDING`` drops it unless
    attention outputs are requested.
    """
    model = _build_model(uniform=True)
    out = _prefill(model)
    past_length = _cache_lengths(out.past_key_values)[0]
    # The mask a caller can only build once the cache lengths are consistent.
    attention_mask = torch.ones(1, past_length + 1, dtype=torch.long)

    with torch.no_grad():
        decoded = model(
            inputs_embeds=torch.zeros(1, 1, 16),
            attention_mask=attention_mask,
            past_key_values=out.past_key_values,
            use_cache=True,
            output_attentions=True,
        )
    assert decoded.last_hidden_state.shape == (1, 1, 16)
    assert decoded.attentions is not None and len(decoded.attentions) == 3
    assert all(attention.shape == (1, 2, 1, PRUNED_LEN + 1) for attention in decoded.attentions)


# --------------------------------------------------------------------------- #
#  Position continuity                                                        #
# --------------------------------------------------------------------------- #
def test_first_decode_continues_at_last_original_position_plus_one():
    model = _build_model(uniform=True)
    with _capture_positions(model) as records:
        out = _prefill(model)
    # Prefill still spans the original span; only the pruning layer's own
    # position_ids are the kept indices (checked indirectly by the cache shape).
    assert records[-1] is not None
    assert int(records[-1].max()) == FULL_LEN - 1
    assert model._dive_next_position_id == NEXT_POSITION

    with _capture_positions(model) as records:
        _decode(model, out.past_key_values, steps=1)
    assert records[0].tolist() == [[NEXT_POSITION]]


def test_subsequent_decode_positions_increment():
    model = _build_model(uniform=True)
    out = _prefill(model)
    past_key_values = out.past_key_values

    seen = []
    for _ in range(3):
        with _capture_positions(model) as records:
            with torch.no_grad():
                step = model(
                    inputs_embeds=torch.zeros(1, 1, 16),
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            past_key_values = step.past_key_values
        seen.append(int(records[0].item()))

    assert seen == [NEXT_POSITION, NEXT_POSITION + 1, NEXT_POSITION + 2]
    assert model._dive_next_position_id == NEXT_POSITION + 3


def test_explicit_position_ids_are_not_overridden():
    model = _build_model(uniform=True)
    out = _prefill(model)

    with _capture_positions(model) as records:
        with torch.no_grad():
            model(
                inputs_embeds=torch.zeros(1, 1, 16),
                position_ids=torch.tensor([[500]], dtype=torch.long),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
    assert records[0].tolist() == [[500]]


def test_explicit_position_ids_keep_the_store_in_sync():
    """Caller positions must update the hand-off, not leave it stale (n3)."""
    model = _build_model(uniform=True)
    out = _prefill(model)
    assert model._dive_next_position_id == NEXT_POSITION

    with torch.no_grad():
        step = model(
            inputs_embeds=torch.zeros(1, 1, 16),
            position_ids=torch.tensor([[500]], dtype=torch.long),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
    assert model._dive_next_position_id == 501

    with _capture_positions(model) as records:
        _decode(model, step.past_key_values, steps=1)
    assert records[0].tolist() == [[501]]


def test_position_state_resets_between_sequences():
    model = _build_model(uniform=True)
    out = _prefill(model)
    _decode(model, out.past_key_values, steps=1)
    assert model._dive_next_position_id == NEXT_POSITION + 1

    # A fresh sequence (no past cache) must start at position 0 again instead of
    # reusing the previous generation's position.
    with _capture_positions(model) as records:
        fresh = _prefill(model)
    # Layer 0 runs before the pruning layer, so it sees the full original span.
    assert records[0].tolist() == [list(range(FULL_LEN))]
    assert model._dive_next_position_id == NEXT_POSITION
    assert _cache_lengths(fresh.past_key_values) == [PRUNED_LEN] * 3


def test_position_state_is_reset_at_forward_start():
    model = _build_model(uniform=True)
    model._dive_next_position_id = 12345

    with _capture_positions(model) as records:
        _prefill(model)
    # The prefill's first layer sees positions starting at 0, not 12345.
    assert records[0] is not None
    assert int(records[0][0, 0].item()) == 0


def test_position_state_resets_before_non_pruning_sequence():
    """Deleting the reset must fail here: a baseline follow-up leaks positions."""
    model = _build_model(uniform=True)
    out = _prefill(model)
    _decode(model, out.past_key_values, steps=1)
    assert model._dive_next_position_id == NEXT_POSITION + 1

    # Eval scripts set ``DIVE_config = None`` for baseline runs; that path never
    # prunes, so it must not inherit the pruned generation's positions.
    model.config.DIVE_config = None
    with _capture_positions(model) as records:
        fresh = model(inputs_embeds=_prefill_embeds(6), use_cache=True)
    assert records[0].tolist() == [[0, 1, 2, 3, 4, 5]]
    assert model._dive_next_position_id is None

    with _capture_positions(model) as records:
        _decode(model, fresh.past_key_values, steps=1)
    assert records[0].tolist() == [[6]]


def test_no_position_warning_for_plain_cached_decoding(caplog):
    """Non-DIVE cached decoding is normal; it must not log the pruned warning."""
    model = _build_model(uniform=True)
    model.config.DIVE_config = None
    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        out = _prefill(model, length=5)
        _decode(model, out.past_key_values, steps=1)
    assert not [
        record
        for record in caplog.records
        if "no original position was recorded" in record.getMessage()
    ]


def test_no_position_warning_for_baseline_after_pruned_generation(caplog):
    """A reused instance must not warn after switching to a baseline config.

    The warning used to be gated on a sticky ``_dive_pruned_once`` flag, so this
    sequence - pruned generation, then ``DIVE_config = None``, then a fresh
    baseline prefill (which resets the hand-off) and a cached decode - logged a
    spurious warning even though a non-pruning model always uses the right axis.
    """
    model = _build_model(uniform=True)
    out = _prefill(model)
    _decode(model, out.past_key_values, steps=1)
    assert model._dive_next_position_id is not None

    model.config.DIVE_config = None
    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        baseline = _prefill(model, length=5)
        assert model._dive_next_position_id is None  # reset on the new sequence
        _decode(model, baseline.past_key_values, steps=1)
    assert not [
        record
        for record in caplog.records
        if "no original position was recorded" in record.getMessage()
    ], "a DIVE_config=None baseline cannot prune and must never warn"


def test_legacy_cache_without_recorded_position_warns(caplog):
    """A legacy cache handed to another instance cannot carry the hand-off.

    Legacy tuple caches are what ``forward`` returns by default, so reusing one
    across instances loses the position state; that fallback is documented and
    must still be surfaced (once per instance) instead of silently restarting
    the RoPE axis at the pruned cache length.
    """
    source = _build_model(uniform=True)
    out = _prefill(source)
    legacy_cache = out.past_key_values
    assert isinstance(legacy_cache, tuple)

    target = _build_model(uniform=True)
    target.load_state_dict(source.state_dict())
    assert target._dive_next_position_id is None

    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        _decode(target, legacy_cache, steps=1)
        warnings = [
            record
            for record in caplog.records
            if "no original position was recorded" in record.getMessage()
        ]
        assert len(warnings) == 1, "the fallback must warn once"
        assert "119" in warnings[0].getMessage(), (
            "the warning must name the cache length it falls back to"
        )
        # Once per instance: a second fallback step must not repeat the warning.
        caplog.clear()
        _decode(target, legacy_cache, steps=1)
    assert not [
        record
        for record in caplog.records
        if "no original position was recorded" in record.getMessage()
    ]


def test_uniform_kv_cache_false_ignores_recorded_position_state():
    """The opt-out keeps the historical cache-length positions, not the store."""
    model = _build_model(uniform=False)
    out = _prefill(model)
    assert model._dive_next_position_id is None

    # Even a manually planted hand-off must be ignored in parity mode.
    model._set_position_state(out.past_key_values, 500)
    with _capture_positions(model) as records:
        _decode(model, out.past_key_values, steps=1)
    assert records[0].tolist() == [[FULL_LEN]]


def test_position_state_travels_with_a_dynamic_cache():
    """A DynamicCache handed to another instance keeps the original axis (m4)."""
    source = _build_model(uniform=True)
    source._RETURN_DYNAMIC_CACHE = True
    out = _prefill(source)
    cache = out.past_key_values
    assert isinstance(cache, DynamicCache)
    assert getattr(cache, "_dive_next_position_id", None) == NEXT_POSITION

    target = _build_model(uniform=True)
    target.load_state_dict(source.state_dict())
    target._RETURN_DYNAMIC_CACHE = True
    assert target._dive_next_position_id is None

    with _capture_positions(target) as records:
        _decode(target, cache, steps=1)
    assert records[0].tolist() == [[NEXT_POSITION]], (
        "the cache-carried position must win over the target instance's empty state"
    )


# --------------------------------------------------------------------------- #
#  Chunked forwards                                                           #
# --------------------------------------------------------------------------- #
def test_chunked_forward_slices_only_the_current_portion():
    """Past tokens must survive; only current-forward entries are re-indexed."""
    model = _build_model(uniform=True)
    past, seq = 5, 10
    keep = torch.tensor([0, 3, 7], dtype=torch.long)
    total = past + seq

    def make_cache():
        cache = DynamicCache()
        for layer_idx in range(2):
            steps = torch.arange(total, dtype=torch.float32).view(1, 1, total, 1)
            cache.update(steps + layer_idx * 100, steps + layer_idx * 100, layer_idx)
        return cache

    cache = make_cache()
    returned = model._uniformize_past_key_values(cache, keep, past, seq, prune_layer=1)
    assert returned is cache
    # Layer 0 (before K): 5 untouched past entries + the 3 kept current ones.
    assert cache.key_cache[0].shape[2] == past + keep.numel()
    expected = list(range(past)) + [past + int(index) for index in keep]
    assert cache.key_cache[0].squeeze().tolist() == [float(index) for index in expected]
    assert cache.value_cache[0].squeeze().tolist() == [float(index) for index in expected]
    # Layer 1 is at/after K and is written with the pruned sequence later.
    assert cache.key_cache[1].shape[2] == total
    # seen_tokens follows layer 0's real length after slicing.
    assert cache.seen_tokens == past + keep.numel()


def test_chunked_prefill_prunes_and_continues_positions():
    """A chunk with the whole image span must prune, not raise (issue m1/M2).

    The first ``IMG_START`` text tokens are fed one at a time (``seq_length == 1``
    never prunes) so the image span arrives in a second forward with ``past > 0``;
    that forward needs the chunk-aware 4-D mask slice and chunk-relative
    ``image_token_start_index``. Base ``16473a3`` raises
    ``ValueError: Attention mask should be of size (1, 1, 84, 119), but is
    torch.Size([1, 1, 84, 84])`` here.
    """
    model = _build_model(
        uniform=True, img_start=0, text_length=TEXT_SUFFIX
    )
    embeds = _prefill_embeds()

    past_key_values = None
    with torch.no_grad():
        for index in range(IMG_START):
            out = model(
                inputs_embeds=embeds[:, index : index + 1],
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
    assert _cache_lengths(past_key_values) == [IMG_START] * 3

    with _capture_positions(model) as records:
        with torch.no_grad():
            out = model(
                inputs_embeds=embeds[:, IMG_START:],
                attention_mask=torch.ones(1, FULL_LEN, dtype=torch.long),
                past_key_values=past_key_values,
                use_cache=True,
            )
        # Layer 0 sees the absolute positions of the chunk.
        assert records[0].tolist() == [list(range(IMG_START, FULL_LEN))]
        # The pruning layer must re-index the kept chunk-local indices onto the
        # original axis: position_ids = keep_indices + past. Without the
        # ``+ past_key_values_length`` offset the suffix would start at IMG_LEN
        # (576) instead of IMG_START + IMG_LEN (611) and the kept visual tokens
        # would collide with the cached prefix positions.
        pruned_positions = records[1]
        assert pruned_positions.shape == (1, PRUNED_LEN - IMG_START)
        assert pruned_positions[0, -TEXT_SUFFIX:].tolist() == list(
            range(IMG_START + IMG_LEN, FULL_LEN)
        )
        assert int(pruned_positions[0, -TEXT_SUFFIX].item()) == IMG_START + IMG_LEN
        assert int(pruned_positions.min().item()) >= IMG_START
        assert int(pruned_positions.max().item()) == FULL_LEN - 1
        # The same kept indices are chunk-local 0..(IMG_LEN + TEXT_SUFFIX - 1).
        assert int(pruned_positions[0, -TEXT_SUFFIX].item() - IMG_START) == IMG_LEN
    # 35 cached prefix tokens + 64 kept visual tokens + 20 suffix tokens.
    assert _cache_lengths(out.past_key_values) == [PRUNED_LEN] * 3
    assert model._dive_next_position_id == NEXT_POSITION

    with _capture_positions(model) as records:
        past_key_values, _ = _decode(model, out.past_key_values, steps=1)
    assert records[0].tolist() == [[NEXT_POSITION]]
    assert _cache_lengths(past_key_values) == [PRUNED_LEN + 1] * 3


# --------------------------------------------------------------------------- #
#  Defensive cache handling                                                   #
# --------------------------------------------------------------------------- #
def test_unexpected_layer_length_is_skipped_with_warning(caplog):
    """Silent skips hide inconsistent caches; seen_tokens must follow layer 0."""
    model = _build_model(uniform=True)
    past, seq = 0, 5
    keep = torch.tensor([0, 2, 4], dtype=torch.long)
    cache = DynamicCache()
    # Layer 0 has an unexpected length (10) and must be skipped, layer 1 is
    # already at the pruned length and must not be touched either.
    cache.update(torch.zeros(1, 1, 10, 1), torch.zeros(1, 1, 10, 1), 0)
    cache.update(torch.zeros(1, 1, 3, 1), torch.zeros(1, 1, 3, 1), 1)

    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        model._uniformize_past_key_values(cache, keep, past, seq, prune_layer=2)

    assert cache.key_cache[0].shape[2] == 10, "skipped layer must be untouched"
    assert cache.key_cache[1].shape[2] == 3
    assert cache.seen_tokens == 10, "seen_tokens must come from layer 0, not arithmetic"
    assert [record for record in caplog.records if "could not slice" in record.getMessage()]


def test_legacy_tuple_cache_is_rebuilt_defensively():
    model = _build_model(uniform=True)
    past, seq = 2, 4
    keep = torch.tensor([1, 3], dtype=torch.long)
    total = past + seq
    values = torch.arange(total, dtype=torch.float32).view(1, 1, total, 1)
    legacy = ((values, values), (values + 10, values + 10))

    rebuilt = model._uniformize_past_key_values(legacy, keep, past, seq, prune_layer=1)
    assert isinstance(rebuilt, tuple) and len(rebuilt) == 2
    assert rebuilt[0][0].shape[2] == past + keep.numel()
    expected = list(range(past)) + [past + int(index) for index in keep]
    assert rebuilt[0][0].squeeze().tolist() == [float(index) for index in expected]
    # Entries at/after K are left for the pruning layer to write.
    assert rebuilt[1][0].shape[2] == total


def test_unsupported_cache_type_raises_clearly():
    model = _build_model(uniform=True)
    with pytest.raises(TypeError, match="uniform_kv_cache"):
        model._uniformize_past_key_values(
            object(), torch.tensor([0], dtype=torch.long), 0, 1, prune_layer=1
        )


# --------------------------------------------------------------------------- #
#  Generation smoke test                                                      #
# --------------------------------------------------------------------------- #
class _TinyDiveForCausalLM(GenerationMixin, torch.nn.Module):
    """Minimal LM head + ``prepare_inputs_for_generation`` for the ``generate`` smoke."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.lm_head = torch.nn.Linear(
            model.config.hidden_size, model.config.vocab_size, bias=False
        )
        self.config = model.config
        # No eos: a random tiny LM head can emit eos on the first step and stop
        # early, which made this test flaky. Length is pinned by max_new_tokens.
        self.generation_config = GenerationConfig(
            pad_token_id=0,
            eos_token_id=None,
            max_new_tokens=3,
            min_new_tokens=3,
            do_sample=False,
            use_cache=True,
        )
        self.main_input_name = "input_ids"
        self.device = torch.device("cpu")

    def can_generate(self):
        return True

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return CausalLMOutputWithPast(
            logits=self.lm_head(out.last_hidden_state),
            past_key_values=out.past_key_values,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, **kwargs
    ):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "use_cache": True,
        }


def test_generate_smoke_does_not_raise():
    model = _build_model(uniform=True)
    wrapped = _TinyDiveForCausalLM(model)
    input_ids = torch.randint(3, 60, (1, FULL_LEN))
    attention_mask = torch.ones_like(input_ids)

    generated = wrapped.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=3,
        do_sample=False,
    )
    assert generated.shape == (1, FULL_LEN + 3)
    assert generated.dtype == input_ids.dtype


# --------------------------------------------------------------------------- #
#  Real LlavaLlamaForCausalLM generate/prepare path                           #
# --------------------------------------------------------------------------- #
class _TinyLlavaDiveForCausalLM(LlavaLlamaForCausalLM):
    """Tiny LLaVA-shaped model that reuses the real generate/prepare methods.

    ``LlavaLlamaForCausalLM.generate`` (the images/inputs_embeds path) and
    ``LlavaLlamaForCausalLM.prepare_inputs_for_generation`` are the code paths the
    GPU validation exercises, so the tests below run the real implementations on
    tiny weights instead of a simplified wrapper. Only the module construction is
    replaced (no PreTrainedModel init, no vision tower).
    """

    def __init__(self, model):
        torch.nn.Module.__init__(self)
        self.config = model.config
        self.model = model
        self.lm_head = torch.nn.Linear(
            model.config.hidden_size, model.config.vocab_size, bias=False
        )
        self.generation_config = GenerationConfig(
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=None,
            max_new_tokens=2,
            min_new_tokens=2,
            do_sample=False,
            use_cache=True,
        )
        self.warnings_issued = {}

    def can_generate(self):
        return True

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
        return CausalLMOutputWithPast(
            logits=self.lm_head(out.last_hidden_state),
            past_key_values=out.past_key_values,
        )


def _spy_select_calls(model):
    calls = []
    original = model._select_tokens

    def spy(*args, **kwargs):
        calls.append(int(args[1].shape[1]))
        return original(*args, **kwargs)

    model._select_tokens = spy
    return calls


def _record_forwards(model):
    """Per-forward (sequence length, cache lengths) as seen by DIVE.forward."""
    records = []
    original = model.forward

    def forward(*args, **kwargs):
        out = original(*args, **kwargs)
        if kwargs.get("inputs_embeds") is not None:
            seq_length = kwargs["inputs_embeds"].shape[1]
        elif kwargs.get("input_ids") is not None:
            seq_length = kwargs["input_ids"].shape[1]
        else:
            seq_length = None
        records.append((seq_length, _cache_lengths(out.past_key_values)))
        return out

    model.forward = forward
    return records


@pytest.mark.parametrize("uniform", [True, False])
def test_llava_generate_prepare_path_does_not_reprune(uniform):
    """The real LLaVA generate path must decode 1 token at a time, never re-prune.

    GPU validation of ``dcd3bc6`` showed that with ``uniform_kv_cache=True`` the
    pruned cache is shorter than the token history, so
    ``prepare_inputs_for_generation`` used the cached length and resent the
    previous ids: the first decode forward had ``seq_length=2`` and re-entered the
    selector, crashing on the 576-token visual span. This reproduces the real
    ``LlavaLlamaForCausalLM.generate``/``prepare_inputs_for_generation`` path.
    """
    model = _build_model(uniform=uniform)
    harness = _TinyLlavaDiveForCausalLM(model)
    select_calls = _spy_select_calls(model)
    forwards = _record_forwards(model)

    input_ids = torch.randint(3, 60, (1, FULL_LEN))
    with _capture_positions(model) as positions:
        generated = harness.generate(
            inputs=input_ids,
            attention_mask=torch.ones(1, FULL_LEN, dtype=torch.long),
            max_new_tokens=3,
            min_new_tokens=3,
            do_sample=False,
        )

    # Prefill prunes exactly once; the two decode forwards must not re-enter.
    assert select_calls == [FULL_LEN], "selector must run on prefill only"
    assert len(forwards) == 3
    assert forwards[0][0] == FULL_LEN
    assert [record[0] for record in forwards[1:]] == [1, 1], (
        "decode forwards must carry a single new token, not re-sent cached ids"
    )

    if uniform:
        assert forwards[0][1] == [PRUNED_LEN] * 3
        assert [record[1] for record in forwards[1:]] == [
            [PRUNED_LEN + 1] * 3,
            [PRUNED_LEN + 2] * 3,
        ]
        # Layer 0 of each decode step sees the original RoPE axis.
        assert positions[3].tolist() == [[NEXT_POSITION]]
        assert positions[6].tolist() == [[NEXT_POSITION + 1]]
        assert model._dive_next_position_id == NEXT_POSITION + 2
    else:
        assert forwards[0][1] == [FULL_LEN, PRUNED_LEN, PRUNED_LEN]
        assert forwards[1][1] == [FULL_LEN + 1, PRUNED_LEN + 1, PRUNED_LEN + 1]

    # `inputs_embeds` generation returns the dummy BOS id plus the new tokens.
    assert generated.shape == (1, 1 + 3)


def test_llava_prepare_drops_already_cached_ids():
    """Focused check of ``LlavaLlamaForCausalLM.prepare_inputs_for_generation``."""
    model = _build_model(uniform=True)
    out = _prefill(model)
    harness = _TinyLlavaDiveForCausalLM(model)

    prepared = harness.prepare_inputs_for_generation(
        torch.ones(1, 2, dtype=torch.long),
        past_key_values=out.past_key_values,
        attention_mask=torch.ones(1, FULL_LEN + 1, dtype=torch.long),
    )
    assert prepared["input_ids"].shape == (1, 1), (
        "the already-cached dummy/generated id must be dropped using the model's "
        "original-position hand-off, not the shorter pruned cache length"
    )
    assert prepared["position_ids"].tolist() == [[NEXT_POSITION]]
    assert prepared["past_key_values"] is out.past_key_values


def test_decode_forward_does_not_reenter_selector():
    """A >1-token decode forward must not prune again (defensive DIVE guard)."""
    model = _build_model(uniform=True)
    out = _prefill(model)
    select_calls = _spy_select_calls(model)

    with torch.no_grad():
        decoded = model(
            inputs_embeds=torch.zeros(1, 2, 16),
            position_ids=torch.tensor([[NEXT_POSITION, NEXT_POSITION + 1]]),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
    assert select_calls == []
    assert _cache_lengths(decoded.past_key_values) == [PRUNED_LEN + 2] * 3


def test_text_only_forward_does_not_prune_when_span_absent():
    """A DIVE-configured model must not touch the selector without the image span."""
    model = _build_model(uniform=True)
    select_calls = _spy_select_calls(model)

    with torch.no_grad():
        out = model(inputs_embeds=_prefill_embeds(6), use_cache=True)
    assert select_calls == []
    assert _cache_lengths(out.past_key_values) == [6] * 3
