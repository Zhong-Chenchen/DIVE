"""CPU parity tests for the DIVE paper path (DIVE-35 / TRACE-35 crop-wise).

Two layers of evidence:

1. ``test_*_match_historical`` compare retained indices against golden fixtures
   produced by the historical DART implementation
   (``llava/model/language_model/trace/dive.py``). Provenance and regeneration
   steps are in ``tests/parity/README.md``.
2. structural tests cover token budgets, index validity, the crop-wise budget
   split, the fallback dispatch, and the forward-path shape/mask/cache
   behavior. Nothing here needs a GPU or model weights.
"""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="DIVE parity tests require CPU torch")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.parity import dive_parity_common as common  # noqa: E402
from llava.model.language_model.configuration_llama import LlamaConfig  # noqa: E402
from llava.model.language_model.dive import DIVE  # noqa: E402
from llava.model.language_model.dive.utils import compute_keep_count  # noqa: E402

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "dive_historical_fixtures.json"

TINY_CONFIG = dict(
    vocab_size=64,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    max_position_embeddings=4096,
)


def _tiny_config():
    return LlamaConfig(**TINY_CONFIG)


@pytest.fixture(scope="module")
def fixtures():
    with open(FIXTURE_PATH, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def selector():
    """DIVE instance whose selection helpers are usable without building layers."""
    return DIVE.__new__(DIVE)


def _select(model, spec, config_attr="DIVE_config"):
    state = common.make_state(spec)
    config = _tiny_config()
    common.attach_config(
        config,
        common.make_dive_config(spec),
        text_length=int(spec["prefix"]) + int(spec["text_suffix"]),
        config_attr=(config_attr,),
    )
    return model._select_tokens(config, state)


# --------------------------------------------------------------------------- #
#  1. Golden fixtures from the historical implementation                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", sorted(common.SELECT_CASES))
def test_selected_indices_match_historical(case, fixtures, selector):
    fixture = fixtures["select"][case]
    assert fixture["spec"] == common.SELECT_CASES[case], "fixture spec drifted from test spec"
    expected = torch.tensor(fixture["selected"], dtype=torch.long)
    selected = _select(selector, fixture["spec"])
    assert torch.equal(selected, expected), (
        f"{case}: retained indices differ from the historical DIVE(TRACE35) path"
    )


@pytest.mark.parametrize("case", sorted(common.HALO_CASES))
def test_semantic_halo_repair_matches_historical(case, fixtures, selector):
    fixture = fixtures["halo"][case]
    assert fixture["spec"] == common.HALO_CASES[case]
    (
        retained_local,
        selected_order,
        task_align,
        support,
        img_len,
        keep_count,
    ) = common.make_halo_inputs(fixture["spec"])
    repaired, swaps, gate_open, support_value = selector._semantic_halo_repair(
        retained_local, selected_order, task_align, support, img_len, keep_count
    )
    assert [int(x) for x in repaired.tolist()] == fixture["retained"]
    assert int(swaps) == fixture["swaps"]
    assert bool(gate_open) == fixture["gate_open"]
    assert pytest.approx(float(support_value)) == fixture["support"]


# --------------------------------------------------------------------------- #
#  2. Structural properties of the selection contract                          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "case,budget", [("llava15_576_b64", 64), ("llava15_576_b128", 128), ("llava15_576_b192", 192)]
)
def test_576_keeps_requested_token_count(case, budget, selector):
    spec = common.SELECT_CASES[case]
    selected = _select(selector, spec)
    img_start = spec["prefix"]
    assert selected.numel() == budget
    assert selected.numel() == compute_keep_count(budget, spec["img_len"], common.DEFAULT_RATIO)
    assert bool((selected >= img_start).all())
    assert bool((selected < img_start + spec["img_len"]).all())


@pytest.mark.parametrize("case", sorted(common.SELECT_CASES))
def test_selected_indices_are_sorted_unique_and_in_range(case, selector):
    spec = common.SELECT_CASES[case]
    selected = _select(selector, spec)
    img_start = spec["prefix"]
    assert torch.equal(selected, selected.sort().values), "keep indices must be ascending"
    assert selected.unique().numel() == selected.numel(), "keep indices must be unique"
    assert bool((selected >= img_start).all())
    assert bool((selected < img_start + spec["img_len"]).all())


@pytest.mark.parametrize("case", sorted(common.SELECT_CASES))
def test_budget_is_respected_for_every_case(case, selector):
    spec = common.SELECT_CASES[case]
    selected = _select(selector, spec)
    expected = compute_keep_count(
        int(spec["max_num_trunction"]), int(spec["img_len"]), common.DEFAULT_RATIO
    )
    assert selected.numel() == expected


@pytest.mark.parametrize(
    "case,expected_per_crop",
    [
        ("next_2880_b160", [32, 32, 32, 32, 32]),
        ("next_2880_b320", [64, 64, 64, 64, 64]),
        ("next_2880_b640", [128, 128, 128, 128, 128]),
        ("next_2880_b322_remainder", [65, 65, 64, 64, 64]),
        ("next_1152_b128_two_crops", [64, 64]),
    ],
)
def test_cropwise_budget_split(case, expected_per_crop, selector):
    spec = common.SELECT_CASES[case]
    selected = _select(selector, spec)
    img_start = spec["prefix"]
    crop_len = common.make_dive_config(spec).get("crop_token_length", 576)
    local = (selected - img_start).tolist()
    per_crop = [0] * len(expected_per_crop)
    for index in local:
        per_crop[index // crop_len] += 1
    assert per_crop == expected_per_crop
    assert len(local) == sum(expected_per_crop)


def test_single_crop_layout_uses_trace35_fallback(selector):
    spec = common.SELECT_CASES["llava15_576_b64"]
    calls = []
    original = selector._select_tokens_global

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    selector._select_tokens_global = spy
    try:
        cropped = _select(selector, spec)
    finally:
        selector._select_tokens_global = original
    assert len(calls) == 1, "single 576-token crop must delegate to the TRACE-35 fallback"
    assert torch.equal(cropped, _select(selector, spec))


def test_non_crop_multiple_layout_uses_trace35_fallback(selector):
    spec = common.SELECT_CASES["ragged_1000_b64"]
    calls = []
    original = selector._select_tokens_global

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    selector._select_tokens_global = spy
    try:
        _select(selector, spec)
    finally:
        selector._select_tokens_global = original
    assert len(calls) == 1


def test_crop_wise_opt_out_matches_global_path(selector):
    spec = common.SELECT_CASES["next_2880_b320"]
    text_length = int(spec["prefix"]) + int(spec["text_suffix"])
    state = common.make_state(spec)

    cropwise_config = _tiny_config()
    common.attach_config(
        cropwise_config, common.make_dive_config(spec), text_length=text_length
    )

    opt_out = common.make_dive_config(spec)
    opt_out["crop_wise"] = False
    global_config = _tiny_config()
    global_config.DIVE_config = opt_out
    global_config.text_length = text_length

    cropwise = selector._select_tokens(cropwise_config, state)
    disabled = selector._select_tokens(global_config, state)
    explicit_global = selector._select_tokens_global(global_config, state)
    assert torch.equal(disabled, explicit_global)
    assert not torch.equal(cropwise, disabled), "crop-wise selection must differ from single-span"


def test_keep_indices_layout(selector):
    img_start, img_len, suffix = 35, 576, 20
    seq_len = img_start + img_len + suffix
    retained = torch.tensor([40, 100, 300], dtype=torch.long)
    keep = selector._build_keep_indices(
        img_start, img_len, seq_len, retained, torch.device("cpu")
    )
    expected = torch.cat(
        [
            torch.arange(img_start),
            retained,
            torch.arange(img_start + img_len, seq_len),
        ]
    )
    assert torch.equal(keep, expected)
    assert torch.equal(keep.sort().values, keep)


def test_compute_keep_count_budget_semantics():
    assert compute_keep_count(64, 576, 0.778) == 64
    assert compute_keep_count(288, 2880, 0.778) == 288
    assert compute_keep_count(0, 576, 0.778) == int(576 * (1.0 - 0.778))
    assert compute_keep_count(9000, 576, 0.778) == 576


# --------------------------------------------------------------------------- #
#  3. Forward path: shapes, masks, cache                                       #
# --------------------------------------------------------------------------- #
def _tiny_model(img_len, budget, img_start=35, text_suffix=20, num_layers=2):
    config = _tiny_config()
    config.DIVE_config = {
        "K": 1,
        "image_token_start_index": img_start,
        "image_token_length": img_len,
        "max_num_trunction": budget,
        "reduction_ratio": common.DEFAULT_RATIO,
        "pivot_image_token": 4,
        "pivot_text_token": 4,
    }
    config.text_length = img_start + text_suffix
    config.num_hidden_layers = num_layers
    model = DIVE(config).eval()
    return model


def _forward_inputs(img_len, img_start=35, text_suffix=20, hidden_dim=16, seed=7):
    spec = {
        "prefix": img_start,
        "img_len": img_len,
        "text_suffix": text_suffix,
        "seed": seed,
        "hidden_dim": hidden_dim,
    }
    return common.make_state(spec)


@pytest.mark.parametrize("img_len,budget", [(576, 64), (576, 128), (576, 192)])
def test_forward_prunes_single_crop_span(img_len, budget):
    img_start, text_suffix = 35, 20
    model = _tiny_model(img_len, budget)
    inputs_embeds = _forward_inputs(img_len)
    out = model(inputs_embeds=inputs_embeds, use_cache=True)
    expected_len = img_start + budget + text_suffix
    assert out.last_hidden_state.shape[:2] == (1, expected_len)
    assert out.last_hidden_state.shape[2] == inputs_embeds.shape[2]
    # The pruning layer and everything after it cache the pruned sequence;
    # earlier layers keep the full prefill length (historical DIVE behavior).
    assert out.past_key_values[-1][0].shape[2] == expected_len
    assert out.past_key_values[0][0].shape[2] == inputs_embeds.shape[1]


def test_forward_cropwise_multicrop_span():
    img_len, budget = 2880, 320
    img_start, text_suffix = 35, 20
    model = _tiny_model(img_len, budget)
    inputs_embeds = _forward_inputs(img_len)
    out = model(inputs_embeds=inputs_embeds, use_cache=True)
    expected_len = img_start + budget + text_suffix
    assert out.last_hidden_state.shape[:2] == (1, expected_len)
    assert out.past_key_values[-1][0].shape[2] == expected_len


def test_forward_2d_attention_mask_matches_none():
    img_len, budget = 576, 64
    model = _tiny_model(img_len, budget)
    inputs_embeds = _forward_inputs(img_len)
    seq_len = inputs_embeds.shape[1]
    with_mask = model(
        inputs_embeds=inputs_embeds,
        attention_mask=torch.ones(1, seq_len, dtype=torch.long),
        use_cache=False,
    )
    without_mask = model(inputs_embeds=inputs_embeds, use_cache=False)
    assert torch.equal(with_mask.last_hidden_state, without_mask.last_hidden_state)


def test_forward_is_deterministic_across_calls():
    img_len, budget = 1152, 128
    model = _tiny_model(img_len, budget)
    inputs_embeds = _forward_inputs(img_len)
    first = model(inputs_embeds=inputs_embeds, use_cache=False).last_hidden_state
    second = model(inputs_embeds=inputs_embeds, use_cache=False).last_hidden_state
    assert torch.equal(first, second)


def test_forward_without_pruning_config_keeps_sequence():
    img_len, budget = 576, 64
    model = _tiny_model(img_len, budget)
    model.config.DIVE_config = None
    inputs_embeds = _forward_inputs(img_len)
    out = model(inputs_embeds=inputs_embeds, use_cache=False)
    assert out.last_hidden_state.shape[1] == inputs_embeds.shape[1]
