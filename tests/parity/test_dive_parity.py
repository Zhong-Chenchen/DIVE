"""CPU parity tests for the DIVE paper path (DIVE-35 / TRACE-35 crop-wise).

Two layers of evidence:

1. ``test_*_match_historical`` compare retained indices against golden fixtures
   produced by a reference DART implementation
   (``llava/model/language_model/trace/dive.py``). Provenance and regeneration
   steps are in ``tests/parity/README.md``. The fixture inputs are engineered so
   the compared values are separated by ~1e-4 (see ``dive_parity_common.py``),
   which is what makes the goldens portable; ``test_selection_is_stable_*``
   re-checks that margin on every run instead of trusting the claim.
2. structural tests cover token budgets, index validity, the crop-wise budget
   split, fallback dispatch, the ``crop_wise`` opt-out semantics, the engaging
   log line, profile fields, and the forward-path shape/mask/cache behavior.

Nothing here needs a GPU, model weights or datasets.
"""

import json
import logging
import platform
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
DIVE_LOGGER = "llava.model.language_model.dive.dive"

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


@pytest.fixture()
def selector():
    """DIVE instance whose selection helpers are usable without building layers."""
    return DIVE.__new__(DIVE)


def _config_for(spec, **overrides):
    config = _tiny_config()
    dive_config = common.make_dive_config(spec)
    dive_config.update(overrides)
    common.attach_config(
        config,
        dive_config,
        text_length=int(spec["prefix"]) + int(spec["text_suffix"]),
    )
    return config


def _select(model, spec, state=None, **overrides):
    state = common.make_fixture_state(spec) if state is None else state
    return model._select_tokens(_config_for(spec, **overrides), state)


# --------------------------------------------------------------------------- #
#  1. Golden fixtures from the reference implementation                        #
# --------------------------------------------------------------------------- #
def test_fixture_provenance_is_portable(fixtures):
    meta = fixtures["meta"]
    assert meta["impl_class"] == "DIVE"
    assert "TRACE35" in meta["class_mro"], "fixtures must come from DIVE(TRACE35)"
    assert meta["source_sha256"].get("dive.py"), "fixture must pin the reference source"
    blob = json.dumps(fixtures)
    for marker in ("/home/", "/Users/", "\\\\Users\\\\"):
        assert marker not in blob, f"fixture leaks an absolute host path: {marker}"
    # Recorded host fields are provenance only, never a gate on the assertions.
    assert "platform" in meta and "torch" in meta


@pytest.mark.parametrize("case", sorted(common.SELECT_CASES))
def test_selected_indices_match_historical(case, fixtures, selector):
    fixture = fixtures["select"][case]
    assert fixture["spec"] == common.SELECT_CASES[case], "fixture spec drifted from test spec"
    expected = torch.tensor(fixture["selected"], dtype=torch.long)
    selected = _select(selector, fixture["spec"])
    assert torch.equal(selected, expected), (
        f"{case}: retained indices differ from the reference DIVE(TRACE35) path "
        f"(host {platform.platform()}, torch {torch.__version__})"
    )


@pytest.mark.parametrize(
    "case", [c for c in sorted(common.SELECT_CASES) if c not in common.TIE_DEGENERATE_CASES]
)
def test_selection_is_stable_under_input_perturbation(case, selector):
    """The goldens must be worth comparing on another machine.

    Each fixture input is perturbed by 1e-6 and 1e-5 relative - orders of
    magnitude above the ~1e-7 float noise a different BLAS/expf can introduce -
    and the selected set must not move. This is the property that makes the
    stored indices meaningful off the host that generated them.
    """
    spec = common.SELECT_CASES[case]
    state = common.make_fixture_state(spec)
    baseline = _select(selector, spec, state=state)
    for magnitude in (1e-6, 1e-5):
        perturbed = _select(
            selector, spec, state=common.perturb_state(state, magnitude)
        )
        assert torch.equal(baseline, perturbed), (
            f"{case}: selection moves under a {magnitude:g} perturbation, so the "
            "fixture is host-sensitive"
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
    "case,budget",
    [("llava15_576_b64", 64), ("llava15_576_b128", 128), ("llava15_576_b192", 192)],
)
def test_576_keeps_requested_token_count(case, budget, selector):
    spec = common.SELECT_CASES[case]
    selected = _select(selector, spec)
    img_start = spec["prefix"]
    assert selected.numel() == budget
    assert selected.numel() == compute_keep_count(
        budget, spec["img_len"], common.DEFAULT_RATIO
    )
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
    crop_len = common.crop_token_length(spec)
    local = (selected - img_start).tolist()
    per_crop = [0] * len(expected_per_crop)
    for index in local:
        per_crop[index // crop_len] += 1
    assert per_crop == expected_per_crop
    assert len(local) == sum(expected_per_crop)


def test_cropwise_equals_per_crop_reference(selector):
    """Crop-wise selection must equal independent per-crop single-span selection."""
    spec = common.SELECT_CASES["next_2880_b322_remainder"]
    state = common.make_fixture_state(spec)
    cropwise = _select(selector, spec, state=state)

    img_len = int(spec["img_len"])
    crop_len = common.crop_token_length(spec)
    img_start = int(spec["prefix"])
    keep_total = compute_keep_count(int(spec["max_num_trunction"]), img_len, common.DEFAULT_RATIO)
    base_keep, remainder = divmod(int(keep_total), img_len // crop_len)

    text_prefix = state[:, :img_start]
    text_suffix = state[:, img_start + img_len :]
    chunks = []
    for crop in range(img_len // crop_len):
        crop_keep = min(base_keep + (1 if crop < remainder else 0), crop_len)
        crop_spec = dict(spec)
        crop_spec["img_len"] = crop_len
        crop_spec["max_num_trunction"] = crop_keep
        crop_state = torch.cat(
            [text_prefix, state[:, img_start + crop * crop_len : img_start + (crop + 1) * crop_len], text_suffix],
            dim=1,
        )
        chunks.append(_select(selector, crop_spec, state=crop_state) + crop * crop_len)
    assert torch.equal(cropwise, torch.cat(chunks))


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
    state = common.make_fixture_state(spec)

    cropwise = _select(selector, spec, state=state)
    disabled = _select(selector, spec, state=state, crop_wise=False)
    explicit_global = selector._select_tokens_global(
        _config_for(spec, crop_wise=False), state
    )
    assert torch.equal(disabled, explicit_global)
    assert not torch.equal(cropwise, disabled), "crop-wise selection must differ from single-span"


def test_crop_wise_none_keeps_paper_path(selector):
    """A ``None`` value (e.g. from a YAML/JSON template) must not disable the paper path."""
    spec = common.SELECT_CASES["next_2880_b320"]
    state = common.make_fixture_state(spec)
    default = _select(selector, spec, state=state)
    explicit_none = _select(selector, spec, state=state, crop_wise=None)
    assert torch.equal(default, explicit_none)


def test_materialized_and_no_dump_selectors_agree(selector):
    spec = common.SELECT_CASES["llava15_576_b64"]
    state = common.make_fixture_state(spec)
    config = _config_for(spec)
    assert torch.equal(
        selector._select_tokens_full(config, state),
        selector._select_tokens_no_dump(config, state),
    )


def test_cropwise_logs_once_when_engaged(selector, caplog):
    multi = common.SELECT_CASES["next_2880_b320"]
    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        _select(selector, multi)
    engaged = [r for r in caplog.records if "crop-wise" in r.getMessage()]
    assert len(engaged) == 1, "engaging crop-wise selection must log once"
    message = engaged[0].getMessage()
    assert "5 crops" in message and "576" in message

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        _select(selector, multi)
    assert not [r for r in caplog.records if "crop-wise" in r.getMessage()], (
        "the notice must not repeat for the same model instance"
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=DIVE_LOGGER):
        _select(selector, common.SELECT_CASES["llava15_576_b64"])
    assert not [r for r in caplog.records if "crop-wise" in r.getMessage()], (
        "single-crop runs must not log the crop-wise notice"
    )


def test_profile_reports_per_crop_support(selector):
    spec = common.SELECT_CASES["next_2880_b320"]
    state = common.make_fixture_state(spec)
    selector._select_tokens(
        _config_for(spec, profile_selector=True), state
    )
    profile = selector.last_selector_profile
    assert profile["crop_wise"] is True
    assert profile["num_crops"] == 5
    per_crop = profile["semantic_support_per_crop"]
    assert len(per_crop) == 5
    assert profile["semantic_support"] == max(per_crop)
    assert profile["semantic_support_statistic"] == "max_over_crops"

    selector._select_tokens(
        _config_for(common.SELECT_CASES["llava15_576_b64"], profile_selector=True),
        common.make_fixture_state(common.SELECT_CASES["llava15_576_b64"]),
    )
    global_profile = selector.last_selector_profile
    assert global_profile["semantic_support_per_crop"] == [
        global_profile["semantic_support"]
    ]
    assert global_profile["semantic_support_statistic"] == "single_span"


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
    return DIVE(config).eval()


def _forward_inputs(img_len, img_start=35, text_suffix=20, hidden_dim=16):
    return common.make_tiny_model_state(img_start + img_len + text_suffix, hidden_dim)


@pytest.mark.parametrize("img_len,budget", [(576, 64), (576, 128), (576, 192)])
def test_forward_prunes_single_crop_span(img_len, budget):
    img_start, text_suffix = 35, 20
    model = _tiny_model(img_len, budget)
    inputs_embeds = _forward_inputs(img_len)
    out = model(inputs_embeds=inputs_embeds, use_cache=True)
    expected_len = img_start + budget + text_suffix
    assert out.last_hidden_state.shape[:2] == (1, expected_len)
    assert out.last_hidden_state.shape[2] == inputs_embeds.shape[2]
    # Issue #4 option A: every layer now caches the pruned sequence. The
    # historical mixed lengths [631, 119, ...] are only reachable with
    # uniform_kv_cache=False; tests/parity/test_dive_kv_cache.py covers both.
    assert out.past_key_values[-1][0].shape[2] == expected_len
    assert [cache[0].shape[2] for cache in out.past_key_values] == [expected_len] * 2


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
