"""Shared, bit-reproducible synthetic inputs for DIVE parity tests.

The fixtures in ``tests/parity/fixtures/dive_historical_fixtures.json`` are
produced by running the historical DART implementation
(``llava/model/language_model/trace/dive.py``, ``DIVE(TRACE35)``) on exactly the
tensors built here. To keep the inputs identical on both machines without
committing tensors, every value is produced with integer arithmetic followed by
a single IEEE-754 float32 division and multiplication. Those operations are
correctly rounded, so the same code path yields the same bits on any CPU.

Do not replace this with ``torch.randn``: the generator sequence is not part of
the parity contract and would silently break the fixtures.
"""

DEFAULT_RATIO = 0.778
DEFAULT_IMAGE_TOKEN_START = 35
HIDDEN_DIM = 8


def _pattern(num_rows, dim, seed):
    """Deterministic float32 pattern tensor of shape ``(num_rows, dim)``.

    ``value[r, c] = ((37 r + 101 c + 17 seed) % 997) / 997 * (((29 r + 7 seed) % 101 + 1) / 101)``
    """
    import torch

    rows = torch.arange(num_rows, dtype=torch.int64).unsqueeze(1)
    cols = torch.arange(dim, dtype=torch.int64).unsqueeze(0)
    base = (rows * 37 + cols * 101 + seed * 17) % 997
    scale = (rows * 29 + seed * 7) % 101 + 1
    values = base.to(torch.float32) / 997.0
    return values * (scale.to(torch.float32) / 101.0)


def make_state(spec):
    """Build the ``[1, seq_len, hidden]`` hidden state a selector case uses.

    Row layout matches the eval path: ``prefix`` text rows, ``img_len`` visual
    rows (``image_token_start_index == prefix``), then ``text_suffix`` rows.
    """
    import torch

    prefix = int(spec["prefix"])
    img_len = int(spec["img_len"])
    suffix = int(spec["text_suffix"])
    dim = int(spec.get("hidden_dim", HIDDEN_DIM))
    state = _pattern(prefix + img_len + suffix, dim, int(spec["seed"]))
    return state.unsqueeze(0).to(torch.float32)


def make_dive_config(spec):
    """``DIVE_config`` dict for one case, using the historical eval keys."""
    dive_config = {
        "K": int(spec.get("prune_layer", 1)),
        "image_token_start_index": int(spec["prefix"]),
        "image_token_length": int(spec["img_len"]),
        "max_num_trunction": int(spec["max_num_trunction"]),
        "reduction_ratio": float(spec.get("reduction_ratio", DEFAULT_RATIO)),
        "pivot_image_token": 4,
        "pivot_text_token": 4,
    }
    if "crop_token_length" in spec:
        dive_config["crop_token_length"] = int(spec["crop_token_length"])
    return dive_config


def attach_config(config, dive_config, text_length, config_attr=("DIVE_config",)):
    """Attach the same selector config under the given attribute names."""
    for name in config_attr:
        setattr(config, name, dive_config)
    config.text_length = int(text_length)
    return config


# --------------------------------------------------------------------------- #
#  Selection cases                                                            #
#                                                                             #
#  kind: "global"  -> single-span TRACE-35 selection                          #
#        "cropwise" -> paper DIVE crop-wise selection                         #
#  path: which selector the paper implementation reaches, for documentation.  #
# --------------------------------------------------------------------------- #
SELECT_CASES = {
    "llava15_576_b64": {
        "kind": "global",
        "path": "single 576-token crop -> TRACE35 square-grid materialized selector",
        "img_len": 576,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 64,
        "seed": 11,
    },
    "llava15_576_b128": {
        "kind": "global",
        "path": "single 576-token crop -> TRACE35 square-grid materialized selector",
        "img_len": 576,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 128,
        "seed": 12,
    },
    "llava15_576_b192": {
        "kind": "global",
        "path": "single 576-token crop -> TRACE35 square-grid materialized selector",
        "img_len": 576,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 192,
        "seed": 13,
    },
    "llava15_576_b64_long_text": {
        "kind": "global",
        "path": "single crop with long text suffix -> exact task refresh every step",
        "img_len": 576,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 120,
        "max_num_trunction": 64,
        "seed": 14,
    },
    "next_2880_b160": {
        "kind": "cropwise",
        "path": "5 x 576 crops, 32 tokens per crop",
        "img_len": 2880,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 160,
        "seed": 21,
    },
    "next_2880_b320": {
        "kind": "cropwise",
        "path": "5 x 576 crops, 64 tokens per crop",
        "img_len": 2880,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 320,
        "seed": 22,
    },
    "next_2880_b640": {
        "kind": "cropwise",
        "path": "5 x 576 crops, 128 tokens per crop",
        "img_len": 2880,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 640,
        "seed": 23,
    },
    "next_2880_b322_remainder": {
        "kind": "cropwise",
        "path": "5 x 576 crops, uneven split (65/65/64/64/64)",
        "img_len": 2880,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 322,
        "seed": 24,
    },
    "next_1152_b128_two_crops": {
        "kind": "cropwise",
        "path": "2 x 576 crops, 64 tokens per crop",
        "img_len": 1152,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 128,
        "seed": 25,
    },
    "next_2880_no_text_b320": {
        "kind": "cropwise",
        "path": "5 x 576 crops without any text token -> source-only selector",
        "img_len": 2880,
        "prefix": 0,
        "text_suffix": 0,
        "max_num_trunction": 320,
        "seed": 26,
    },
    "ragged_1000_b64": {
        "kind": "global",
        "path": "not a whole number of crops -> TRACE35 no-dump fallback",
        "img_len": 1000,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 64,
        "seed": 31,
    },
    "square_1024_b128": {
        "kind": "global",
        "path": "non-crop multiple square grid -> TRACE35 materialized fallback",
        "img_len": 1024,
        "prefix": DEFAULT_IMAGE_TOKEN_START,
        "text_suffix": 20,
        "max_num_trunction": 128,
        "seed": 32,
    },
}


# --------------------------------------------------------------------------- #
#  Semantic halo-repair cases                                                 #
#                                                                             #
#  Crafted retention orders and task-alignment maps so the swap path, its     #
#  budget upper-bound gate and the neighbor-count limits are all covered.     #
# --------------------------------------------------------------------------- #
HALO_CASES = {
    "halo_multi_swap_576_k192": {
        "img_len": 576,
        "keep_count": 192,
        "anchor": 100,
        "support": 144.0,
        "retained_start": 384,
        "seed": 41,
    },
    "halo_corner_anchor_576_k192": {
        "img_len": 576,
        "keep_count": 192,
        "anchor": 0,
        "support": 144.0,
        "retained_start": 256,
        "seed": 42,
    },
    "halo_gate_closed_low_support": {
        "img_len": 576,
        "keep_count": 192,
        "anchor": 100,
        "support": 10.0,
        "retained_start": 384,
        "seed": 43,
    },
    "halo_gate_closed_budget_upper_bound": {
        "img_len": 576,
        "keep_count": 192,
        "anchor": 100,
        "support": 600.0,
        "retained_start": 384,
        "seed": 44,
    },
    "halo_non_square_1000_k192": {
        "img_len": 1000,
        "keep_count": 192,
        "anchor": 100,
        "support": 144.0,
        "retained_start": 800,
        "seed": 45,
    },
    "halo_keep_count_one": {
        "img_len": 576,
        "keep_count": 1,
        "anchor": 100,
        "support": 144.0,
        "retained_start": 575,
        "seed": 46,
    },
}


def make_halo_inputs(spec):
    """Build (retained_local, selected_order, task_align, support, img_len, keep)."""
    import torch

    img_len = int(spec["img_len"])
    keep_count = int(spec["keep_count"])
    anchor = int(spec["anchor"])
    retained_start = int(spec["retained_start"])

    align = _pattern(img_len, 1, int(spec["seed"])).flatten() * 0.1
    align[anchor] = 4.0

    selected_order = torch.arange(
        retained_start, retained_start + keep_count, dtype=torch.int64
    )
    retained_local = selected_order.sort().values.clone()
    support = torch.tensor(float(spec["support"]), dtype=torch.float32)
    return retained_local, selected_order, align, support, img_len, keep_count
