"""Shared, margin-safe synthetic inputs for the DIVE parity tests.

The fixtures in ``tests/parity/fixtures/dive_historical_fixtures.json`` are
retained indices produced by the historical implementation on the tensors built
here. They must survive being compared on a *different machine*, so the inputs
are engineered instead of random:

* every visual token inside a selection span is an **axis vector** ``e_k`` of a
  ``dim``-dimensional space (``dim == span length``), so image-to-image dot
  products are exactly ``0.0`` or ``1.0`` and no residual cross-talk accumulates
  in the greedy loop;
* the text tokens are all the same vector whose components are a **strictly
  decreasing ramp** (``0.9 .. 0.1``), so the text/image similarity of visual
  token ``k`` is exactly ``ramp[k] / ||ramp||`` and the top-k ordering has a gap
  of ``>= 7.8e-4`` between neighbours, i.e. ~4 orders of magnitude above the
  ~1e-7 float32 noise a different BLAS/``expf`` path can introduce;
* multi-crop layouts permute the basis index per crop, so each crop has its own
  ranking and a per-crop budget split is actually observable.

Together this makes the greedy trajectory depend only on comparisons of values
that are separated by far more than platform noise: the selected set is
reproducible, not merely "reproducible on the host that generated it". The
per-input perturbation test in ``test_dive_parity.py`` checks that property on
every run - if a future input change makes a case noise-sensitive, that test
fails instead of the fixtures silently rotting.

Note: the no-text cases cannot have separated first-step scores at all, because
``source_energy_raw`` is the squared norm of an already-normalised vector, i.e.
exactly ``1.0`` for every token. Those cases keep the axis-vector design (so the
tie is *exact* and ``argmax`` resolves it by index) and are excluded from the
perturbation check; see ``TIE_DEGENERATE_CASES``.
"""

DEFAULT_RATIO = 0.778
DEFAULT_IMAGE_TOKEN_START = 35
CROP_TOKEN_LENGTH = 576

# Multiplicative steps that are coprime with 576 = 2**6 * 3**2, one per crop.
_CROP_PERMUTATIONS = (5, 7, 11, 13, 17)

# Cases whose first selection step is an exact tie by construction.
TIE_DEGENERATE_CASES = ("next_2880_no_text_b320",)


def _ramp(length):
    """Strictly decreasing float32 ramp 0.9 .. 0.1 with ``length`` entries."""
    import torch

    if length == 1:
        return torch.tensor([0.9], dtype=torch.float32)
    step = 0.8 / float(length - 1)
    return torch.tensor(
        [0.9 - step * index for index in range(length)], dtype=torch.float32
    )


def crop_token_length(spec):
    return int(spec.get("crop_token_length", CROP_TOKEN_LENGTH))


def is_cropwise(spec):
    crop_len = crop_token_length(spec)
    img_len = int(spec["img_len"])
    return img_len > crop_len and img_len % crop_len == 0


def basis_dim(spec):
    """Hidden size of a fixture state: one axis per selectable visual token."""
    return crop_token_length(spec) if is_cropwise(spec) else int(spec["img_len"])


def make_fixture_state(spec):
    """Build the ``[1, seq_len, dim]`` hidden state a selector case uses.

    Row layout matches the eval path: ``prefix`` text rows, ``img_len`` visual
    rows (``image_token_start_index == prefix``), then ``text_suffix`` rows.
    """
    import torch

    prefix = int(spec["prefix"])
    img_len = int(spec["img_len"])
    suffix = int(spec["text_suffix"])
    crop_len = crop_token_length(spec)
    dim = basis_dim(spec)
    state = torch.zeros(prefix + img_len + suffix, dim, dtype=torch.float32)

    ramp = _ramp(dim)
    if prefix:
        state[:prefix] = ramp
    if suffix:
        state[prefix + img_len :] = ramp

    if is_cropwise(spec):
        n_crops = img_len // crop_len
        for crop in range(n_crops):
            step = _CROP_PERMUTATIONS[crop % len(_CROP_PERMUTATIONS)]
            offset = prefix + crop * crop_len
            for local in range(crop_len):
                state[offset + local, (local * step) % crop_len] = 1.0
    else:
        # Single selection span: one axis per token, in order.
        state[prefix : prefix + img_len] = torch.eye(img_len, dtype=torch.float32)

    return state.unsqueeze(0)


def perturb_state(state, magnitude=1e-5):
    """Deterministic relative perturbation used to certify score margins."""
    import torch

    dim = state.shape[-1]
    index = torch.arange(state.numel(), dtype=torch.int64)
    sign = torch.where(index % 2 == 0, 1.0, -1.0).to(torch.float32)
    pattern = ((index * 37) % 101).to(torch.float32) / 101.0
    noise = (sign * pattern).reshape(state.shape) * magnitude
    return state + noise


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


def make_tiny_model_state(seq_len, hidden_dim, seed=7):
    """Deterministic non-degenerate state for forward-path tests.

    Forward tests only assert shapes, cache lengths and determinism inside one
    process, so they do not need (and are not sensitive to) margin engineering.
    """
    import torch

    rows = torch.arange(seq_len, dtype=torch.int64).unsqueeze(1)
    cols = torch.arange(hidden_dim, dtype=torch.int64).unsqueeze(0)
    base = (rows * 37 + cols * 101 + seed * 17) % 997
    scale = (rows * 29 + seed * 7) % 101 + 1
    values = base.to(torch.float32) / 997.0
    return (values * (scale.to(torch.float32) / 101.0)).unsqueeze(0)


# --------------------------------------------------------------------------- #
#  Selection cases                                                            #
#                                                                             #
#  kind: "global"   -> single-span TRACE-35 selection                         #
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
#  Crafted retention orders, a task-alignment map with a dominant anchor and a  #
#  decreasing background (gaps >= 1e-3), and explicit support values, so the    #
#  swap path, its budget upper-bound gate and the neighbour limits are all      #
#  covered without relying on float noise.                                      #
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
    seed = int(spec["seed"])

    # Decreasing background with a 1e-3 step and a dominant anchor.
    align = (_ramp(img_len) + 0.1) * (1.0 + 0.001 * float(seed))
    align[anchor] = 4.0

    selected_order = torch.arange(
        retained_start, retained_start + keep_count, dtype=torch.int64
    )
    retained_local = selected_order.sort().values.clone()
    support = torch.tensor(float(spec["support"]), dtype=torch.float32)
    return retained_local, selected_order, align, support, img_len, keep_count
