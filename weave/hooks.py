"""Hook integration at the repository DIVE prune point.

Insertion point
---------------
DIVE prunes inside ``LlamaModel.forward`` *before* the decoder layer whose
``layer_idx`` equals ``DIVE_config["K"]``, using the already-computed output of
the previous layer (``prev_layer_outputs[0]``) for selection.  Weaving uses the
exact same point: ``weave-layer j`` means "after decoder layers ``0..j-1``,
before decoder layer ``j``" (the repository default is ``j = 2``, i.e. after
the second transformer block).

Reuse of the existing implementation
------------------------------------
``install_weave`` / ``install_tile`` only bind instance methods
(``_select_tokens`` / ``_merge_dropped_tokens``) on the existing DIVE model.
The model's own forward loop therefore keeps doing all of the following, which
is exactly the repository behaviour:

* ``keep_indices = [_build_keep_indices]`` = prefix + retained visual tokens +
  suffix, in original order;
* ``attention_mask = attention_mask[:, :, :L, :L]`` after shrinking;
* ``position_ids = keep_indices`` (absolute original positions, not compacted).

The standalone :func:`weave_hidden_states` helper mirrors the same
synchronisation for tests and for callers that own their forward loop.

Training-free boundary
----------------------
Density is computed from the detached previous-layer residual stream.  No
parameters are trained, no router is added, no student/teacher distillation is
performed and no dataset statistics are cached between samples.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import torch

from .blocks import (
    COARSE,
    FINE,
    MEDIUM,
    WeaveOutput,
    block_token_counts,
    infer_grid,
    materialize_blocks,
    parse_levels,
    plan_blocks,
)
from .budget import BudgetResult, allocate_granularity
from .density import BlockDensity, block_density

@dataclass
class WeaveConfig:
    """Configuration of the training-free weave selector."""

    block_size: int = 4
    block_size_w: Optional[int] = None
    budget: int = 128
    levels: Tuple[int, ...] = (FINE, MEDIUM, COARSE)
    density_metric: str = "dispersion"
    dispersion_mode: str = "variance"
    density_normalize: str = "minmax"
    coarse_mode: str = "mean"
    budget_alpha: float = 0.5
    layer: int = 2
    image_token_start_index: int = 35
    image_token_length: int = 576
    grid_h: Optional[int] = None
    grid_w: Optional[int] = None

    def __post_init__(self) -> None:
        self.levels = parse_levels(self.levels)
        if int(self.block_size) <= 0:
            raise ValueError("block_size must be positive")
        if int(self.budget) < 0:
            raise ValueError("budget must be non-negative")
        if int(self.layer) < 0:
            raise ValueError("layer must be non-negative")
        if int(self.image_token_start_index) < 0:
            raise ValueError("image_token_start_index must be non-negative")
        if int(self.image_token_length) <= 0:
            raise ValueError("image_token_length must be positive")
        if self.density_metric not in ("dispersion", "highfreq"):
            raise ValueError("density_metric must be 'dispersion' or 'highfreq'")
        if self.dispersion_mode not in ("variance", "cosine"):
            raise ValueError("dispersion_mode must be 'variance' or 'cosine'")
        if self.coarse_mode not in ("mean", "pool"):
            raise ValueError("coarse_mode must be 'mean' or 'pool'")
        if float(self.budget_alpha) < 0.0:
            raise ValueError("budget_alpha must be non-negative")
        if self.block_size_w is not None and int(self.block_size_w) <= 0:
            raise ValueError("block_size_w must be positive when provided")


@dataclass
class WeaveStep:
    """Everything produced by one weave insertion."""

    output: WeaveOutput
    allocation: BudgetResult
    density: BlockDensity
    blocks: Sequence
    block_counts: torch.Tensor
    grid_h: int
    grid_w: int
    image_token_start: int
    image_token_length: int
    keep_visual_indices: torch.Tensor  # absolute indices of woven visual tokens
    keep_indices: torch.Tensor  # full sequence indices, original order
    original_num_tokens: int

    @property
    def num_tokens(self) -> int:
        return int(self.output.num_tokens)

    def summary(self) -> dict:
        return {
            "grid": [self.grid_h, self.grid_w],
            "num_blocks": int(len(self.blocks)),
            "image_token_start": int(self.image_token_start),
            "image_token_length": int(self.image_token_length),
            "visual_tokens_kept": self.num_tokens,
            "total_tokens_after": int(self.keep_indices.numel()),
            "budget": self.allocation.summary(),
            "density": self.density.to_dict(),
            "levels": self.output.level_histogram(),
        }


@dataclass
class WeaveStepResult:
    hidden_states: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    position_ids: Optional[torch.Tensor]
    step: WeaveStep


@dataclass
class GranularityRecorder:
    """Accumulates per-forward statistics for the evaluation report."""

    calls: int = 0
    total_kept: int = 0
    total_original: int = 0
    level_totals: Dict[str, int] = field(
        default_factory=lambda: {"fine": 0, "medium": 0, "coarse": 0}
    )
    last: Optional[dict] = None

    def record(self, step: WeaveStep) -> None:
        self.calls += 1
        self.total_kept += step.num_tokens
        self.total_original += step.image_token_length
        for name, count in step.output.level_histogram().items():
            self.level_totals[name] = self.level_totals.get(name, 0) + int(count)
        self.last = step.summary()

    def summary(self) -> dict:
        if self.calls == 0:
            return {
                "calls": 0,
                "avg_kept_tokens": 0.0,
                "avg_original_visual_tokens": 0.0,
                "compression_ratio": 0.0,
                "level_blocks_avg": {},
            }
        avg_kept = self.total_kept / self.calls
        avg_original = self.total_original / self.calls
        return {
            "calls": self.calls,
            "avg_kept_tokens": avg_kept,
            "avg_original_visual_tokens": avg_original,
            "compression_ratio": 1.0 - avg_kept / avg_original if avg_original else 0.0,
            "level_blocks_avg": {
                name: count / self.calls for name, count in self.level_totals.items()
            },
        }


def _as_batched(hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.dim() == 2:
        return hidden_states.unsqueeze(0)
    if hidden_states.dim() != 3:
        raise ValueError(
            "hidden_states must be [L, D] or [B, L, D], got {}".format(
                tuple(hidden_states.shape)
            )
        )
    return hidden_states


def build_keep_indices(
    image_token_start: int,
    image_token_length: int,
    seq_length: int,
    visual_indices: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Mirror ``DIVE._build_keep_indices``: prefix + kept visual + suffix."""
    if device is None:
        device = visual_indices.device
    return torch.cat(
        (
            torch.arange(int(image_token_start), device=device, dtype=torch.long),
            visual_indices.to(device=device, dtype=torch.long),
            torch.arange(
                int(image_token_start) + int(image_token_length),
                int(seq_length),
                device=device,
                dtype=torch.long,
            ),
        )
    )


def sync_attention_mask(
    attention_mask: Optional[torch.Tensor],
    keep_indices: torch.Tensor,
    new_length: int,
) -> Optional[torch.Tensor]:
    """Synchronise an attention mask after tokens were woven out.

    For 4-D causal masks this is the repository's own operation
    (``mask[:, :, :L, :L]``).  2-D / 3-D masks are gathered with
    ``keep_indices`` as a best-effort equivalent for callers that have not yet
    expanded the causal mask; the DIVE forward loop itself drops a 2-D mask
    before this point, so the 4-D branch is the one used in practice.
    """
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        if attention_mask.shape[-1] < new_length or attention_mask.shape[-2] < new_length:
            raise ValueError(
                "attention_mask {} is smaller than new sequence length {}".format(
                    tuple(attention_mask.shape), new_length
                )
            )
        return attention_mask[:, :, :new_length, :new_length]
    if attention_mask.dim() == 2:
        return attention_mask.index_select(1, keep_indices.to(attention_mask.device))
    if attention_mask.dim() == 3:
        idx = keep_indices.to(attention_mask.device)
        return attention_mask.index_select(1, idx).index_select(2, idx)
    return attention_mask


def sync_position_ids(
    position_ids: Optional[torch.Tensor],
    keep_indices: torch.Tensor,
    batch_size: int = 1,
) -> torch.Tensor:
    """Repository convention: positions are the absolute kept token indices."""
    pos = keep_indices.unsqueeze(0)
    if batch_size > 1:
        pos = pos.expand(batch_size, -1)
    return pos


def _effective_image_length(
    config, state: torch.Tensor, fallback: int
) -> int:
    text_length = getattr(config, "text_length", None)
    seq_length = int(state.shape[-2] if state.dim() == 3 else state.shape[0])
    if text_length is not None:
        return seq_length - int(text_length)
    return int(fallback)


def plan_weave_step(
    visual_features: torch.Tensor,
    cfg: WeaveConfig,
    grid_h: Optional[int] = None,
    grid_w: Optional[int] = None,
) -> Tuple[Sequence, torch.Tensor, BlockDensity, BudgetResult, WeaveOutput]:
    """Density -> budget -> materialisation for one visual grid."""
    if visual_features.dim() != 2:
        raise ValueError(
            "visual_features must be [img_len, D], got {}".format(
                tuple(visual_features.shape)
            )
        )
    img_len = int(visual_features.shape[0])
    grid_h, grid_w = infer_grid(
        img_len,
        cfg.grid_h if grid_h is None else grid_h,
        cfg.grid_w if grid_w is None else grid_w,
    )
    blocks = plan_blocks(grid_h, grid_w, cfg.block_size, cfg.block_size_w)
    counts = block_token_counts(blocks, coarse_mode=cfg.coarse_mode)
    density = block_density(
        visual_features.detach().float(),
        grid_h,
        grid_w,
        cfg.block_size,
        metric=cfg.density_metric,
        dispersion_mode=cfg.dispersion_mode,
        block_size_w=cfg.block_size_w,
        normalize=cfg.density_normalize,
    )
    allocation = allocate_granularity(
        density.scores,
        counts,
        cfg.budget,
        levels=cfg.levels,
        alpha=cfg.budget_alpha,
    )
    coarse_mode = allocation.coarse_mode_override or cfg.coarse_mode
    output = materialize_blocks(
        visual_features,
        blocks,
        allocation.levels,
        active=allocation.active,
        coarse_mode=coarse_mode,
    )
    if output.num_tokens != allocation.total_tokens:
        raise RuntimeError(
            "materialised {} tokens but the budget allocated {}".format(
                output.num_tokens, allocation.total_tokens
            )
        )
    return blocks, counts, density, allocation, output


def weave_step(
    hidden_states: torch.Tensor,
    cfg: WeaveConfig,
    image_token_start: Optional[int] = None,
    image_token_length: Optional[int] = None,
    grid_h: Optional[int] = None,
    grid_w: Optional[int] = None,
) -> WeaveStep:
    """Compute the weave insertion for ``hidden_states`` (``[1, L, D]``)."""
    hidden_states = _as_batched(hidden_states)
    if hidden_states.shape[0] != 1:
        raise ValueError("weave_step supports batch_size == 1, matching DIVE")
    seq_length = int(hidden_states.shape[1])
    img_start = int(
        cfg.image_token_start_index if image_token_start is None else image_token_start
    )
    img_len = int(
        cfg.image_token_length if image_token_length is None else image_token_length
    )
    if img_start < 0 or img_len <= 0:
        raise ValueError("invalid image token range {}:{}".format(img_start, img_start + img_len))
    if img_start + img_len > seq_length:
        raise ValueError(
            "image range {}:{} exceeds sequence length {}".format(
                img_start, img_start + img_len, seq_length
            )
        )

    visual = hidden_states[0, img_start:img_start + img_len, :]
    blocks, counts, density, allocation, output = plan_weave_step(
        visual, cfg, grid_h=grid_h, grid_w=grid_w
    )
    visual_indices = output.absolute_anchors(img_start)
    keep_indices = build_keep_indices(
        img_start,
        img_len,
        seq_length,
        visual_indices,
        device=hidden_states.device,
    )
    return WeaveStep(
        output=output,
        allocation=allocation,
        density=density,
        blocks=blocks,
        block_counts=counts,
        grid_h=output.grid_h,
        grid_w=output.grid_w,
        image_token_start=img_start,
        image_token_length=img_len,
        keep_visual_indices=visual_indices,
        keep_indices=keep_indices,
        original_num_tokens=seq_length,
    )


def weave_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    cfg: WeaveConfig,
    image_token_start: Optional[int] = None,
    image_token_length: Optional[int] = None,
    grid_h: Optional[int] = None,
    grid_w: Optional[int] = None,
) -> WeaveStepResult:
    """Standalone weave step with the repository mask/position sync.

    Returns hidden states of length ``prefix + kept_visual + suffix`` in
    original token order, the sliced 4-D mask, and ``position_ids`` equal to
    the absolute kept indices (the DIVE convention).
    """
    hidden_states = _as_batched(hidden_states)
    step = weave_step(
        hidden_states,
        cfg,
        image_token_start=image_token_start,
        image_token_length=image_token_length,
        grid_h=grid_h,
        grid_w=grid_w,
    )
    img_start = step.image_token_start
    img_end = img_start + step.image_token_length
    prefix = hidden_states[:, :img_start, :]
    suffix = hidden_states[:, img_end:, :]
    woven = step.output.tokens.to(
        device=hidden_states.device, dtype=hidden_states.dtype
    ).unsqueeze(0)
    new_hidden = torch.cat((prefix, woven, suffix), dim=1)
    new_length = int(new_hidden.shape[1])
    if new_length != int(step.keep_indices.numel()):
        raise RuntimeError(
            "woven length {} != keep_indices length {}".format(
                new_length, step.keep_indices.numel()
            )
        )
    new_mask = sync_attention_mask(attention_mask, step.keep_indices, new_length)
    new_positions = sync_position_ids(
        position_ids, step.keep_indices, batch_size=int(hidden_states.shape[0])
    )
    return WeaveStepResult(
        hidden_states=new_hidden,
        attention_mask=new_mask,
        position_ids=new_positions,
        step=step,
    )


def _resolve_lm(model):
    """Return the ``LlamaModel`` that owns ``self.layers`` / ``DIVE_config``."""
    candidate = model
    if hasattr(model, "get_model") and callable(getattr(model, "get_model")):
        candidate = model.get_model()
    if not hasattr(candidate, "layers") and hasattr(candidate, "model"):
        candidate = candidate.model
    if not hasattr(candidate, "layers"):
        raise TypeError(
            "cannot locate the LlamaModel decoder stack on {!r}".format(type(model).__name__)
        )
    return candidate


def _set_dive_config(model, inner, dive_config: Optional[dict]) -> None:
    for obj in (inner, model):
        config = getattr(obj, "config", None)
        if config is not None:
            try:
                config.DIVE_config = dive_config
            except AttributeError:
                pass


def _base_dive_config(cfg: WeaveConfig, selector_method: str) -> dict:
    return {
        "Sparse": True,
        "K": int(cfg.layer),
        "image_token_start_index": int(cfg.image_token_start_index),
        "image_token_length": int(cfg.image_token_length),
        "max_num_trunction": int(cfg.budget),
        "reduction_ratio": 0.0,
        "pivot_image_token": 4,
        "pivot_text_token": 4,
        "merge_gamma": 0.0,
        "selector_method": selector_method,
    }


def _weave_select_tokens(self, config, last_layer_state, any_states=None):
    cfg = self._weave_config
    dive_config = getattr(config, "DIVE_config", None) or {}
    img_start = int(dive_config.get("image_token_start_index", cfg.image_token_start_index))
    img_len = _effective_image_length(config, last_layer_state, cfg.image_token_length)
    source = any_states[0] if any_states is not None else last_layer_state
    if img_len <= 0:
        empty = torch.empty(0, dtype=torch.long, device=last_layer_state.device)
        self._weave_step = None
        return empty
    step = weave_step(source, cfg, image_token_start=img_start, image_token_length=img_len)
    self._weave_step = step
    recorder = getattr(self, "_weave_recorder", None)
    if recorder is not None:
        recorder.record(step)
    return step.keep_visual_indices.to(device=last_layer_state.device, dtype=torch.long)


def _weave_merge_dropped(
    self,
    hidden_states,
    keep_indices,
    retained_idx,
    img_start,
    img_len,
    last_layer_state,
):
    step = getattr(self, "_weave_step", None)
    if step is None or step.num_tokens != int(retained_idx.numel()):
        # Defensive fallback: pure pruning, never a shape error.
        return hidden_states[:, keep_indices, :]
    if int(hidden_states.shape[0]) != 1:
        raise ValueError("weave hook supports batch_size == 1")
    img_end = int(img_start) + int(img_len)
    prefix = hidden_states[:, : int(img_start), :]
    suffix = hidden_states[:, img_end:, :]
    woven = step.output.tokens.to(
        device=hidden_states.device, dtype=hidden_states.dtype
    ).unsqueeze(0)
    return torch.cat((prefix, woven, suffix), dim=1)


def install_weave(
    model,
    cfg: Optional[WeaveConfig] = None,
    recorder: Optional[GranularityRecorder] = None,
    **overrides,
) -> GranularityRecorder:
    """Attach the weave selector to an existing DIVE/LLaVA model.

    Only instance methods are bound; the model forward loop (and therefore the
    DIVE insertion point, attention-mask slicing and position-id convention) is
    reused unchanged.  Returns the recorder used by the evaluation report.
    """
    if cfg is None:
        cfg = WeaveConfig(**overrides)
    inner = _resolve_lm(model)
    _set_dive_config(model, inner, _base_dive_config(cfg, "weave"))
    inner._weave_config = cfg
    inner._weave_recorder = recorder or GranularityRecorder()
    inner._weave_step = None
    inner._select_tokens = types.MethodType(_weave_select_tokens, inner)
    inner._merge_dropped_tokens = types.MethodType(_weave_merge_dropped, inner)
    if hasattr(model, "_weave_recorder") or model is not inner:
        try:
            model._weave_recorder = inner._weave_recorder
        except AttributeError:
            pass
    return inner._weave_recorder


def install_vanilla(model) -> None:
    """Disable DIVE/weave selection (full visual-token baseline)."""
    inner = _resolve_lm(model)
    _set_dive_config(model, inner, None)
    for name in ("_select_tokens", "_merge_dropped_tokens", "_weave_config", "_weave_step"):
        if name in inner.__dict__:
            del inner.__dict__[name]


def install_tile(
    model,
    tile_cfg=None,
    cfg: Optional[WeaveConfig] = None,
    recorder: Optional[GranularityRecorder] = None,
    **tile_overrides,
) -> GranularityRecorder:
    """Attach the tile-level baseline (see ``baselines/tile_dip.py``)."""
    from baselines.tile_dip import TileDIPConfig, tile_dip_select

    if tile_cfg is None:
        tile_cfg = TileDIPConfig(**tile_overrides)
    if cfg is None:
        cfg = WeaveConfig(
            budget=int(tile_cfg.budget),
            block_size=int(tile_cfg.tile_size),
            block_size_w=tile_cfg.tile_size_w,
            image_token_start_index=tile_cfg.image_token_start_index,
            image_token_length=tile_cfg.image_token_length,
            layer=tile_cfg.layer,
            grid_h=tile_cfg.grid_h,
            grid_w=tile_cfg.grid_w,
        )
    inner = _resolve_lm(model)
    _set_dive_config(model, inner, _base_dive_config(cfg, "tile"))
    inner._tile_config = tile_cfg
    inner._weave_recorder = recorder or GranularityRecorder()
    inner._tile_last = None

    def _tile_select_tokens(self, config, last_layer_state, any_states=None):
        tcfg = self._tile_config
        dive_config = getattr(config, "DIVE_config", None) or {}
        img_start = int(dive_config.get("image_token_start_index", tcfg.image_token_start_index))
        img_len = _effective_image_length(config, last_layer_state, tcfg.image_token_length)
        source = any_states[0] if any_states is not None else last_layer_state
        if img_len <= 0:
            return torch.empty(0, dtype=torch.long, device=last_layer_state.device)
        result = tile_dip_select(
            source[0, img_start:img_start + img_len],
            grid_h=tcfg.grid_h,
            grid_w=tcfg.grid_w,
            tile_size=tcfg.tile_size,
            tile_size_w=tcfg.tile_size_w,
            budget=tcfg.budget,
            keep_ratio=tcfg.keep_ratio,
            density_metric=tcfg.density_metric,
            dispersion_mode=tcfg.dispersion_mode,
        )
        self._tile_last = result
        rec = getattr(self, "_weave_recorder", None)
        if rec is not None:
            rec.calls += 1
            rec.total_kept += int(result.indices.numel())
            rec.total_original += int(img_len)
            rec.last = result.summary()
        return (result.indices.to(device=last_layer_state.device, dtype=torch.long) + img_start)

    inner._select_tokens = types.MethodType(_tile_select_tokens, inner)
    # Keep DIVE's _merge_dropped_tokens; merge_gamma == 0 makes it pure pruning.
    if "_merge_dropped_tokens" in inner.__dict__:
        del inner.__dict__["_merge_dropped_tokens"]
    return inner._weave_recorder


def install_method(model, method: str, cfg: Optional[WeaveConfig] = None, **kwargs):
    """Dispatch ``vanilla`` / ``tile`` / ``weave`` installation."""
    method = str(method).lower()
    if method == "vanilla":
        install_vanilla(model)
        return None
    if method == "weave":
        return install_weave(model, cfg=cfg, **kwargs)
    if method == "tile":
        return install_tile(model, cfg=cfg, **kwargs)
    raise ValueError("unknown method {!r} (expected vanilla/tile/weave)".format(method))
