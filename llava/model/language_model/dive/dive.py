"""DIVE visual-token reduction model (paper path).

This module contains the consolidated final DIVE implementation. The former
DIVE-10 through DIVE-35 files represented incremental variants of the same
model; their behavior is kept here without the versioned inheritance chain.

Selection paths
---------------
The paper model is ``DIVE(TRACE35)``: TRACE-35 selection (greedy source
residual coverage + text-conditioned task modulation + semantic halo repair)
applied crop-wise over fixed 576-token visual crops, so that tokens selected
inside one crop cannot suppress a semantically similar but spatially different
token in another crop.

1. crop-wise path (default, paper behavior): used when the image span is a
   positive multiple of ``crop_token_length`` (576 by default) and longer than
   one crop. The total budget is split per crop, ``base + 1`` for the first
   ``remainder`` crops, and every crop runs the TRACE-35 selector on its own
   residual state. Retained indices are sorted inside each crop and crops are
   concatenated in ascending order, so the result is globally ascending.
2. TRACE-35 fallback: single crop (``img_len <= crop_token_length``), a span
   that is not a whole number of crops, or diagnostics enabled
   (``dive_dump_dir``). This is exactly the historical behavior; the square-grid
   fast path picks the materialized selector and other geometries the no-dump
   selector.

When the crop-wise path engages for more than one crop the model emits a single
``logging`` warning per instance, naming the crop count, the crop length, the
per-crop budget and the ``crop_wise=False`` opt-out. It is a warning rather than
an info line because it changes what a multi-crop run measures.

Image span versus ``config.text_length``
----------------------------------------
``_effective_image_length`` prefers ``last_layer_state.shape[1] -
config.text_length`` over ``DIVE_config["image_token_length"]``. Eval harnesses
that set ``text_length`` for LLaVA-NeXT/phi3v-style models therefore report the
*stitched* span (2880 = 5 x 576) even when the config says 576, so those runs
take the crop-wise path. Runs that leave ``text_length`` unset (LLaVA-1.5
scripts) report 576 and keep the single-span TRACE-35 path, i.e. their retained
indices are unchanged by this file. If both were combined incorrectly, a
multi-crop layout would silently get one global greedy pass - that is the
behaviour ``crop_wise=False`` reproduces deliberately and the ``True`` default
removes.

Optional config keys (``DIVE_config``) in addition to the historical set
(``K``, ``image_token_start_index``, ``image_token_length``,
``max_num_trunction``, ``reduction_ratio``, ``pivot_image_token``,
``pivot_text_token``, ``task_topm``, ``task_lambda``, ``ortho_eta``,
``task_eta``, ``merge_gamma``, ``text_mode``, ``profile_selector``,
``dive_dump_dir``):

``crop_token_length`` (default 576)
    Tokens per visual crop for the crop-wise path.
``crop_wise`` (default ``True``)
    Only an explicit ``False`` selects the pre-parity single-span selection over
    the whole image span (no per-crop budget split). ``None`` (an unset value
    coming from a YAML/JSON template) keeps the paper path, so the branch cannot
    be disabled by accident.
``uniform_kv_cache`` (default ``True``)
    Slice the KV cache of the layers before ``K`` down to the kept positions at
    the pruning point, so every layer caches the pruned length. Only an explicit
    ``False`` (or ``0``/``0.0``) restores the historical mixed-length cache
    (layers ``< K`` keep the full unpruned prefill) for parity/debug runs;
    ``None``/unset keeps the fix, and any other non-boolean value keeps the fix
    with a warning (``"false"`` from a YAML/JSON template is *not* honoured as
    ``False`` - write a real boolean or ``0``).

KV cache and position continuity across the pruning layer
---------------------------------------------------------
Pruning at layer ``K`` happens mid-forward, after layers ``< K`` already wrote
``seq_length`` key/value pairs. The historical behaviour cached ``[631, 119,
119]`` after prefill and ``[632, 120, 120]`` after one decode step (3-layer
probe, ``K=1``): layer 0 held the unpruned span, later layers the pruned one.
The consequences are the real symptom of issue #4:

* layers ``< K`` attend over the uncompressed visual span for the whole
  generation, so the memory win of pruning only applies to layers ``>= K``;
* a decode step that builds a 4-D causal mask (``output_attentions=True``, eager
  attention, or any caller-supplied 4-D mask) raises ``ValueError: Attention
  mask should be of size (1, 1, 1, 120), but is torch.Size([1, 1, 1, 632])``:
  no mask length fits both the 632-key and the 120-key layers. 2-D masks hid
  this because ``_ASSUME_NO_PADDING`` drops them when no attention output is
  requested;
* ``position_ids`` were *not* wrong on the historical code: ``get_usable_length``
  reads layer 0's cache, so decode already continued at ``631, 632, ...`` on the
  original axis. The hand-off described below exists because option A shrinks
  layer 0's cache, after which a naive decode would restart at the pruned length
  (``119``) while every cached key still carries its original RoPE position.

Option A (``uniform_kv_cache=True``, default):

1. uniform cache lengths: at the pruning point the cached key/value of layers
   ``< K`` are sliced by ``keep_indices``. With a non-empty incoming cache only
   the current-forward portion (offset by the past length) is sliced, so
   previously cached tokens are untouched. The probe caches ``[119, 119, 119]``
   after prefill and ``[120, 120, 120]`` after one decode step, i.e. the memory
   win applies to every layer and one 4-D mask fits all layers.
2. position hand-off: pruning stores one past the last *original* position of
   the current forward (``past_key_values_length + seq_length`` for
   auto-generated positions, ``position_ids.max() + 1`` for caller-supplied
   ones) as ``_dive_next_position_id``, on the instance and, when the cache is a
   ``Cache`` object, on the cache itself. A later forward with a non-empty cache
   and no caller ``position_ids`` continues from it and advances; the state
   resets whenever a fresh sequence starts (``past_key_values is None`` / past
   length ``0``). Caller-supplied ``position_ids`` are never replaced by this
   hand-off - they only update it - but note that the pruning layer always
   re-indexes ``position_ids`` to the kept original positions (that is how the
   pruned tokens are skipped), including when the caller supplied them.

If a cache arrives without a recorded hand-off (a legacy tuple reused by
another instance, or an incremental prefill that has not reached the pruning
forward yet), positions fall back to the cache length and a single warning per
instance is logged when ``DIVE_config`` is set; a ``DIVE_config=None`` baseline
never warns because it cannot prune and the cache length is already the right
axis.

The position state lives on the ``Cache`` when one is passed back (so a prefix
cache reused by another instance stays correct), and on the model instance
otherwise. Legacy tuple caches - which is what this module returns by default -
cannot carry the attribute, so a legacy cache handed to a *different* instance
falls back to cache-length positions; two interleaved generations on one
instance would also share the state (batch size is 1, so this cannot happen
through a single forward today).

Chunked forwards: when the image span is fully inside one forward (the caller
keeps ``image_token_start_index``/``image_token_length`` chunk-relative), a
forward with a non-empty cache prunes correctly - ``position_ids`` are offset by
the past length, only the current-forward cache entries are sliced, and the
4-D mask is trimmed to the pruned rows/columns. A prefill chunk that splits the
image span itself is still unsupported: the selector indexes the span inside the
current chunk.

Pruning precondition: the pruning layer only runs when the whole visual span is
part of the current forward
(``image_token_start_index + image_token_length <= seq_length``). Decode steps
and text-only forwards can have ``seq_length > 1`` without holding the visual
tokens; they must not enter the selector (a real LLaVA-1.5 ``generate`` run hit
this before the check existed).

``generate`` contract: the pruned cache is shorter than the token history, so
callers that slice ``input_ids`` by the cached length must use the number of
*original* processed tokens instead. ``LlavaLlamaForCausalLM``'s
``prepare_inputs_for_generation`` does this with ``_dive_next_position_id``;
without that (or without an attention mask that covers the original sequence,
and with a legacy cache) generation can resend already-cached ids. The
``_DROP_GENERATION_ATTENTION_MASK`` fast path assumes cache length == history
length and must stay off when ``uniform_kv_cache`` is enabled.

Long-context note: positions follow the *unpruned* axis, so a prompt pruned from
~2k tokens to ~200 starts decoding at position ~2048 instead of ~200. RoPE
tables are sized for ``max_position_embeddings`` (4096 for LLaVA-1.5), so
``max_position_embeddings - original_prompt_length`` tokens remain available for
generation instead of ``max_position_embeddings - pruned_length``.

Other limitations: batch size must be 1 (already asserted by the model);
``DynamicCache`` is sliced in place and legacy tuple caches are rebuilt
defensively (unreachable through ``forward``, which converts legacy caches
first - kept for API safety). The 2-D attention-mask branch of the pruning
mask trim is not exercised by the CPU tests: ``_ASSUME_NO_PADDING`` drops 2-D
masks before pruning for sdpa/eager, and the flash-attention-2 path keeps a 2-D
mask only with padding, which this model does not support.
"""

import logging
import math
import os
import time
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)

from ..configuration_llama import LlamaConfig
from ..modeling_llama_self import LlamaModel
from .utils import compute_keep_count


_EPS_JIT = 1e-8

logger = logging.getLogger(__name__)


@torch.jit.script
def _normalize_unselected_jit(
    score: torch.Tensor, selected_mask: torch.Tensor, eps: float = _EPS_JIT
) -> torch.Tensor:
    valid_mask = ~selected_mask
    if not valid_mask.any():
        return torch.zeros_like(score)
    valid_scores = score[valid_mask]
    lo, hi = valid_scores.min(), valid_scores.max()
    if (hi - lo).abs() < eps:
        out = torch.zeros_like(score)
        out[valid_mask] = 1.0
        return out
    out = (score - lo) / (hi - lo + eps)
    out.masked_fill_(selected_mask, 0.0)
    return out.clamp_(0.0, 1.0)


@torch.jit.script
def _effective_support_jit(score: torch.Tensor, eps: float = _EPS_JIT) -> torch.Tensor:
    mass = score.clamp_min(0.0)
    n = mass.numel()
    if n <= 1:
        return torch.tensor(float(n), dtype=mass.dtype, device=mass.device)
    l1 = mass.sum()
    l2_sq = mass.square().sum().clamp_min(eps)
    return (l1 * l1 / l2_sq).clamp(1.0, float(n))


@torch.jit.script
def _dive15_select_no_text_jit(
    h_residual: torch.Tensor,
    source_energy_raw: torch.Tensor,
    keep_count: int,
    ortho_eta: float,
    eps: float,
) -> torch.Tensor:
    img_len = source_energy_raw.numel()
    selected_mask = torch.zeros(img_len, device=source_energy_raw.device, dtype=torch.bool)
    selected = torch.empty(keep_count, device=source_energy_raw.device, dtype=torch.long)
    source_decay = 2.0 * ortho_eta - ortho_eta * ortho_eta
    one_bool = torch.ones(1, device=source_energy_raw.device, dtype=torch.bool)

    for step in range(keep_count):
        score = source_energy_raw.clone()
        score.masked_fill_(selected_mask, float("-inf"))
        j_star = score.argmax()
        j_star1 = j_star.unsqueeze(0)
        selected_mask.scatter_(0, j_star1, one_bool)
        selected[step] = j_star

        v = h_residual.index_select(0, j_star1).squeeze(0)
        v_norm_sq = source_energy_raw.index_select(0, j_star1).squeeze(0)
        denom = v_norm_sq.clamp_min(eps)
        dot_h = h_residual.mv(v)
        a = (dot_h / denom).clamp_min_(0.0)

        h_residual.addcmul_(a.unsqueeze(1), v.unsqueeze(0), value=-ortho_eta)
        source_energy_raw.add_((a * a).mul_(-source_decay) * v_norm_sq).clamp_min_(0.0)

    return selected


@torch.jit.script
def _dive31_select_text_no_dump_jit(
    h_residual: torch.Tensor,
    source_energy_raw: torch.Tensor,
    C: torch.Tensor,
    keep_count: int,
    task_topm: int,
    task_lambda: float,
    ortho_eta: float,
    task_eta: float,
    refresh_stride: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    img_len = source_energy_raw.numel()
    selected_mask = torch.zeros(img_len, device=source_energy_raw.device, dtype=torch.bool)
    selected = torch.empty(keep_count, device=source_energy_raw.device, dtype=torch.long)
    task_weight = torch.ones_like(source_energy_raw)
    initial_task_align = torch.empty_like(source_energy_raw)
    initial_support = torch.zeros((), dtype=source_energy_raw.dtype, device=source_energy_raw.device)

    source_decay = 2.0 * ortho_eta - ortho_eta * ortho_eta
    cross_eta = ortho_eta * task_eta
    refresh_count = 0
    one_bool = torch.ones(1, device=source_energy_raw.device, dtype=torch.bool)

    for step in range(keep_count):
        if step % refresh_stride == 0:
            h_norm = source_energy_raw.sqrt().clamp_min(eps)
            task_token_score = C.clamp_min(0.0) / h_norm.unsqueeze(0)
            raw_task_align = task_token_score.topk(task_topm, dim=0, sorted=False).values.mean(dim=0)
            task_align = _normalize_unselected_jit(raw_task_align, selected_mask, eps)
            if refresh_count == 0:
                initial_task_align.copy_(task_align)
                initial_support.copy_(_effective_support_jit(raw_task_align, eps))
            task_weight = torch.exp(task_lambda * task_align)
            refresh_count += 1

        score = source_energy_raw * task_weight
        score.masked_fill_(selected_mask, float("-inf"))
        j_star = score.argmax()
        j_star1 = j_star.unsqueeze(0)
        selected_mask.scatter_(0, j_star1, one_bool)
        selected[step] = j_star

        v = h_residual.index_select(0, j_star1).squeeze(0)
        v_norm_sq = source_energy_raw.index_select(0, j_star1).squeeze(0)
        denom = v_norm_sq.clamp_min(eps)
        dot_h = h_residual.mv(v)
        a = (dot_h / denom).clamp_min_(0.0)
        dot_q = C.index_select(1, j_star1).squeeze(1)
        b = (dot_q / denom).clamp_min_(0.0)

        h_residual.addcmul_(a.unsqueeze(1), v.unsqueeze(0), value=-ortho_eta)
        source_energy_raw.add_((a * a).mul_(-source_decay) * v_norm_sq).clamp_min_(0.0)
        C.addcmul_(dot_q.unsqueeze(1), a.unsqueeze(0), value=-ortho_eta)
        C.addcmul_(b.unsqueeze(1), dot_h.unsqueeze(0), value=-task_eta)
        C.add_(b.unsqueeze(1) * a.unsqueeze(0) * (cross_eta * v_norm_sq))

    return selected, initial_task_align, initial_support, refresh_count


class DIVE(LlamaModel):
    """Consolidated final DIVE implementation."""

    _EPS = 1e-8
    _DIVE_NAME = "dive"
    _CROP_TOKEN_LENGTH = 576
    _RETURN_LAYER_AUX = True
    _ASSUME_NO_PADDING = True
    _LAST_LOGIT_ONLY = True
    _KEEP_GENERATION_LOGITS_DTYPE = True

    def __init__(self, config: LlamaConfig):
        self.last_attention = None
        # Original-position hand-off across the pruning layer (issue #4).
        self._dive_next_position_id = None
        self._dive_position_state_warned = False
        super().__init__(config)
        self.config = config

    def _uniform_kv_cache_enabled(self) -> bool:
        """Whether the post-prune cache lengths are made uniform (issue #4 fix).

        ``False``/``0``/``0.0`` disable the fix; unset/``None``/``True``/``1``
        keep it. Any other value (for example the string ``"false"`` from a
        YAML/JSON template) keeps the fix and warns, rather than silently
        changing behaviour through Python truthiness.
        """
        dive_config = getattr(self.config, "DIVE_config", None)
        if not dive_config:
            return True
        value = dive_config.get("uniform_kv_cache", True)
        if value is None or value is True:
            return True
        if value is False:
            return False
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        logger.warning(
            "DIVE: uniform_kv_cache=%r is not a boolean; keeping the fix enabled. "
            "Use False or 0 to restore the historical mixed cache.",
            value,
        )
        return True

    def _cache_position_state(self, past_key_values):
        """Next original position recorded by pruning, preferring the cache."""
        if isinstance(past_key_values, Cache):
            value = getattr(past_key_values, "_dive_next_position_id", None)
            if value is not None:
                return int(value)
        value = getattr(self, "_dive_next_position_id", None)
        return None if value is None else int(value)

    def _set_position_state(self, past_key_values, value):
        """Record the position hand-off on the instance and, if possible, the cache."""
        self._dive_next_position_id = value
        if isinstance(past_key_values, Cache):
            past_key_values._dive_next_position_id = value

    @staticmethod
    def _slice_cache_tensor(tensor, keep_indices, past_key_values_length):
        """Keep prior tokens and select ``keep_indices`` from the current chunk."""
        past = int(past_key_values_length)
        keep = keep_indices.reshape(-1).to(dtype=torch.long, device=tensor.device)
        current = keep + past
        if past == 0:
            index = current
        else:
            index = torch.cat(
                [torch.arange(past, device=tensor.device, dtype=torch.long), current]
            )
        return tensor.index_select(-2, index)

    def _uniformize_past_key_values(
        self,
        past_key_values,
        keep_indices,
        past_key_values_length,
        seq_length,
        prune_layer,
    ):
        """Slice the cache of layers before ``K`` to ``keep_indices``.

        Layers ``< prune_layer`` hold ``past_key_values_length + seq_length``
        entries after their forward; the prior tokens are kept and only the
        current-forward portion is re-indexed. Returns the cache to use for the
        remaining layers (the same object for a ``DynamicCache``, a rebuilt tuple
        for a legacy cache) or ``None`` when nothing needs to change. The legacy
        tuple branch is unreachable through :meth:`forward` (which converts
        legacy caches to ``DynamicCache`` first); it is kept for API safety.
        """
        if past_key_values is None or keep_indices is None:
            return None
        cached_length = int(past_key_values_length) + int(seq_length)
        skipped = []

        def slice_entry(key, value, layer_idx):
            if key is None or value is None:
                return key, value
            if key.shape[-2] != cached_length:
                skipped.append((layer_idx, int(key.shape[-2])))
                return key, value
            return (
                self._slice_cache_tensor(key, keep_indices, past_key_values_length),
                self._slice_cache_tensor(value, keep_indices, past_key_values_length),
            )

        key_cache = getattr(past_key_values, "key_cache", None)
        value_cache = getattr(past_key_values, "value_cache", None)
        if key_cache is not None and value_cache is not None:
            for layer_idx in range(min(int(prune_layer), len(key_cache))):
                key_cache[layer_idx], value_cache[layer_idx] = slice_entry(
                    key_cache[layer_idx], value_cache[layer_idx], layer_idx
                )
            if skipped:
                logger.warning(
                    "DIVE: uniform_kv_cache could not slice %d cache layer(s) with "
                    "an unexpected cached length (expected %d): %s. Their cached "
                    "keys keep the unpruned span.",
                    len(skipped),
                    cached_length,
                    skipped,
                )
            if key_cache and hasattr(past_key_values, "seen_tokens"):
                # Derive from the cache itself: the arithmetic expectation can be
                # wrong for sliding-window caches and for skipped layers.
                past_key_values.seen_tokens = int(key_cache[0].shape[-2])
            return past_key_values

        if isinstance(past_key_values, (tuple, list)):
            rebuilt = []
            for layer_idx, entry in enumerate(past_key_values):
                key, value = entry[0], entry[1]
                if layer_idx < int(prune_layer):
                    key, value = slice_entry(key, value, layer_idx)
                rebuilt.append((key, value))
            if skipped:
                logger.warning(
                    "DIVE: uniform_kv_cache could not slice %d legacy cache "
                    "layer(s) with an unexpected cached length (expected %d): %s.",
                    len(skipped),
                    cached_length,
                    skipped,
                )
            return tuple(rebuilt) if isinstance(past_key_values, tuple) else rebuilt

        raise TypeError(
            "uniform_kv_cache supports transformers DynamicCache (key_cache/"
            "value_cache) and legacy tuple caches, got "
            f"{type(past_key_values).__name__}"
        )

    def _prune_span_present(self, prev_layer_outputs, img_start, img_len, seq_length):
        """Whether the whole visual span is part of *this* forward.

        Pruning may only run when the span it indexes exists in the current
        ``hidden_states``: a decode step (or a chunk that does not cover the
        image span) can have ``seq_length > 1`` without holding the visual
        tokens, and the selector would then index missing rows.
        """
        if prev_layer_outputs is None:
            return False
        if self.config.text_length is not None:
            img_len = prev_layer_outputs[0].shape[1] - self.config.text_length
        return (
            int(img_start) >= 0
            and int(img_len) > 0
            and int(img_start) + int(img_len) <= int(seq_length)
        )

    def _profile_mark(self, enabled, device, marks, name):
        if not enabled:
            return
        if device.type == "cuda":
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            marks[name] = e
        else:
            marks[name] = time.perf_counter()

    def _profile_elapsed(self, enabled, device, marks, start, end):
        if not enabled or start not in marks or end not in marks:
            return 0.0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            return float(marks[start].elapsed_time(marks[end]))
        return (marks[end] - marks[start]) * 1e3

    def _normalize_unselected(self, score, selected_mask):
        return _normalize_unselected_jit(score, selected_mask, self._EPS)

    def _effective_support(self, score):
        return _effective_support_jit(score, self._EPS)

    def _choose_text_source(self, dive_config, last_layer_state, img_start, img_end):
        suffix = last_layer_state[0][img_end:].float()
        prefix = last_layer_state[0][:img_start].float()
        mode = dive_config.get("text_mode", "suffix")
        if mode == "all":
            return torch.cat([prefix, suffix], dim=0)
        if mode == "prefix":
            return prefix if prefix.shape[0] > 0 else suffix
        return suffix if suffix.shape[0] > 0 else prefix

    def _get_refresh_stride(self, dive_config, text_len, img_len, keep_count):
        explicit = int(dive_config.get("task_refresh_stride", 0))
        if explicit > 0:
            return explicit, False
        side = int(math.sqrt(float(img_len)))
        if side * side == img_len and text_len > 3 * side:
            return 1, True
        return max(1, math.ceil(math.sqrt(float(keep_count)) / 2.0)), False

    def _index_mask(self, size, device, indices):
        mask = torch.zeros(size, device=device, dtype=torch.bool)
        mask[indices] = True
        return mask

    def _halo_neighbor_chunks(self, anchors, side):
        rows = torch.div(anchors, side, rounding_mode="floor")
        cols = anchors.remainder(side)

        neighbors = []
        if torch.any(rows > 0):
            neighbors.append(anchors[rows > 0] - side)
        if torch.any(rows < side - 1):
            neighbors.append(anchors[rows < side - 1] + side)
        if torch.any(cols > 0):
            neighbors.append(anchors[cols > 0] - 1)
        if torch.any(cols < side - 1):
            neighbors.append(anchors[cols < side - 1] + 1)
        return neighbors

    def _top_halo_candidates(self, initial_task_align, candidates, swap_n):
        n_cands = min(swap_n, candidates.numel())
        return candidates[
            initial_task_align[candidates].topk(n_cands, sorted=False).indices
        ]

    def _halo_droppable(self, selected_order, protected):
        reverse_order = selected_order.flip(0)
        return reverse_order[~protected[reverse_order]]

    def _build_keep_indices(self, img_start, img_len, seq_length, retained_idx, device):
        return torch.cat(
            (
                torch.arange(img_start, device=device),
                retained_idx,
                torch.arange(img_start + img_len, seq_length, device=device),
            )
        )

    def _semantic_halo_repair(
        self,
        retained_local: torch.Tensor,
        selected_order: torch.Tensor,
        initial_task_align: torch.Tensor,
        initial_support: torch.Tensor,
        img_len: int,
        keep_count: int,
    ) -> tuple[torch.Tensor, int, bool, float]:
        """Swap late tokens with semantically strong halo neighbors."""
        side = int(math.sqrt(float(img_len)))
        if side * side != img_len or keep_count <= 1:
            return retained_local, 0, False, 0.0

        support_value = float(initial_support.detach().cpu())
        gate_open = support_value > float(side) and support_value < float(keep_count)
        if not gate_open:
            return retained_local, 0, False, support_value

        swap_n = max(1, int(support_value / side))
        swap_n = min(swap_n, max(1, keep_count // 4))

        anchors = initial_task_align.topk(1, sorted=False).indices
        neighbors = self._halo_neighbor_chunks(anchors, side)
        if not neighbors:
            return retained_local, 0, True, support_value

        selected_mask = self._index_mask(img_len, retained_local.device, retained_local)
        candidates = torch.unique(torch.cat(neighbors))
        candidates = candidates[~selected_mask[candidates]]
        if candidates.numel() == 0:
            return retained_local, 0, True, support_value

        top_candidates = self._top_halo_candidates(
            initial_task_align, candidates, swap_n
        )
        protected = self._index_mask(img_len, retained_local.device, anchors)
        droppable = self._halo_droppable(selected_order, protected)
        if droppable.numel() == 0:
            return retained_local, 0, True, support_value

        n_swaps = min(top_candidates.numel(), droppable.numel())
        repaired_mask = selected_mask.clone()
        repaired_mask[droppable[:n_swaps]] = False
        repaired_mask[top_candidates[:n_swaps]] = True
        repaired = repaired_mask.nonzero(as_tuple=False).flatten()
        return repaired, n_swaps, True, support_value

    def _dive_dump_maps(
        self,
        dive_dump_dir,
        dump_index,
        img_start,
        img_len,
        keep_count,
        task_lambda,
        raw_image_energy,
        initial_raw_task_align,
        initial_raw_fused_score,
        initial_source_energy,
        initial_task_align,
        initial_fused_score,
        retained_local,
    ):
        os.makedirs(dive_dump_dir, exist_ok=True)
        side = int(math.sqrt(float(img_len)))
        shape = (side, side) if side * side == img_len else (int(img_len),)

        def to_numpy(x):
            return x.detach().float().cpu().numpy().reshape(shape).astype(np.float32)

        np.savez_compressed(
            os.path.join(dive_dump_dir, f"{self._DIVE_NAME}_maps_{dump_index:05d}.npz"),
            visual=to_numpy(raw_image_energy),
            text=to_numpy(initial_raw_task_align),
            fused=to_numpy(initial_raw_fused_score),
            normalized_visual=to_numpy(initial_source_energy),
            normalized_text=to_numpy(initial_task_align),
            normalized_fused=to_numpy(initial_fused_score),
            retained=retained_local.detach().cpu().numpy().astype(np.int64),
            img_start=np.asarray(int(img_start), dtype=np.int64),
            img_len=np.asarray(int(img_len), dtype=np.int64),
            keep_count=np.asarray(int(keep_count), dtype=np.int64),
            task_lambda=np.asarray(float(task_lambda), dtype=np.float32),
        )

    def _select_tokens_full(self, config: LlamaConfig, last_layer_state: torch.Tensor, any_states=None):
        dive_config = config.DIVE_config
        img_start = dive_config["image_token_start_index"]
        img_len = dive_config["image_token_length"]
        max_tok = dive_config["max_num_trunction"]
        ratio = dive_config["reduction_ratio"]

        if config.text_length is not None:
            img_len = last_layer_state.shape[1] - config.text_length
        img_end = img_start + img_len
        device = last_layer_state.device

        keep_count = compute_keep_count(max_tok, img_len, ratio)
        keep_count = min(keep_count, img_len)
        if keep_count <= 0:
            return torch.empty(0, device=device, dtype=torch.long)

        profile_enabled = bool(dive_config.get("profile_selector", False))
        marks = {}
        self._profile_mark(profile_enabled, device, marks, "start")

        raw_image_states = last_layer_state[0][img_start:img_end].float()
        raw_image_energy = (raw_image_states * raw_image_states).sum(dim=-1).clamp_min_(0.0)
        image_states = F.normalize(raw_image_states, dim=-1)
        text_source = self._choose_text_source(dive_config, last_layer_state, img_start, img_end)
        has_text = text_source.shape[0] > 0
        text_states = F.normalize(text_source, dim=-1) if has_text else None

        h_residual = image_states.clone()
        source_energy_raw = (h_residual * h_residual).sum(dim=-1).clamp_min_(0.0)
        C = text_states @ h_residual.T if has_text else None

        selected_mask = torch.zeros(img_len, device=device, dtype=torch.bool)
        selected = torch.empty(keep_count, device=device, dtype=torch.long)

        task_topm = int(dive_config.get("task_topm", 3))
        task_lambda = float(dive_config.get("task_lambda", 1.5))
        ortho_eta = float(dive_config.get("ortho_eta", 0.8))
        task_eta = float(dive_config.get("task_eta", 0.8))
        source_decay = 2.0 * ortho_eta - ortho_eta * ortho_eta
        cross_eta = ortho_eta * task_eta

        task_weight = None
        initial_task_align = None
        initial_raw_task_align = None
        initial_raw_fused_score = None
        initial_source_energy = None
        initial_fused_score = None
        initial_support = None
        refresh_count = 0
        refresh_stride, three_row_exact_refresh = self._get_refresh_stride(
            dive_config, int(text_source.shape[0]), int(img_len), int(keep_count)
        )
        if has_text and C is not None:
            task_topm = max(1, min(task_topm, C.shape[0]))

        self._profile_mark(profile_enabled, device, marks, "init")

        # Keep the OMP loop inline so DIVE-10 preserves DIVE-9's dispatch shape.
        for step in range(keep_count):
            if has_text and C is not None:
                if task_weight is None or step % refresh_stride == 0:
                    h_norm = source_energy_raw.sqrt().clamp_min(self._EPS)
                    task_token_score = C.clamp_min(0.0) / h_norm.unsqueeze(0)
                    raw_task_align = task_token_score.topk(
                        task_topm, dim=0, sorted=False
                    ).values.mean(dim=0)
                    task_align = self._normalize_unselected(raw_task_align, selected_mask)
                    if initial_task_align is None:
                        initial_task_align = task_align.clone()
                        initial_raw_task_align = raw_task_align.clone()
                        initial_raw_fused_score = raw_image_energy * torch.exp(task_lambda * raw_task_align)
                        initial_source_energy = source_energy_raw.clone()
                        initial_fused_score = source_energy_raw * torch.exp(task_lambda * task_align)
                        initial_support = self._effective_support(raw_task_align)
                    task_weight = torch.exp(task_lambda * task_align)
                    refresh_count += 1
                score = source_energy_raw * task_weight
            else:
                # Clone so masked_fill_ does not corrupt source_energy_raw.
                score = source_energy_raw.clone()

            score.masked_fill_(selected_mask, float("-inf"))
            j_star = score.argmax()
            j_star1 = j_star.unsqueeze(0)

            selected_mask.index_fill_(0, j_star1, True)
            selected[step] = j_star

            v = h_residual.index_select(0, j_star1).squeeze(0)
            v_norm_sq = source_energy_raw.index_select(0, j_star1).squeeze(0)

            denom = v_norm_sq.clamp_min(self._EPS)
            dot_h = h_residual.mv(v)
            a = (dot_h / denom).clamp_min_(0.0)

            if has_text and C is not None:
                dot_q = C.index_select(1, j_star1).squeeze(1)
                b = (dot_q / denom).clamp_min_(0.0)

            h_residual.addcmul_(a.unsqueeze(1), v.unsqueeze(0), value=-ortho_eta)
            source_energy_raw.add_((a * a).mul_(-source_decay) * v_norm_sq).clamp_min_(0.0)

            if has_text and C is not None:
                C.addcmul_(dot_q.unsqueeze(1), a.unsqueeze(0), value=-ortho_eta)
                C.addcmul_(b.unsqueeze(1), dot_h.unsqueeze(0), value=-task_eta)
                C.add_(b.unsqueeze(1) * a.unsqueeze(0) * (cross_eta * v_norm_sq))

        retained_local = selected
        halo_swaps = 0
        support_gate_open = False
        support_value = 0.0
        if initial_task_align is not None and initial_support is not None:
            (
                retained_local,
                halo_swaps,
                support_gate_open,
                support_value,
            ) = self._semantic_halo_repair(
                retained_local,
                retained_local,
                initial_task_align,
                initial_support,
                img_len,
                int(keep_count),
            )

        self._profile_mark(profile_enabled, device, marks, "done")
        if profile_enabled:
            self.last_selector_profile = {
                "method": self._DIVE_NAME,
                "keep_count": int(keep_count),
                "img_len": int(img_len),
                "text_len": int(text_source.shape[0]),
                "task_refresh_stride": int(refresh_stride),
                "task_refresh_count": int(refresh_count),
                "three_row_exact_refresh": bool(three_row_exact_refresh),
                "semantic_halo_swaps": int(halo_swaps),
                "semantic_support": support_value,
                "semantic_support_per_crop": [support_value],
                "semantic_support_statistic": "single_span",
                "support_gate_open": support_gate_open,
                "support_gate_policy": "budget_upper_bound",
                "no_item_sync": True,
                "init_ms": self._profile_elapsed(profile_enabled, device, marks, "start", "init"),
                "loop_ms": self._profile_elapsed(profile_enabled, device, marks, "init", "done"),
                "total_ms": self._profile_elapsed(profile_enabled, device, marks, "start", "done"),
            }

        dive_dump_dir = dive_config.get("dive_dump_dir")
        if dive_dump_dir and initial_raw_task_align is not None:
            dump_index = int(getattr(self, "_dive_dump_index", 0))
            self._dive_dump_index = dump_index + 1
            self._dive_dump_maps(
                dive_dump_dir,
                dump_index,
                img_start,
                img_len,
                keep_count,
                task_lambda,
                raw_image_energy,
                initial_raw_task_align,
                initial_raw_fused_score,
                initial_source_energy,
                initial_task_align,
                initial_fused_score,
                retained_local,
            )

        retained_idx = retained_local.long() + img_start
        return retained_idx.sort().values

    @staticmethod
    def _effective_image_length(config: LlamaConfig, last_layer_state: torch.Tensor) -> int:
        img_len = int(config.DIVE_config["image_token_length"])
        if config.text_length is not None:
            img_len = int(last_layer_state.shape[1] - config.text_length)
        return img_len

    @staticmethod
    def _is_square_grid(img_len: int) -> bool:
        if img_len <= 0:
            return False
        side = math.isqrt(img_len)
        return side * side == img_len

    def _select_tokens_global(self, config: LlamaConfig, last_layer_state: torch.Tensor, any_states=None):
        """Select retained image tokens using the final geometry-gated path."""
        img_len = self._effective_image_length(config, last_layer_state)
        if self._is_square_grid(img_len) or config.DIVE_config.get("dive_dump_dir"):
            return self._select_tokens_full(config, last_layer_state, any_states)
        return self._select_tokens_no_dump(config, last_layer_state, any_states)

    @staticmethod
    def _crop_wise_enabled(dive_config) -> bool:
        """Paper path unless explicitly disabled.

        ``None`` (an unset value from a YAML/JSON template) must not disable the
        paper path, so only an explicit ``False`` opts out.
        """
        return dive_config.get("crop_wise", True) is not False

    def _select_tokens(self, config: LlamaConfig, last_layer_state: torch.Tensor, any_states=None):
        """Paper DIVE-35 selection: crop-wise TRACE-35 with a TRACE-35 fallback."""
        if self._crop_wise_enabled(config.DIVE_config):
            return self._select_tokens_cropwise(config, last_layer_state, any_states)
        return self._select_tokens_global(config, last_layer_state, any_states)

    def _select_tokens_cropwise(
        self, config: LlamaConfig, last_layer_state: torch.Tensor, any_states=None
    ):
        """TRACE-35 run independently inside every fixed-length visual crop.

        Mirrors the historical paper class ``DIVE(TRACE35)``: the text source is
        normalized once globally, each crop owns its own residual state, the
        per-crop budget is ``keep_total // n_crops`` plus one token for the first
        ``keep_total % n_crops`` crops, and any layout that is not a whole number
        of crops (including the fixed-576 single-crop LLaVA-1.5 layout) falls
        back to the global TRACE-35 path.
        """
        dive_config = config.DIVE_config
        img_start = int(dive_config["image_token_start_index"])
        max_tok = dive_config["max_num_trunction"]
        ratio = dive_config["reduction_ratio"]
        img_len = self._effective_image_length(config, last_layer_state)
        crop_len = int(dive_config.get("crop_token_length", self._CROP_TOKEN_LENGTH))
        device = last_layer_state.device

        if dive_config.get("dive_dump_dir"):
            return self._select_tokens_global(config, last_layer_state, any_states)
        if crop_len <= 0 or img_len <= crop_len or img_len % crop_len != 0:
            return self._select_tokens_global(config, last_layer_state, any_states)

        img_end = img_start + img_len
        keep_total = min(compute_keep_count(max_tok, img_len, ratio), img_len)
        if keep_total <= 0:
            return torch.empty(0, device=device, dtype=torch.long)

        n_crops = img_len // crop_len
        assert img_len == n_crops * crop_len, "crop-wise split assumes contiguous whole crops"
        base_keep, remainder = divmod(int(keep_total), n_crops)
        if base_keep <= 0 and remainder <= 0:
            return torch.empty(0, device=device, dtype=torch.long)

        if not getattr(self, "_crop_wise_logged", False):
            self._crop_wise_logged = True
            logger.warning(
                "DIVE crop-wise selection engaged: %d visual tokens split into %d crops of %d "
                "(%d tokens per crop, remainder %d). This is the paper DIVE(TRACE35) path; "
                "set DIVE_config['crop_wise']=False to use one global selection instead.",
                img_len,
                n_crops,
                crop_len,
                base_keep,
                remainder,
            )

        profile_enabled = bool(dive_config.get("profile_selector", False))
        marks = {}
        self._profile_mark(profile_enabled, device, marks, "start")

        text_source = self._choose_text_source(
            dive_config, last_layer_state, img_start, img_end
        )
        has_text = text_source.shape[0] > 0
        text_states = F.normalize(text_source, dim=-1) if has_text else None

        task_topm = int(dive_config.get("task_topm", 3))
        task_lambda = float(dive_config.get("task_lambda", 1.5))
        ortho_eta = float(dive_config.get("ortho_eta", 0.8))
        task_eta = float(dive_config.get("task_eta", 0.8))
        if has_text and text_states is not None:
            task_topm = max(1, min(task_topm, text_states.shape[0]))

        self._profile_mark(profile_enabled, device, marks, "init")

        retained_chunks = []
        total_refresh_count = 0
        total_halo_swaps = 0
        any_support_gate_open = False
        support_values = []
        refresh_stride = 1
        three_row_exact_refresh = False

        for crop_idx in range(n_crops):
            crop_keep = base_keep + (1 if crop_idx < remainder else 0)
            crop_keep = min(crop_keep, crop_len)
            if crop_keep <= 0:
                continue

            crop_start = img_start + crop_idx * crop_len
            crop_end = crop_start + crop_len
            raw_image_states = last_layer_state[0][crop_start:crop_end].float()
            image_states = F.normalize(raw_image_states, dim=-1)
            h_residual = image_states.clone()
            source_energy_raw = (h_residual * h_residual).sum(dim=-1).clamp_min_(0.0)
            C = text_states @ h_residual.T if has_text and text_states is not None else None

            refresh_stride, three_row_exact_refresh = self._get_refresh_stride(
                dive_config, int(text_source.shape[0]), int(crop_len), int(crop_keep)
            )

            if has_text and C is not None:
                (
                    selected,
                    initial_task_align,
                    initial_support,
                    refresh_count,
                ) = _dive31_select_text_no_dump_jit(
                    h_residual,
                    source_energy_raw,
                    C,
                    int(crop_keep),
                    int(task_topm),
                    task_lambda,
                    ortho_eta,
                    task_eta,
                    int(refresh_stride),
                    self._EPS,
                )
                total_refresh_count += int(refresh_count)
                (
                    retained_local,
                    halo_swaps,
                    support_gate_open,
                    support_value,
                ) = self._semantic_halo_repair(
                    selected,
                    selected,
                    initial_task_align,
                    initial_support,
                    crop_len,
                    int(crop_keep),
                )
                total_halo_swaps += int(halo_swaps)
                any_support_gate_open = any_support_gate_open or bool(support_gate_open)
                support_values.append(float(support_value))
            else:
                retained_local = _dive15_select_no_text_jit(
                    h_residual,
                    source_energy_raw,
                    int(crop_keep),
                    ortho_eta,
                    self._EPS,
                )

            retained_chunks.append(retained_local.long().sort().values + crop_start)

        self._profile_mark(profile_enabled, device, marks, "done")
        if profile_enabled:
            self.last_selector_profile = {
                "method": self._DIVE_NAME,
                "keep_count": int(keep_total),
                "img_len": int(img_len),
                "crop_token_length": int(crop_len),
                "num_crops": int(n_crops),
                "per_crop_base_keep": int(base_keep),
                "per_crop_remainder": int(remainder),
                "text_len": int(text_source.shape[0]),
                "task_refresh_stride": int(refresh_stride),
                "task_refresh_count": int(total_refresh_count),
                "three_row_exact_refresh": bool(three_row_exact_refresh),
                "semantic_halo_swaps": int(total_halo_swaps),
                "semantic_support": max(support_values) if support_values else 0.0,
                "semantic_support_per_crop": list(support_values),
                "semantic_support_statistic": "max_over_crops",
                "support_gate_open": bool(any_support_gate_open),
                "support_gate_policy": "budget_upper_bound",
                "no_item_sync": True,
                "scripted_loop": True,
                "dump_diagnostics": False,
                "crop_wise": True,
                "init_ms": self._profile_elapsed(profile_enabled, device, marks, "start", "init"),
                "loop_ms": self._profile_elapsed(profile_enabled, device, marks, "init", "done"),
                "total_ms": self._profile_elapsed(profile_enabled, device, marks, "start", "done"),
            }

        if not retained_chunks:
            return torch.empty(0, device=device, dtype=torch.long)
        return torch.cat(retained_chunks, dim=0)

    def _select_tokens_no_dump(
        self, config: LlamaConfig, last_layer_state: torch.Tensor, any_states=None
    ):
        """Select non-square layouts without allocating dump-only diagnostics."""
        dive_config = config.DIVE_config
        img_start = dive_config["image_token_start_index"]
        img_len = self._effective_image_length(config, last_layer_state)
        max_tok = dive_config["max_num_trunction"]
        ratio = dive_config["reduction_ratio"]
        img_end = img_start + img_len
        device = last_layer_state.device

        keep_count = min(compute_keep_count(max_tok, img_len, ratio), img_len)
        if keep_count <= 0:
            return torch.empty(0, device=device, dtype=torch.long)

        profile_enabled = bool(dive_config.get("profile_selector", False))
        marks = {}
        self._profile_mark(profile_enabled, device, marks, "start")

        raw_image_states = last_layer_state[0][img_start:img_end].float()
        image_states = F.normalize(raw_image_states, dim=-1)
        text_source = self._choose_text_source(dive_config, last_layer_state, img_start, img_end)
        has_text = text_source.shape[0] > 0
        text_states = F.normalize(text_source, dim=-1) if has_text else None
        h_residual = image_states.clone()
        source_energy_raw = (h_residual * h_residual).sum(dim=-1).clamp_min_(0.0)
        C = text_states @ h_residual.T if has_text else None

        task_topm = int(dive_config.get("task_topm", 3))
        task_lambda = float(dive_config.get("task_lambda", 1.5))
        ortho_eta = float(dive_config.get("ortho_eta", 0.8))
        task_eta = float(dive_config.get("task_eta", 0.8))
        refresh_count = 0
        refresh_stride, three_row_exact_refresh = self._get_refresh_stride(
            dive_config, int(text_source.shape[0]), img_len, keep_count
        )
        if has_text and C is not None:
            task_topm = max(1, min(task_topm, C.shape[0]))

        self._profile_mark(profile_enabled, device, marks, "init")
        initial_task_align = None
        initial_support = None
        if has_text and C is not None:
            (
                selected,
                initial_task_align,
                initial_support,
                refresh_count,
            ) = _dive31_select_text_no_dump_jit(
                h_residual,
                source_energy_raw,
                C,
                int(keep_count),
                int(task_topm),
                task_lambda,
                ortho_eta,
                task_eta,
                int(refresh_stride),
                self._EPS,
            )
        else:
            selected = _dive15_select_no_text_jit(
                h_residual, source_energy_raw, int(keep_count), ortho_eta, self._EPS
            )

        retained_local = selected
        halo_swaps = 0
        support_gate_open = False
        support_value = 0.0
        if initial_task_align is not None and initial_support is not None:
            (
                retained_local,
                halo_swaps,
                support_gate_open,
                support_value,
            ) = self._semantic_halo_repair(
                retained_local,
                retained_local,
                initial_task_align,
                initial_support,
                img_len,
                keep_count,
            )

        self._profile_mark(profile_enabled, device, marks, "done")
        if profile_enabled:
            self.last_selector_profile = {
                "method": self._DIVE_NAME,
                "keep_count": int(keep_count),
                "img_len": int(img_len),
                "text_len": int(text_source.shape[0]),
                "task_refresh_stride": int(refresh_stride),
                "task_refresh_count": int(refresh_count),
                "three_row_exact_refresh": bool(three_row_exact_refresh),
                "semantic_halo_swaps": int(halo_swaps),
                "semantic_support": support_value,
                "semantic_support_per_crop": [support_value],
                "semantic_support_statistic": "single_span",
                "support_gate_open": support_gate_open,
                "support_gate_policy": "budget_upper_bound",
                "no_item_sync": True,
                "scripted_loop": True,
                "dump_diagnostics": False,
                "init_ms": self._profile_elapsed(profile_enabled, device, marks, "start", "init"),
                "loop_ms": self._profile_elapsed(profile_enabled, device, marks, "init", "done"),
                "total_ms": self._profile_elapsed(profile_enabled, device, marks, "start", "done"),
            }

        return (retained_local.long() + img_start).sort().values

    def _merge_dropped_tokens(
        self,
        hidden_states,
        keep_indices,
        retained_idx,
        img_start,
        img_len,
        last_layer_state,
    ):
        device = hidden_states.device
        dtype = hidden_states.dtype
        hidden_dim = hidden_states.shape[-1]
        gamma = self.config.DIVE_config.get("merge_gamma", 0.2)
        if gamma == 0.0:
            return hidden_states[:, keep_indices, :]
        img_end = img_start + img_len
        all_img_idx = torch.arange(img_start, img_end, device=device)
        keep_mask = torch.zeros(img_len, device=device, dtype=torch.bool)
        keep_mask[(retained_idx - img_start).long()] = True
        dropped_idx = all_img_idx[~keep_mask]
        if dropped_idx.numel() == 0:
            return hidden_states[:, keep_indices, :]
        dropped_vecs = F.normalize(last_layer_state[0][dropped_idx], dim=-1)
        kept_vecs = F.normalize(last_layer_state[0][retained_idx], dim=-1)
        assignments = torch.mm(dropped_vecs, kept_vecs.T).argmax(dim=1)
        dropped_hidden = hidden_states[0][dropped_idx]
        merge_sum = torch.zeros(len(retained_idx), hidden_dim, device=device, dtype=dtype)
        merge_cnt = torch.zeros(len(retained_idx), device=device, dtype=dtype)
        merge_sum.scatter_add_(
            0, assignments.unsqueeze(1).expand(-1, hidden_dim), dropped_hidden
        )
        merge_cnt.scatter_add_(
            0,
            assignments,
            torch.ones(dropped_idx.numel(), device=device, dtype=dtype),
        )
        merged = (
            hidden_states[0][retained_idx]
            + gamma * merge_sum / (merge_cnt.unsqueeze(1) + 1e-6)
        )
        hidden_states = hidden_states.clone()
        hidden_states[0][retained_idx] = merged
        return hidden_states[:, keep_indices, :]

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Cannot specify both input_ids and inputs_embeds")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("Must specify input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False

        past_key_values_length = 0
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            past_key_values_length = past_key_values.get_usable_length(seq_length)

        uniform_kv_cache = self._uniform_kv_cache_enabled()
        supplied_position_ids = position_ids is not None
        # End of the original-position span this forward covers; the pruning
        # block below uses it as the hand-off for the next decode step.
        position_end = None
        if past_key_values_length == 0:
            # A fresh sequence (no past) must not inherit positions from an
            # earlier generation.
            self._set_position_state(past_key_values, None)

        if not supplied_position_ids:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            start = past_key_values_length
            state = self._cache_position_state(past_key_values)
            if past_key_values_length and uniform_kv_cache:
                if state is not None:
                    start = state
                    self._set_position_state(past_key_values, start + seq_length)
                elif (
                    self.config.DIVE_config is not None
                    and not self._dive_position_state_warned
                ):
                    # No hand-off exists for this cache: it came from another
                    # instance (e.g. a legacy tuple cache, which cannot carry
                    # the state) or the sequence has not pruned yet. Once per
                    # instance; a DIVE_config=None baseline never warns because
                    # it cannot prune and the cache length is the right axis.
                    self._dive_position_state_warned = True
                    logger.warning(
                        "DIVE: past_key_values is non-empty (%d tokens) but no "
                        "original position was recorded for it; falling back to "
                        "the cache length for position_ids. That is correct for "
                        "an unpruned cache, but a cache from a pruned sequence "
                        "(e.g. a legacy cache reused by another instance) would "
                        "re-use pruned RoPE positions. Pass the Cache object "
                        "back, or keep using the instance that pruned.",
                        past_key_values_length,
                    )
            position_end = start + seq_length
            position_ids = torch.arange(
                start,
                position_end,
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)
        elif past_key_values_length and uniform_kv_cache:
            # Caller-supplied positions are authoritative, but keep the stored
            # hand-off in sync so a later auto-position forward stays continuous.
            if self._cache_position_state(past_key_values) is not None:
                self._set_position_state(
                    past_key_values, int(position_ids.max().item()) + 1
                )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if (
            self._ASSUME_NO_PADDING
            and attention_mask is not None
            and attention_mask.dim() == 2
            and not output_attentions
        ):
            attention_mask = None

        if self._use_flash_attention_2:
            attention_mask = (
                attention_mask
                if (attention_mask is not None and 0 in attention_mask)
                else None
            )
        elif self._use_sdpa and not output_attentions:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )
        else:
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None
        prev_layer_outputs = None

        assert batch_size == 1, "batch_size > 1 not supported"

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )
            else:
                dive_config = self.config.DIVE_config
                if dive_config is not None:
                    prune_layer = dive_config["K"]
                    img_start = dive_config["image_token_start_index"]
                    img_len = dive_config["image_token_length"]
                    if (
                        prev_layer_outputs is not None
                        and decoder_layer.self_attn.layer_idx == prune_layer
                        and seq_length > 1
                        and self._prune_span_present(
                            prev_layer_outputs, img_start, img_len, seq_length
                        )
                    ):
                        device = hidden_states.device
                        last_layer_state = self.norm(prev_layer_outputs[0]).to(device)
                        if self.config.text_length is not None:
                            img_len = last_layer_state.shape[1] - self.config.text_length
                        retained_idx = self._select_tokens(
                            self.config, last_layer_state, prev_layer_outputs
                        )
                        keep_indices = self._build_keep_indices(
                            img_start, img_len, seq_length, retained_idx, device
                        )
                        if use_cache and past_key_values is not None:
                            if uniform_kv_cache:
                                # Layers < K already cached the unpruned current
                                # forward; align them with the pruned sequence.
                                updated_cache = self._uniformize_past_key_values(
                                    past_key_values,
                                    keep_indices,
                                    past_key_values_length,
                                    seq_length,
                                    prune_layer,
                                )
                                if updated_cache is not None:
                                    past_key_values = updated_cache
                                # One past the last original position of this
                                # forward (chunk-aware); avoids a CPU sync when
                                # the positions were generated here.
                                next_position = (
                                    position_end
                                    if position_end is not None
                                    else int(position_ids.max().item()) + 1
                                )
                                self._set_position_state(
                                    past_key_values, next_position
                                )
                        hidden_states = self._merge_dropped_tokens(
                            hidden_states,
                            keep_indices,
                            retained_idx,
                            img_start,
                            img_len,
                            last_layer_state,
                        )
                        if attention_mask is not None:
                            new_length = hidden_states.shape[1]
                            if attention_mask.dim() == 4:
                                # Keep the cached-prefix columns; trim the rows
                                # and the current-forward columns to the kept
                                # tokens.
                                attention_mask = attention_mask[
                                    :,
                                    :,
                                    :new_length,
                                    : past_key_values_length + new_length,
                                ]
                            elif past_key_values_length == 0:
                                # 2-D mask (flash-attention with padding, or a
                                # caller-supplied 2-D mask). Not reachable via
                                # the tested sdpa/eager paths because
                                # _ASSUME_NO_PADDING drops 2-D masks first.
                                attention_mask = attention_mask[:, :new_length]
                            else:
                                raise ValueError(
                                    "DIVE pruning with a non-empty cache requires "
                                    "a 4-D attention mask, got a "
                                    f"{attention_mask.dim()}-D mask; pass an "
                                    "attention mask that matches the pruned "
                                    "cache (or None when no padding is used)."
                                )
                        position_ids = (
                            keep_indices + past_key_values_length
                        ).unsqueeze(0)
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    return_layer_aux=self._RETURN_LAYER_AUX,
                )
            hidden_states = layer_outputs[0]
            prev_layer_outputs = layer_outputs
            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]
            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = (
                next_decoder_cache.to_legacy_cache()
                if use_legacy_cache and not bool(getattr(self, "_RETURN_DYNAMIC_CACHE", False))
                else next_decoder_cache
            )
        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache, all_hidden_states, all_self_attns]
                if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
