# Known issues

Tracked correctness issues in the DIVE model path. Each entry says whether it is
still open and, when it is fixed, which switch keeps the old behaviour for parity
runs.

## 1. KV cache mixed lengths across the DIVE pruning layer — FIXED

Tracked as [Zhong-Chenchen/DIVE#4](https://github.com/Zhong-Chenchen/DIVE/issues/4).

After the visual span is pruned at layer `K`, the returned cache holds the
unpruned key/value length for layers `< K` and the pruned length for layers
`>= K`:

```
3-layer tiny model, prefill   -> [631, 119, 119]
one decode step               -> [632, 120, 120]
```

Consequences, as measured on `16473a3`:

* layers `< K` attend over the full uncompressed visual span for the whole
  generation, and the memory win of pruning applies only to layers `>= K`;
* a decode step that builds a 4-D causal mask (`output_attentions=True`, eager
  attention, or any caller-supplied 4-D mask) raises
  `ValueError: Attention mask should be of size (1, 1, 1, 120), but is
  torch.Size([1, 1, 1, 632])`: the mask is sized from layer 0's 632 keys and no
  length fits the 120-key layers. 2-D masks hid this because
  `_ASSUME_NO_PADDING` drops them when no attention output is requested;
* `position_ids` themselves were **not** wrong before the fix. Pre-fix decode
  continued at `631, 632, ...` because `get_usable_length` reads layer 0's cache
  (631). The position hand-off below is needed *because* option A shrinks layer
  0's cache: a naive slice would restart decode at the pruned length (119) while
  the cached keys still carry original RoPE positions.

Status: **fixed** ([PR #5](https://github.com/Zhong-Chenchen/DIVE/pull/5), option
A: uniform KV-cache lengths plus original-position continuity).

* At the pruning point the cache of layers `< K` is sliced by `keep_indices`
  (only the current-forward portion, offset by the past length, so previously
  cached tokens are untouched). A `DynamicCache` is rewritten in place; legacy
  tuple caches are rebuilt defensively (unreachable through `forward`, which
  converts them first). Layers whose cached length is unexpected are skipped
  with a warning instead of silently producing a mixed cache. Batch size stays 1.
* The probe now caches `[119, 119, 119]` after prefill and `[120, 120, 120]`
  after one decode step; the maximum cache length equals the pruned length, and
  one 4-D mask fits every layer.
* Decode positions follow the original (unpruned) axis: pruning records one past
  the last original position of that forward
  (`past_key_values_length + seq_length`, or `position_ids.max() + 1` when the
  caller supplies positions), on the model instance and on the `Cache` object
  when one is passed back. Later forwards with a non-empty cache and caller
  `position_ids=None` start there and advance; the state resets at the start of
  every fresh sequence (including the non-pruning `DIVE_config = None` baseline
  path). Caller-supplied `position_ids` are not replaced by the hand-off (they
  only update it), but the pruning layer always re-indexes `position_ids` to the
  kept original positions, including when they were supplied. A cache that has
  no recorded hand-off (a legacy tuple reused by another instance, or an
  incremental prefill before the pruning forward) falls back to the cache length
  and logs one warning per instance when `DIVE_config` is set; a
  `DIVE_config = None` baseline never warns because it cannot prune. Legacy
  tuple caches (the default return value) cannot carry the state, so they rely
  on the model instance.
* Chunked forwards: a forward with a non-empty cache prunes correctly when the
  image span lies inside that chunk (chunk-relative
  `image_token_start_index`/`image_token_length`); `position_ids` are offset by
  the past length and the 4-D mask is trimmed to the pruned rows/columns. A chunk
  that splits the image span itself is still unsupported (the selector indexes
  the span inside the current chunk).
* Pruning precondition: the pruning layer only runs when the whole visual span is
  part of the current forward (`image_token_start_index + image_token_length <=
  seq_length`). Decode steps and text-only forwards can have `seq_length > 1`
  without holding the visual tokens and no longer enter the selector.
* `generate` contract: because the pruned cache is shorter than the token
  history, callers that slice `input_ids` by the cached length must use the
  original processed-token count. `LlavaLlamaForCausalLM`'s
  `prepare_inputs_for_generation` now uses `_dive_next_position_id` for this; the
  `_DROP_GENERATION_ATTENTION_MASK` fast path assumes cache length == history
  length and must stay off with `uniform_kv_cache`.
* Config switch: `DIVE_config["uniform_kv_cache"]`, default `True`. An explicit
  `False` (or `0`/`0.0`) restores the historical mixed cache *and* the old
  cache-length-based positions for parity/debug runs; unset/`None` keeps the fix;
  any other value (e.g. the string `"false"` from a YAML/JSON template) keeps the
  fix and logs a warning rather than relying on Python truthiness.
* **Behaviour change by default:** `uniform_kv_cache=True` changes decode
  numerics. Layers `< K` no longer attend over the visual tokens that were
  pruned, so published evaluation numbers will move for anyone running the new
  `main`. Prefill logits are unchanged; decode logits are expected to change.
  Set `"uniform_kv_cache": false` in the config to reproduce pre-fix numbers.

Test evidence (CPU only, no weights, `torch==2.1.2`, `transformers==4.37.2`):

```
python -m pytest tests/parity/test_dive_kv_cache.py -> 37 passed
python -m pytest tests/parity                     -> 116 passed
generate smoke test                               -> 100 in-process + 50 pytest runs, 0 failures
```

The new file asserts the uniform lengths, the pruned maximum, the
`uniform_kv_cache=False` fallback `[631, 119, 119]`/`[632, 120, 120]`, unchanged
prefill logits, the 4-D-mask `ValueError` regression, position continuity/reset
(including a non-pruning follow-up sequence), explicit-position sync, the
cache-carried hand-off, chunked prefill with `past > 0`, skipped-layer warnings,
legacy-cache slicing, the `generate` smoke test, and the real
`LlavaLlamaForCausalLM.generate`/`prepare_inputs_for_generation` path (selector
runs on prefill only, decode forwards carry one token, uniform cache grows
119 -> 120 -> 121 on the original position axis).
`tests/parity/test_dive_parity.py::test_forward_prunes_single_crop_span` was
updated deliberately to assert the uniform lengths it used to pin as mixed.

### GPU validation (LLaVA-1.5-7B, real weights, GPU 0, `ce944f7`+)

The first GPU run of this fix (`dcd3bc6`) failed in the real `generate` path:
with `uniform_kv_cache=True` the pruned cache is shorter than the token history,
`prepare_inputs_for_generation` sliced the resent ids by the *cached* length, and
the first decode forward arrived with 2 tokens. `DIVE.forward` re-entered the
selector with `last_layer_state` `(1, 2, 4096)` and raised
`RuntimeError: The shape of the mask [576] ... indexed tensor [0]`. Fixed by the
pruning precondition plus the `prepare_inputs_for_generation` hand-off above;
`uniform_kv_cache=False` never showed the failure because its layer-0 cache
length still equals the token history.

Re-validated on 209 with `torch` CUDA build, `transformers==4.37.2`,
`/home/zhongchen/orca/workspaces/DIVE/pr5-gpu-validation`:

```
K=2, image span 576 @ 35, budget 64, prompt 624 tokens, 8 new tokens
uniform_kv_cache=False  prefill cache [624, 624, 112, ...]  decode [625, 625, 113, ...]
uniform_kv_cache=True   prefill cache [112, 112, 112, ...]  decode [113, 113, 113, ...]
prefill logits            torch.equal            -> True (max abs diff 0.0)
selector calls            prefill only           -> 1 per mode
first decode seq_length                          -> 1 in every decode step
first decode positions                           -> 624 (original axis)
generated text (greedy, 8 tokens)                -> "The image is a close-up of" in both modes
```

Not covered here: benchmark before/after numbers for the deliberate
decode-numerics change (decode logits move because layers `< K` no longer see
the pruned visual tokens; the tiny GPU smoke happened to produce the same greedy
sequence in both modes), and the alternative implementation that recomputes RoPE
on cached keys instead of continuing original positions.
Long-context ceiling: positions follow the unpruned axis, so a prompt pruned from
~2k to ~200 tokens starts decoding at ~2048 and reaches
`max_position_embeddings` (4096 for LLaVA-1.5) after ~2k generated tokens instead
of ~3.9k. See `dive.py`'s module docstring for the remaining limitations.
