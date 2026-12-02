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

Consequences: layer 0 attends over the full uncompressed visual span while later
layers attend over the pruned one, `position_ids` jump from the pruned indices,
and the memory win of pruning is one layer smaller than intended. Nothing raises,
because 1-token decode queries never validate their query length against the
causal mask.

Status: **fixed** ([PR #5](https://github.com/Zhong-Chenchen/DIVE/pull/5), option
A: uniform KV-cache lengths plus original-position continuity).

* At the pruning point the cache of layers `< K` is sliced by `keep_indices`
  (only the current-forward portion, offset by the past length, so previously
  cached tokens are untouched). A `DynamicCache` is rewritten in place; legacy
  tuple caches are rebuilt defensively. Batch size stays 1.
* The same probe now caches `[119, 119, 119]` after prefill and
  `[120, 120, 120]` after one decode step, and the maximum cache length equals
  the pruned length, i.e. the memory win applies to every layer.
* Decode positions continue from the original axis: pruning records
  `max(keep_indices) + 1` (`631` for the probe layout) in
  `model._dive_next_position_id`, later forwards with a non-empty cache and
  caller `position_ids=None` start there and advance, the state resets at the
  start of every fresh sequence, and explicitly supplied `position_ids` are
  never overridden.
* Config switch: `DIVE_config["uniform_kv_cache"]`, default `True`. Only an
  explicit `False` (or `0`) restores the historical mixed cache *and* the old
  cache-length-based positions, for parity/debug runs; an unset value or `None`
  keeps the fix. Prefill logits are unchanged in both modes; decode logits may
  change because positions no longer restart at the pruned length.

Test evidence (CPU only, no weights):

```
tests/parity/test_dive_kv_cache.py  16 passed
tests/parity (whole directory)      95 passed
```

The new file asserts the uniform lengths, the pruned maximum, the
`uniform_kv_cache=False` fallback `[631, 119, 119]`/`[632, 120, 120]`, unchanged
prefill logits, position continuity/reset, the chunked-forward and legacy-cache
slicing, and a `generate` smoke test. `tests/parity/test_dive_parity.py`
(`test_forward_prunes_single_crop_span`) was updated deliberately to assert the
uniform lengths it used to pin as mixed.

Not covered here: GPU/real-weight validation, chunked prefill where the image
span straddles chunks (the selector and this fix both only prune inside one
forward), and the alternative implementation that recomputes RoPE on cached keys
instead of continuing original positions. See `dive.py`'s module docstring for
the limitations.
