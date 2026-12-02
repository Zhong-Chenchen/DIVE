# Known issues

Tracked correctness issues that are **not** fixed in the current change because
fixing them would alter the paper's numbers.

## 1. KV cache has mixed lengths across the DIVE pruning layer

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

Status: **pre-existing behaviour**, identical on `main` and in the historical
`TRACE10.forward` that the paper path was aligned with. The parity change keeps
it on purpose so published numbers remain comparable; the per-layer lengths are
asserted in `tests/parity/test_dive_parity.py`
(`test_forward_prunes_single_crop_span`) so a future fix must update the test
deliberately. A fix has to slice the caches of layers `< K` down to the kept
indices after pruning and be validated as a separate numeric change.
