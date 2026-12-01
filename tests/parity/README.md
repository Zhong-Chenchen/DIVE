# DIVE parity tests

CPU-only parity checks for the paper DIVE path: the historical model is
`DIVE(TRACE35)` — TRACE-35 selection applied crop-wise over fixed 576-token
visual crops, with a TRACE-35 fallback for single-crop and non-crop layouts.

## What is asserted

`test_dive_parity.py`

1. **Golden fixtures.** `fixtures/dive_historical_fixtures.json` stores the
   retained indices that the historical DART implementation produces for the
   synthetic inputs defined in `dive_parity_common.py`. Tests compare the local
   implementation against those indices exactly (no tolerance, no re-derivation).
2. **Structural contract.** Budget split per crop
   (`65/65/64/64/64` for an uneven budget), 576 → 64/128/192 token counts,
   ascending/unique/in-range indices, `_build_keep_indices` layout, fallback
   dispatch for single-crop and ragged layouts, and `crop_wise=False` opt-out.
3. **Forward path on CPU.** Pruned sequence length, per-layer KV-cache length,
   2-D attention-mask vs. no-mask equivalence, determinism, and the unpruned
   path when `DIVE_config` is `None`.

## Fixture provenance

```
impl        : /home/anxiao/zhongchen/TokenPruning/DART/llava/model/language_model/trace/dive.py
class       : DIVE  (MRO: DIVE -> TRACE35 -> TRACE33 -> TRACE31 -> TRACE26 ->
                     TRACE25 -> TRACE24 -> TRACE22 -> TRACE15 -> TRACE10)
torch       : 2.1.2+cu121 (CPU), transformers 4.37.2
inputs      : tests/parity/dive_parity_common.py (integer arithmetic + one
              float32 division/multiplication per element, so the tensors are
              bit-identical on any CPU)
```

Regenerate (needs access to the historical tree; nothing is written outside the
repository):

```bash
cd /path/to/TokenPruning/DART
PYTHONPATH=/path/to/TokenPruning:/path/to/TokenPruning/DART \
  python /path/to/this/repo/tests/parity/extract_historical_fixtures.py \
    --impl llava.model.language_model.trace.dive \
    --out /path/to/this/repo/tests/parity/fixtures/dive_historical_fixtures.json
```

The same script also runs against this repository's implementation, which is the
cheapest way to re-check parity after a model change:

```bash
python tests/parity/extract_historical_fixtures.py \
  --impl llava.model.language_model.dive.dive --out /tmp/repo_impl.json
```

## Running

```bash
python -m pytest tests/parity -q
```

Requires `torch` (CPU is enough) plus `transformers`; the tests skip with a
clear message when either is missing. No model weights, dataset, or GPU are
needed.
