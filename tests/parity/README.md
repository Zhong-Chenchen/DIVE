# DIVE parity tests

CPU-only parity checks for the paper DIVE path: the reference model is
`DIVE(TRACE35)` — TRACE-35 selection applied crop-wise over fixed 576-token
visual crops, with a TRACE-35 fallback for single-crop and non-crop layouts.

## What is asserted

`test_dive_parity.py`

1. **Golden fixtures.** `fixtures/dive_historical_fixtures.json` stores the
   retained indices a reference DART implementation produces for the synthetic
   inputs defined in `dive_parity_common.py`. Tests compare the local
   implementation against those indices exactly (no tolerance, no re-derivation).
2. **Portability of the goldens.** `test_selection_is_stable_under_input_perturbation`
   perturbs every fixture input by 1e-6 and 1e-5 relative — orders of magnitude
   above the ~1e-7 float noise a different BLAS/`expf` can introduce — and
   requires the selected set not to move. `test_fixture_provenance_is_portable`
   checks the fixture carries module names and source digests, not host paths.
3. **Structural contract.** Budget split per crop (`65/65/64/64/64` for an
   uneven budget), crop-wise == independent per-crop selection, 576 → 64/128/192
   token counts, ascending/unique/in-range indices, `_build_keep_indices` layout,
   fallback dispatch for single-crop and ragged layouts, `crop_wise=False`
   opt-out and `crop_wise=None` (must keep the paper path), the one-shot log
   line, and the per-crop support fields in the profile.
4. **Forward path on CPU.** Pruned sequence length, per-layer KV-cache length
   (the pre-existing mismatch is asserted deliberately, see `KNOWN_ISSUES.md`),
   2-D attention-mask vs. no-mask equivalence, determinism, and the unpruned
   path when `DIVE_config` is `None`.

## Why the inputs are engineered

The greedy selector makes its decisions from float32 scores, so near-uniform
random inputs are floating-point chaotic: a 1e-7 relative input change can flip
tens of retained indices, and a fixture recorded on one host then fails on
another host with a different BLAS/`expf` path even though the code is
identical. `dive_parity_common.py` therefore builds structured inputs:

- every visual token inside a selection span is an axis vector `e_k`, so
  image-to-image dot products are exactly `0.0`/`1.0` and no residual cross-talk
  accumulates;
- the text tokens are one shared vector with a strictly decreasing ramp
  (`0.9 .. 0.1`), so consecutive text/image scores differ by `>= 7.8e-4` — about
  four orders of magnitude above platform noise;
- multi-crop layouts permute the basis index per crop, so each crop ranks
  differently and the per-crop budget split is observable.

`TIE_DEGENERATE_CASES` lists the one case that cannot have separated scores: with
no text tokens, `source_energy_raw` is the squared norm of an already-normalised
vector, i.e. exactly `1.0` for every token. Its first pick is an exact
`argmax` tie resolved by index order, so it is excluded from the perturbation
check and documented as such rather than pretending it certifies score margins.

## Fixture provenance

Recorded in `fixtures/dive_historical_fixtures.json` under `meta`:

```
impl_module   : llava.model.language_model.trace.dive      (module name only, no path)
impl_class    : DIVE
class_mro     : DIVE -> TRACE35 -> TRACE33 -> TRACE31 -> TRACE26 -> TRACE25
                -> TRACE24 -> TRACE22 -> TRACE15 -> TRACE10
source_sha256 : SHA-256 of dive.py, trace35.py, trace33.py, trace31.py,
                trace26.py, trace25.py, trace24.py, trace22.py, trace15.py,
                trace10.py, utils.py from the reference tree
torch         : 2.1.2 (CPU)
inputs        : tests/parity/dive_parity_common.py
```

The host/OS fields are provenance only: no assertion depends on them, and no
absolute path is committed. Verified to reproduce on:

| host | torch | result |
| --- | --- | --- |
| Linux x86_64 (fixture generator) | 2.1.2 | 79 passed |
| macOS arm64 | 2.1.2 | 79 passed |
| macOS arm64 | 2.15.0 | 79 passed |

Regenerate (needs a checkout of the reference tree; it is only read):

```bash
# Option A: the reference tree already importable
PYTHONPATH=<reference-root>:<reference-root-parent> \
  python tests/parity/extract_historical_fixtures.py \
    --impl llava.model.language_model.trace.dive

# Option B: pass the root explicitly (no absolute path is stored in the fixture)
python tests/parity/extract_historical_fixtures.py \
    --impl-root <reference-root> --cwd <reference-root> \
    --impl llava.model.language_model.trace.dive
```

`DIVE_REFERENCE_ROOT` works instead of `--impl-root`. The same script runs
against this repository's implementation, which is the cheapest way to re-check
parity after a model change:

```bash
python tests/parity/extract_historical_fixtures.py \
  --impl llava.model.language_model.dive.dive --out /tmp/repo_impl.json
```

Fixture inputs are generated from the reference implementation, never from the
code under test: a fixture that is re-derived from the implementation cannot
detect a regression.

## Running

```bash
python -m pytest tests/parity -q
```

Requires `torch` (CPU is enough) plus `transformers`; the tests skip with a
clear message when either is missing. No model weights, dataset, or GPU are
needed.
