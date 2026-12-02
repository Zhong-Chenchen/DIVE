# DIVE architecture baseline

The repository's current baseline is the implementation on `main` at the
recorded commit. This page describes the existing paths; it does not introduce
an alternate runtime path.

## Model path

LLaVA model construction enters `llava/model/language_model/llava_llama.py` and
uses the DIVE language model under `llava/model/language_model/dive/`. The DIVE
selector runs at the configured layer `K` when the complete visual span is
present in the current forward. It uses the paper DIVE(TRACE35) selection path:
whole 576-token crops use crop-wise budgets, while single-crop and ragged spans
use the TRACE-35 fallback. The crop-wise behavior is the default; an explicit
`DIVE_config["crop_wise"] = False` is an opt-out.

Pruning removes visual tokens from the hidden-state sequence and updates the
attention/cache inputs for subsequent layers. This repository supports both
prefill and cached decode, with batch size one as the existing model contract.
The model and evaluation scripts are outside the scope of the reproducibility
CI changes.

## KV-cache and positions

`DIVE_config["uniform_kv_cache"]` defaults to enabled. At the pruning point,
cache entries from earlier layers are sliced to the retained positions so all
layers have the pruned cache length. The model keeps the next original position
for cached decoding, preserving the RoPE position axis even though visual
sequence entries were removed. Explicit `False` (or `0`/`0.0`) is retained as a
parity/debug opt-out that restores the historical mixed cache; `None` and an
unset key keep the fix enabled. A non-boolean value such as the string
`"false"` does not disable the fix.

The generation adapter accounts for the difference between the original token
history and the shorter uniform cache. A fresh sequence resets the position
hand-off; caller-provided position IDs remain authoritative while updating the
continuation state.

## Verification boundaries

`tests/parity` checks the selector and tiny forward/cache behavior on CPU using
synthetic inputs. `tests/shell/test_eval_scripts.sh` checks evaluation shell
argument and failure handling with a stub interpreter. Neither test loads real
weights or benchmark data. Real-weight GPU smoke tests are useful for a local
experiment but are deliberately excluded from GitHub Actions, which has no
GPU and must not download checkpoints.

The reproducibility work adds only CI, documentation, development test
configuration, and a read-only environment report. It does not alter model
forward/generate logic, configuration semantics, evaluation scripts, fixtures,
or runtime dependencies.
