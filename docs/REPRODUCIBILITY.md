# Reproducibility baseline

This document defines the reproducibility baseline for DIVE. Unless a command
explicitly names another revision, results are measured from `main` at the
current Git commit. Record that commit, the command line, model/checkpoint
identifier, dataset split, reduction ratio, visual-token budget, and generation
budget with every reported result. A result from another branch or an older
commit is not this baseline.

## Environment report

Run the read-only report before a local experiment and keep its output with the
experiment record:

```bash
python scripts/environment_report.py
```

It reports Python, key package versions, CUDA availability, the first GPU when
one is available, and the Git commit when the checkout is available. It does not
load a model, download weights, modify files, or require CUDA. Missing optional
packages are reported as unavailable.

## Local checks

The lightweight baseline checks are:

```bash
python -m compileall llava scripts
python -m pytest tests/parity
bash tests/shell/test_eval_scripts.sh
python scripts/environment_report.py
 git diff --check
```

The parity suite is CPU-only. It uses tiny synthetic inputs and retained-index
fixtures; it does not load model weights, datasets, or a GPU. The shell suite
uses a stub Python interpreter to test evaluation-script argument and failure
handling, and likewise does not run inference or download anything.

The full test command may be run with `-q` for a shorter log:

```bash
python -m pytest tests/parity -q
```

The real-weight GPU smoke path is intentionally **not** part of CI. Run it only
when a suitable GPU, checkpoint, and benchmark data are available, and record
those inputs separately. CI never downloads weights, starts a real model, or
runs an evaluation benchmark.

## Evaluation settings

For LLaVA-1.5 evaluation, use the scripts under `scripts/v1_5/eval/` and record
`MODEL`, `DATA_ROOT`, `CUDA_VISIBLE_DEVICES`, reduction ratio, and
`max_num_trunction`. The scripts pin greedy decoding defaults (`temperature=0`,
`top_p=1`, `num_beams=1`, and `seed=0`) and expose `MAX_NEW_TOKENS`; report any
override. See [Evaluation.md](Evaluation.md) for benchmark-specific budgets,
data splits, and scoring caveats.

The current DIVE configuration is the baseline configuration. In particular,
`uniform_kv_cache` defaults to enabled (`True`): the cache is made uniform at
the pruned length and original-position continuity is preserved. An explicit
`False` is an opt-out for parity/debug comparisons with the historical mixed
cache; it is not the default baseline. Likewise, the paper crop-wise path is
the default unless explicitly disabled.

## Scope and interpretation

These checks protect the current model and evaluation paths without changing
their runtime behavior. A passing CI run means the Python modules compile, the
CPU parity contract holds, and evaluation shell glue remains safe; it is not a
claim that a particular checkpoint or benchmark score was reproduced. Do not
compare scores across different commits, checkpoints, data splits, token
budgets, or generation settings without labeling the difference.
