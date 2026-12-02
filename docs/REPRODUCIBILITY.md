# Reproducibility baseline

This document defines the reproducibility baseline for DIVE. Unless a command
explicitly names another revision, results are measured from `main` at the
current Git commit. Record that commit, the command line, model/checkpoint
identifier, dataset split, reduction ratio, visual-token budget, and generation
budget with every reported result. A result from another branch or an older
commit is not this baseline.

## Preparation

Run the following commands from the repository root unless otherwise noted.

### LLaVA

```bash
conda create -n DIVE python=3.10 -y
conda activate DIVE
pip install -e .
pip install flash-attn --no-build-isolation
```

Download the benchmark assets from their official sources and extract them
under `./playground/data/eval`.

### Qwen2-VL

```bash
conda create -n DIVE_Qwen2VL python=3.10 -y
conda activate DIVE_Qwen2VL
cd othermodels/qwen2_vl/transformers && pip install -e .
pip install accelerate qwen-vl-utils[decord]
pip install flash-attn --no-build-isolation
cd ../../../lmms-eval && pip install -e .
```

Return to the repository root (`cd ..`) before running the usage commands below.

## Usage

### LLaVA-1.5

```bash
MODEL=/path/to/checkpoint \
DATA_ROOT=./playground/data/eval \
bash scripts/v1_5/eval/[benchmark].sh [reduction_ratio] [max_num_trunction]
```

`MODEL` is required (`MODEL_NAME` defaults to its basename); `DATA_ROOT`
defaults to `./playground/data/eval`, and `OUT_DIR` can point the answers at a
per-run directory. The scripts use greedy decoding (`temperature 0`,
`top_p 1.0`, `num_beams 1`, `seed 0`, which are also the entrypoint defaults
now) and pass an explicit `max_new_tokens` per benchmark, so a benchmark run is
reproducible from the command line alone.

The per-benchmark budgets are the DART/paper ones (SQA 16, GQA/MME 16, POPE/
OCRBench 128, TextVQA/VizWiz 1024) and are overridable with `MAX_NEW_TOKENS`.
They are not all the same as upstream LLaVA (SQA 1024) or this repo's earlier
runs (TextVQA/VizWiz 128), so numbers produced with different budgets are not
directly comparable - use `MAX_NEW_TOKENS=...` to reproduce the older numbers.
See [docs/Evaluation.md](Evaluation.md) for the per-benchmark table, the
official scoring servers, and the VizWiz val/test caveat.

```bash
MODEL=liuhaotian/llava-v1.5-7b CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/textvqa.sh 0.778 128
MODEL=liuhaotian/llava-v1.5-7b CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/pope.sh 0.778 128
MODEL=liuhaotian/llava-v1.5-7b CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mme.sh 0.778 128
MODEL=liuhaotian/llava-v1.5-7b CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/ocrbench.sh 0.778 128
```

The scripts that use the `MODEL`/`DATA_ROOT` interface are `gqa`, `mme`, `pope`,
`sqa`, `textvqa`, `vizwiz` and `ocrbench`. The other scripts use their own
checkpoint settings: for example, edit `MODEL` (checkpoint path) and `CKPT`
(output label) in `vqav2.sh` before running it.

### LLaVA-NeXT

Set `CKPT` in the chosen script to the checkpoint path before running it.
For example, `pope.sh` sets `CUDA_VISIBLE_DEVICES=0` internally.

```bash
bash scripts/v1_6/eval/[benchmark].sh [reduction_ratio] [max_num_trunction]
```

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_6/eval/pope.sh 0.778 128
```

### Qwen2-VL

```bash
cd othermodels/qwen2_vl
bash eval_scripts/lmms_eval.sh True [reduction_ratio]
```

The launcher defaults to eight processes and the MME task; adjust its settings
for your hardware and evaluation task.

For benchmark-specific dataset preparation, scoring, server submissions, and
additional options, see [docs/Evaluation.md](Evaluation.md).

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
