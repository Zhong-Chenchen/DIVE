# Reproducibility

This document contains the complete environment setup and evaluation commands for DIVE. For a short project overview, see the [main README](../README.md).

## Preparation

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
`sqa`, `textvqa`, `vizwiz` and `ocrbench`. `vqav2.sh` and the other scripts still
expect you to edit `CKPT` inside the script.

### LLaVA-NeXT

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

For benchmark-specific dataset preparation, scoring, server submissions, and
additional options, see [docs/Evaluation.md](Evaluation.md).
