<div align="center">
  <img src="images/dive-banner-v3.png" alt="DIVE" width="400">
  <h1>🤿 DIVE: Dynamic Iterative Visual Evidence Construction<br>for Efficient Vision-Language Models</h1>
  <a href="https://github.com/Zhong-Chenchen/DIVE"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub Code"></a>
  <a href="https://arxiv.org/abs/2608.04496"><img src="https://img.shields.io/badge/arXiv-2608.04496-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2608.04496"></a>
</div>

<p align="center">Welcome to star🌟 this repo or cite✨ the paper if you find it interesting😊</p>

> **TL;DR:** We introduce DIVE, a token pruning method that iteratively construct visual evidence to identify and remove redundant visual tokens.

## ✨ Key Highlights

- ⚡ **Efficient Inference:** Achieves a **1.68× end-to-end speedup** while maintaining near-full performance.
- 🎯 **Extreme Compression:** Retains **98.2%** performance with only **64 visual tokens** (**88.9% reduction**).
- 🔄 **Dynamic Selection:** Selects complementary, prompt-relevant visual evidence through iterative residual updates.
- 🌐 **Broad Generalization:** Consistently improves image and video understanding across diverse VLM architectures.

## 🔥 News

- **`2026.08.01`** 🤗🤗 We have released DIVE, a training-free method for efficient visual-token reduction in vision-language models.
- **`2026.07.29`** 🤗🤗 The DIVE framework, LLaVA evaluation scripts, and Qwen2-VL and LLaVA-OneVision integrations are now available.

## 👀 Overview

DIVE provides a native LLaVA-1.5/1.6 language-model path using the DIVE
selector, together with Qwen2-VL and LLaVA-OneVision integrations.

<p align="center">
  <img src="images/framework.png" alt="DIVE framework" width="1000">
</p>

## 🛠 Preparation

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

## 🎯 Usage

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
See [docs/Evaluation.md](docs/Evaluation.md) for the per-benchmark table, the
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

## 📌 Citation

Please consider citing [our paper](https://arxiv.org/abs/2608.04496) if you find DIVE useful for your research.

```bibtex
@article{zhong2026dive,
  title={DIVE: Dynamic Iterative Visual Evidence Construction for Efficient Vision-Language Models},
  author={Zhong, Chen and An, Xiao and Wang, Zijie and Li, Jiepan and Yang, Guangyi and He, Wei},
  journal={arXiv preprint arXiv:2608.04496},
  year={2026},
  url={https://arxiv.org/abs/2608.04496}
}
```

## 🔑 License

This project is released under the [Apache License 2.0](LICENSE). Original
upstream copyright and license notices are retained in the source files.

## 👍 Acknowledgment

DIVE thanks the [LLaVA](https://github.com/haotian-liu/llava), [QwenVL](https://github.com/QwenLM/Qwen-VL), [DART](https://github.com/ZichenWen1/DART), and [lmms-eval](https://github.com/evolvinglmms-lab/lmms-eval) communities for their
open-source contributions.
