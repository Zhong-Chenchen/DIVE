<div align="center">
  <img src="images/dive-banner-v3.png" alt="DIVE" width="400">
  <h1>🤿 DIVE: Dynamic Iterative Visual Evidence Construction<br>for Efficient Vision-Language Models</h1>
  <a href="https://github.com/Zhong-Chenchen/DIVE"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub Code"></a>
  <a href="https://arxiv.org/abs/2608.04496"><img src="https://img.shields.io/badge/arXiv-2608.04496-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2608.04496"></a>
  <a href="https://arxiv.org/abs/2608.04496"><img src="https://img.shields.io/badge/AAAI-2027-183e6a.svg" alt="AAAI 2027"></a>
</div>

<p align="center">Welcome to star🌟 this repo or cite✨ the paper if you find it interesting😊</p>

> **TL;DR:** We introduce DIVE, a token pruning method that iteratively construct visual evidence to identify and remove redundant visual tokens.

## ✨ Key Highlights

- ⚡ **Efficient Inference:** Achieves a **1.68× speedup** while maintaining near-full performance.
- 🎯 **Extreme Compression:** Retains **98.2%** performance with **64 visual tokens** (**88.9% reduction**).
- 🔄 **Dynamic Selection:** Selects complementary, prompt-relevant visual evidence through iterative residual updates.
- 🌐 **Broad Generalization:** Consistently improves image and video understanding across diverse VLM architectures.

## 🔥 News

- **`2026.12.01`** 🎉 Our paper was accepted to the 41st AAAI Conference on Artificial Intelligence (AAAI 2027).
- **`2026.08.01`** 🤗🤗 We have released DIVE, a training-free method for efficient visual-token reduction in vision-language models.
- **`2026.07.29`** 🤗🤗 The DIVE framework, LLaVA evaluation scripts, and Qwen2-VL and LLaVA-OneVision integrations are now available.

## 👀 Overview

DIVE provides a native LLaVA-1.5/1.6 language-model path using the DIVE
selector, together with Qwen2-VL and LLaVA-OneVision integrations.

<p align="center">
  <img src="images/framework.png" alt="DIVE framework" width="1000">
</p>

## 📊 Results

<p align="center">
  <img src="docs/assets/dive-results-table.png" alt="DIVE results on LLaVA-1.5-7B under different visual-token budgets" width="100%">
</p>

<p align="center"><em>Results reproduced from Table 1 of <a href="https://arxiv.org/abs/2608.04496">arXiv:2608.04496</a>.</em></p>

## 🛠 Reproducibility

For complete environment setup, dataset preparation, evaluation commands,
generation budgets, and benchmark-specific notes, see
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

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
