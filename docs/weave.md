# 免训练版块级粒度编织（weave prototype）

本文件描述第二章原型实现：在**相同保留 token 预算 K** 下，把视觉 token 网格划成
block（亚 tile），逐块选择细 / 中 / 粗三档粒度，并与 tile 级基线、原生模型对比。
全部代码为新增文件，不改变既有 DIVE 实验的行为；只有显式调用
`weave.hooks.install_*` 才会在模型实例上挂载选择器。

---

## 1. 钩子插入位置

复用仓库现有 DIVE 的插入点，**不新增第二套 forward**：

```
LlamaModel.forward:
  for decoder_layer in self.layers:
      if layer_idx == DIVE_config["K"] and prev_layer_outputs is not None:
          last_layer_state = norm(prev_layer_outputs[0])   # 仅用于打分
          retained_idx    = self._select_tokens(...)       # ← weave 在此绑定
          keep_indices    = self._build_keep_indices(...)  # 前缀 + 视觉 + 后缀
          hidden_states   = self._merge_dropped_tokens(...)# ← weave 在此绑定
          attention_mask  = attention_mask[:, :, :L, :L]
          position_ids    = keep_indices.unsqueeze(0)
      layer_outputs = decoder_layer(hidden_states, ...)
```

- `--weave-layer j` 或 `DIVE_config["K"] = j` 表示：**第 0..j-1 层之后、第 j 层之前**
  执行编织。仓库默认 `j = 2`，即"第 2 个 transformer block 之后"。
- 密度/分级只使用 `prev_layer_outputs[0]`（`any_states[0]`）的 detached float 副本；
  池化后的新向量取自同一份 residual stream（与 DIVE 的 `hidden_states` 是同一张量），
  因此不会引入额外前向。
- `weave/hooks.py::install_weave` 只做两件事：
  1. 在模型实例上绑定 `_select_tokens` / `_merge_dropped_tokens`；
  2. 写入一个与 DIVE 同名的 `DIVE_config`（`Sparse/K/image_token_*` 等）。
  于是仓库原有的 `keep_indices` 构造、attention mask 切片、`position_ids` 约定
  全部原样复用，不需要复制这些逻辑。

`weave/hooks.py::weave_hidden_states` 是同一套语义的独立函数版本，供测试或自有
forward loop 使用；它显式返回 `(hidden_states, attention_mask, position_ids, step)`。

---

## 2. 张量形状约定

| 对象 | 形状 | 说明 |
| --- | --- | --- |
| 视觉 token 网格 | `[H, W, D]` | row-major，CLIP/LLaVA 展平顺序；LLaVA-1.5 为 `24 x 24`，`D=4096` |
| 视觉 token 序列 | `[H*W, D]` | `H*W = --image-token-length`（默认 576） |
| 隐藏状态 | `[1, L, D]` | 与仓库一致，仅支持 batch=1；`L = img_start + img_len + text_len` |
| 视觉区间 | `[img_start, img_start+img_len)` | `img_start = --image-token-start-index`（默认 35） |
| 4-D causal mask | `[1, 1, L, L]` | 编织后变为 `[1, 1, L', L']` |
| position ids | `[1, L]` | 编织后为 `keep_indices`（**原始绝对位置，不压缩**） |
| block 序列 | `[N_kept, D]` | 按 anchor 的原始 flat index 升序 |
| block anchor | `[N_kept]` | 每个输出 token 所属池化组的左上角原始索引 |

block 划分：`ceil(H / block_size) * ceil(W / block_size)` 个矩形块；`H` 或 `W`
不被 `block_size` 整除时，最后一行/列 block 被裁剪（不 padding），所有格子恰好
属于一个 block。非方形网格需显式给 `--grid-h/--grid-w`，否则默认按完全平方推断，
非平方时退化为 `(1, N)`（与 DIVE 的非方形 fallback 一致）。

若 `config.text_length` 已设置（`llava/eval/*.py` 的惯例：它统计的是**全部非视觉
token**，含 prefix），则视觉长度按 `img_len = L - text_length` 计算，与 DIVE 的
`_effective_image_length` 完全一致；lmms-eval 路径通常不设置该字段，此时直接使用
`--image-token-length`。

### 三档粒度（默认 `--coarse-mode mean`）

设 block 实际高宽为 `h, w`：

| 档位 | 保留 token 数 | 计算 |
| --- | --- | --- |
| `fine` | `h*w` | 原 token 全保留 |
| `medium` | `ceil(h/2) * ceil(w/2)` | 块内 2:1 池化（每轴 2×2 → 1），均值 |
| `coarse` | `1` | 整个 block 取均值（"或均值"档） |

`--coarse-mode pool` 时 coarse 改为每轴 4:1 池化：`ceil(h/4)*ceil(w/4)` 个 token。
对 4×4 block：fine / medium / coarse = 16 / 4 / 1。

输出 token 的 anchor 取池化组左上角原始索引；所有 block 的输出按 anchor 升序
拼接，因此可以直接用 `image_token_start + anchor` 作为 `keep_indices` 的视觉段，
再接回原 LLM 输入。细档单独使用时，`output.tokens` 与原始特征逐元素相同
（`tests/test_blocks.py` 验证）。

---

## 3. 预算分配

`weave/budget.py::allocate_granularity`：

1. 所有 block 初始化为**最粗的允许档位**（默认 coarse）。
2. 候选升级的优先级为 `密度收益 / 新增 token 数`，其中
   `收益 = density * (n_next^alpha - n_cur^alpha)`，默认 `alpha=0.5`（边际递减）。
3. 按优先级弹出升级，只有 `cost <= 剩余预算` 才执行；总 token 数始终 `<= K`。
4. `--levels` 可限制允许档位，例如 `--levels fine,coarse` 禁用 medium。

边界：

- `K >= fine_total`：全部 fine，`unused_budget = K - fine_total`。
- `K < coarse_total`（连最粗档都放不下）：保留密度最高的 `K` 个 block，每块 1 个
  均值 token，其余 block 丢弃（`active=False`、`truncated=True`），总数恰为
  `min(K, B)`。该 fallback 固定使用 mean 表示，因此 `--coarse-mode pool` 在
  `K < coarse_total` 时会偏保守，但总数仍严格 `<= K`。
- `K = 0`：视觉 token 全丢弃，不崩溃。
- 因为是固定优先级的增量升级，`total(K)` 对 `K` 单调不减（单测覆盖全区间）。

---

## 4. 与 DIVE 的差异

| 维度 | DIVE（现有） | weave（本原型） |
| --- | --- | --- |
| 分配粒度 | 扁平 token 级 | block（亚 tile）级 |
| 选择方式 | 迭代 residual / text 对齐 | 训练无关密度 + 贪心预算升级 |
| 输出表示 | 只保留原 token（可加 merge） | 细/中/粗三档，池化产生新 token |
| 位置同步 | `position_ids = keep_indices` | 同左（完全复用） |
| 插入层 | `DIVE_config["K"]` | 同左（`--weave-layer`） |
| 是否需要训练 | 否 | 否 |

相同点：都在第 j 层前用上一层输出打分；都保持视觉 token 原始顺序；都只支持
batch=1；都不改模型权重。

---

## 5. 训练无关的边界

本轮**只做**：

- 训练无关的块级密度度量（`dispersion` / `highfreq`）；
- 整数预算下的贪心粒度分配；
- 池化后的 token 直接写回 residual stream；
- 推理期统计（保留 token 数、显存、prefill 时延）。

本轮**不做**：

- 不训练 router / adapter / LoRA，不做自蒸馏；
- 不缓存数据集统计量，不按 benchmark 调参；
- 不改任何既有脚本、既有实验配置或结论；
- 不下载数据集或权重，不跑全量基准。

密度计算全部在 `torch.no_grad` 语义下（输入先 `.detach().float()`），因此即使
上游要求梯度，选择过程也不会反传到视觉编码器。

---

## 6. 参数速查

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--method` | `weave` | `vanilla` / `tile` / `weave` |
| `--budget` | `128` | 总保留视觉 token 预算 K |
| `--block-size` | `4` | block 高/宽（亚 tile） |
| `--block-size-w` | `0` | 0 表示与 `--block-size` 相同 |
| `--levels` | `fine,medium,coarse` | 允许的粒度档位 |
| `--density` | `dispersion` | `dispersion` / `highfreq` |
| `--density-mode` | `variance` | `variance` / `cosine`（仅 dispersion） |
| `--coarse-mode` | `mean` | `mean` / `pool` |
| `--budget-alpha` | `0.5` | 贪心收益的边际递减指数 |
| `--weave-layer` | `2` | 第 j 层之后（DIVE `K`） |
| `--image-token-start-index` | `35` | 视觉段起始位置 |
| `--image-token-length` | `576` | 视觉 token 数（LLaVA-1.5） |
| `--grid-h` / `--grid-w` | `0` | 0 表示自动推断 |
| `--tile-size` | `4` | tile 基线 tile 尺寸 |
| `--tile-ratio` | `0` | >0 时 tile 基线改用 `ratio * H * W` 作为预算 |
| `--task` | `textvqa_val` | lmms-eval task 名 |
| `--limit` | `None` | 默认全量；小样本冒烟用 `--limit 8` |
| `--output` | 自动 | JSON 输出路径 |
| `--dry-run` | off | 不加载权重，只做形状/参数校验 |

---

## 7. 209 上执行的三条命令

在 209 的仓库根目录（已 `conda activate DIVE`、已准备 LLaVA-1.5-7B 权重）执行。
三条命令使用同一预算 `K=128`、同一 task，便于直接对照。

```bash
cd /path/to/DIVE
export CKPT=/path/to/llava-v1.5-7b
export TASK=textvqa_val
export K=128

# 1) 原生（不裁剪，576 visual tokens）
CUDA_VISIBLE_DEVICES=0 python scripts/run_weave_eval.py \
  --method vanilla \
  --model-path "$CKPT" \
  --task "$TASK" \
  --budget "$K" \
  --output "results/weave/vanilla_${TASK}_K${K}.json"

# 2) tile 级基线（4x4 tile，tile 内均匀保留）
CUDA_VISIBLE_DEVICES=0 python scripts/run_weave_eval.py \
  --method tile \
  --model-path "$CKPT" \
  --task "$TASK" \
  --budget "$K" \
  --tile-size 4 \
  --tile-ratio 0 \
  --density dispersion \
  --output "results/weave/tile_${TASK}_K${K}.json"

# 3) 块级粒度编织（4x4 block，细/中/粗三档）
CUDA_VISIBLE_DEVICES=0 python scripts/run_weave_eval.py \
  --method weave \
  --model-path "$CKPT" \
  --task "$TASK" \
  --budget "$K" \
  --block-size 4 \
  --levels fine,medium,coarse \
  --density dispersion \
  --density-mode variance \
  --weave-layer 2 \
  --image-token-start-index 35 \
  --image-token-length 576 \
  --output "results/weave/weave_${TASK}_K${K}.json"
```

小样本冒烟测试时，在下面每条命令末尾加上 `--limit 8` 即可（三种方法都生效）：

- 原生：`... --output "results/weave/vanilla_${TASK}_K${K}.json" --limit 8`
- tile 基线：`... --output "results/weave/tile_${TASK}_K${K}.json" --limit 8`
- weave：`... --output "results/weave/weave_${TASK}_K${K}.json" --limit 8`

`--tile-ratio 0` 表示 tile 基线也使用 `--budget`；若希望按比例跑基线，可改为
`--tile-ratio 0.2222`（此时 tile 预算 = `round(0.2222 * 576)`）。

### 预期产物

每次运行写一个 JSON（默认在 `results/weave/`，上例显式指定）：

```
results/weave/vanilla_textvqa_val_K128.json
results/weave/tile_textvqa_val_K128.json
results/weave/weave_textvqa_val_K128.json
```

JSON 关键字段：

- `metrics.<task>`：lmms-eval 任务指标（如 `textvqa_val` 的 `accuracy`）；
- `samples_evaluated`：实际参与评测的样本数；用 `--limit 8` 冒烟时应等于 8，
  `args.limit` 保留传入的原值；
- `avg_retained_tokens` / `avg_original_visual_tokens` / `compression_ratio`：
  平均保留 token 数、原始视觉 token 数、压缩率；
- `peak_gpu_mem_mb`：`torch.cuda.max_memory_allocated()`；
- `prefill_latency`：CUDA events 测得的 prefill 时延
  （`mean_ms` / `p50_ms` / `p90_ms` / `count`）；
- `records.level_blocks_avg`：每样本平均每档 block 数；
- `args`：完整参数，便于复现。

先做一次不加载权重的形状校验（本机/209 都可）：

```bash
python scripts/run_weave_eval.py --dry-run --method weave --budget 128
python scripts/run_weave_eval.py --dry-run --method tile --budget 128
python scripts/run_weave_eval.py --dry-run --method vanilla --budget 128
```

冒烟（每个方法只看 8 条样本，产物同上但指标波动大；`samples_evaluated` 应为 8）：

```bash
python scripts/run_weave_eval.py --method weave --model-path "$CKPT" \
  --task textvqa_val --budget 128 --limit 8 \
  --output results/weave/smoke_weave_textvqa_K128.json
```

---

## 8. 单测与基线入口

```bash
pytest tests/ -q
python -m baselines.tile_dip --grid-h 24 --grid-w 24 --tile-size 4 --tile-ratio 0.2222
```

`baselines/tile_dip.py` 是"简化实现，仅用于内部对照"，没有从
VisionXLab/LRS-VQA 或任何外部仓库拷贝代码。

---

## 9. 接入遥感基准前需要做的事

当前仓库的 lmms-eval task 集合中没有 **MME-RealWorld-RS** 与 **LRS-VQA**，因此
`scripts/run_weave_eval.py` 目前只能直接跑仓库已有的通用基准（如 `textvqa_val`、
`pope`、`mme`、`mme_realworld` 等）。接入遥感对比前需要补齐以下内容（本次只列
清单，不实现）：

- [ ] 新增 **MME-RealWorld-RS** 的 task 配置与数据适配；当前只有通用的
      `mme_realworld`，没有 RS 子集。
- [ ] 新增 **LRS-VQA** 的 task 配置与数据适配；当前仓库没有该 task。
- [ ] LRS-VQA 的开放式答案需要 WordNet 语义相似度打分，阈值 0.8；未接入前
      开放式指标不可比。
- [ ] MME-RealWorld-RS 需使用官方评测脚本，但要删除 prompt 中的
      `The best answer is:`；否则答案抽取与匹配会偏移。
- [ ] 对齐两个 task 的图像预处理及 `--image-token-start-index` /
      `--image-token-length` / `--grid-h` / `--grid-w` 约定；否则 weave/tile
      的视觉段定位可能错误。

影响：在上述 task 落地前，第 7 节的三条 209 命令（以及任意 `--task` 取值）只能
指向仓库现有的通用基准，无法直接产出 MME-RealWorld-RS / LRS-VQA 的指标、压缩率
与 prefill 时延。

---

## 10. 离线冒烟

两种冒烟都**不访问 HuggingFace Hub、不下载数据集**：模型必须是本地目录，脚本会
强制 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`，LM/tokenizer 使用
`local_files_only=True`。**仅设置 `HF_HUB_OFFLINE=1` 不会把 `mm_vision_tower`
里的 HF 名称变成本地路径**；如果本地 checkpoint 的该字段仍是
`openai/clip-vit-large-patch14-336` 之类的名称，请追加
`--vision-tower /path/to/clip-vit-large-patch14-336` 指向本地 CLIP 目录（脚本会
先覆盖 `mm_vision_tower` 再构造 vision tower）。这两个冒烟只用于验证**管线通畅
与数值自洽**，**不作为正式基准分数**。

### 10.1 单图前向冒烟（不需要任何数据集）

真实样例图（209 上已存在，不要下载）：

```bash
cd "$(git rev-parse --show-toplevel)"
export CKPT=/home/anxiao/Checkpoints/llava-v1.5-7b
export IMG=/data/zhongchen/Data/item36-20261130/textvqa-smoke/images/003a8ae2ef43b901.jpg
export Q="what is the brand of this camera?"

# vanilla
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_forward.py \
  --model-path "$CKPT" --image "$IMG" --question "$Q" \
  --method vanilla --budget 128 --max-new-tokens 32 \
  --output results/weave/smoke_forward_vanilla.json

# tile
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_forward.py \
  --model-path "$CKPT" --image "$IMG" --question "$Q" \
  --method tile --budget 128 --tile-size 4 --max-new-tokens 32 \
  --output results/weave/smoke_forward_tile.json

# weave
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_forward.py \
  --model-path "$CKPT" --image "$IMG" --question "$Q" \
  --method weave --budget 128 --block-size 4 \
  --levels fine,medium,coarse --weave-layer 2 \
  --image-token-start-index 35 --image-token-length 576 \
  --max-new-tokens 32 \
  --output results/weave/smoke_forward_weave.json
```

若 `mm_vision_tower` 不是可用的本地目录，在每条命令后追加
`--vision-tower /path/to/clip-vit-large-patch14-336`。输出 JSON 指标键：
`answer`（空答案另有 `answer_empty`）、`retained_tokens`、
`original_visual_tokens`、`compression_ratio`、`peak_gpu_mem_mb`、
`prefill_latency_ms`、`level_blocks`（`fine` / `medium` / `coarse` 实际 block 数）。

### 10.2 本地 manifest 冒烟

真实 manifest 是 **JSONL**（一行一个 JSON 对象），字段与 209 一致：

```json
{"question_id": 34602, "image_id": "003a8ae2ef43b901", "question": "what is the brand of this camera?", "answers": ["nous les gosses", "dakota", "dakota", "nous les gosses", "nikon", "canon", "dakota", "nikon", "canon", "nous les gosses"], "set_name": "val", "image": "/data/zhongchen/Data/item36-20261130/textvqa-smoke/images/003a8ae2ef43b901.jpg", "image_size": [1024, 664]}
```

`answers` 至少 10 条时使用真实标注口径；顺序与重复必须保留，禁止去重或排序。
代码也兼容 JSON 数组和旧别名（`image_path`/`img`、`query`/`prompt`、
`answer`/`gt_answers`），主路径仍是上面的 JSONL；图像只认 `image` 字段，
可用 `--image-root /other/images` 覆盖镜像前缀（绝对路径取 basename 拼到新根，
相对路径保留相对结构）。

```bash
cd "$(git rev-parse --show-toplevel)"
export CKPT=/home/anxiao/Checkpoints/llava-v1.5-7b
export MANIFEST=/home/zhongchen/Code/TokenPruning/runs/item36-20261130/textvqa-smoke/manifest.jsonl

# vanilla
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_manifest.py \
  --manifest "$MANIFEST" --model-path "$CKPT" --method vanilla \
  --limit 8 --budget 128 --scoring textvqa \
  --max-new-tokens 32 \
  --output results/weave/smoke_manifest_vanilla.json

# tile
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_manifest.py \
  --manifest "$MANIFEST" --model-path "$CKPT" --method tile \
  --limit 8 --budget 128 --scoring textvqa \
  --tile-size 4 --max-new-tokens 32 \
  --output results/weave/smoke_manifest_tile.json

# weave
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_manifest.py \
  --manifest "$MANIFEST" --model-path "$CKPT" --method weave \
  --limit 8 --budget 128 --scoring textvqa \
  --block-size 4 --levels fine,medium,coarse --weave-layer 2 \
  --image-token-start-index 35 --image-token-length 576 \
  --max-new-tokens 32 \
  --output results/weave/smoke_manifest_weave.json
```

判分默认 `--scoring textvqa`，直接复用
`llava.eval.m4c_evaluator.TextVQAAccuracyEvaluator`（EvalAI 归一化 + 10 位
标注者 leave-one-out 共识，单题 0/0.3/0.6/0.9/1）。`--scoring exact` 是归一化
首个答案精确匹配，`--scoring lenient` 是多答案任一匹配，仅作附加对照。
输出 JSON 指标键：`samples_evaluated`、`accuracy`（TextVQA 软分均值，0..1）、
`correct`（满分题数）、`errors`、`avg_retained_tokens`、
`avg_original_visual_tokens`、`compression_ratio`、`level_blocks_avg`、
`prefill_latency`，以及逐样本 `results[].score` / `results[].prediction`。
prompt 只使用 manifest 的 `question`，不注入任何参考答案或 OCR 文本。

### 10.3 dry-run 自检

不加载权重，只验证参数解析、manifest 读取与形状：

```bash
python scripts/smoke_forward.py --dry-run --method weave --budget 128
python scripts/run_local_manifest.py --manifest "$MANIFEST" --limit 8 --dry-run
```
