# Evaluation

In LLaVA-1.5, we evaluate models on a diverse set of 12 benchmarks. To ensure the reproducibility, we evaluate the models with greedy decoding. We do not evaluate using beam search to make the inference process consistent with the chat demo of real-time outputs.

Currently, we mostly utilize the official toolkit or server for the evaluation.

## Generation settings

The DIVE evaluation scripts pin the decoding configuration so that two runs of
the same command produce the same answers file. `temperature 0` is also the
*entrypoint* default now, so a bare
`python -m llava.eval.model_vqa_loader ...` is greedy too and does not silently
sample.

| setting | value | why |
| --- | --- | --- |
| `temperature` | `0` (default in the three entrypoints, passed by every script) | greedy decoding, matches the chat demo |
| `top_p` | `1.0` | sampling is off; `top_p` must not silently perturb greedy runs. The entrypoints print a warning if `temperature > 0` with `top_p >= 1.0`, because such runs are seed-dependent and not comparable to greedy runs |
| `num_beams` | `1` | no beam search, same reason as upstream LLaVA |
| `seed` | `0` | seeds python/numpy/torch before inference and is recorded in each answer row |
| `num_workers` (DataLoader) | `0` | keeps image decoding in the main process so a missing image raises one clear row-level error instead of a worker-traceback; rows are emitted in question-file order for any worker count (`shuffle=False`). Set `NUM_WORKERS=4` if image loading is the bottleneck |
| `max_new_tokens` | `16` (GQA, MME, SQA) / `128` (POPE, OCRBench) / `1024` (TextVQA, VizWiz) | per-benchmark answer budget; **overridable with `MAX_NEW_TOKENS`** |

`max_new_tokens` used to be hardcoded in the Python entrypoints (SQA `1024`,
OCRBench `128`) and left at its default (`128`) for everything else, so the
budget silently depended on which entrypoint the script happened to call. It is
now an explicit flag, the scripts always pass it, and
`model_vqa_loader.py` records the generation kwargs and the number of generated
tokens in the `metadata` field of every answer row.

### Budgets are not comparable across settings

The budgets below are the **DART/paper** ones (`lmms-eval` task YAMLs). They are
not all the same as upstream LLaVA or as this repo's behaviour before this PR:

| benchmark | budget here | upstream LLaVA / this repo before the fix | reproduce that history |
| --- | --- | --- | --- |
| SQA | `16` (`scienceqa_img`) | `1024`, hardcoded in upstream `model_vqa_science.py:80` and inherited by this repo | `MAX_NEW_TOKENS=1024 bash scripts/v1_5/eval/sqa.sh 0.778 128` |
| TextVQA | `1024` (`textvqa` task) | `128` (entrypoint default, also upstream's default) | `MAX_NEW_TOKENS=128 bash scripts/v1_5/eval/textvqa.sh 0.778 128` |
| VizWiz | `1024` (VizWiz task) | `128` (entrypoint default, also upstream's default) | `MAX_NEW_TOKENS=128 bash scripts/v1_5/eval/vizwiz.sh 0.778 128` |
| GQA, MME | `16` | `128` (entrypoint default) | `MAX_NEW_TOKENS=128 ...` |
| POPE, OCRBench | `128` | `128` | unchanged |

Greedy decoding stops at EOS, so a larger budget usually changes little; it does
change the answers of models that emit a preamble or rationale, and SQA/TextVQA/
VizWiz are scored on the answer text. **Numbers produced before this PR were
therefore not all produced with the same budget as the scripts now use, and
SQA/TextVQA/VizWiz numbers before and after this PR are not directly
comparable.** Always report the budget with a number, or re-run the baseline
with the same `MAX_NEW_TOKENS`.

## Common options for the LLaVA-1.5 scripts

The scripts below (`gqa`, `mme`, `pope`, `sqa`, `textvqa`, `vizwiz`, `ocrbench`)
share the same interface. They run from any working directory, fail fast on a
missing data root, and only run the converter/evaluator when inference
succeeded.

```Shell
MODEL=/path/to/checkpoint \
DATA_ROOT=./playground/data/eval \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/v1_5/eval/pope.sh [reduction_ratio] [max_num_trunction]
```

- `MODEL` (required): checkpoint path or HF id. The script aborts if it is unset.
  `CKPT` is accepted as a fallback for `MODEL` (the pre-PR scripts used
  `CKPT=<model path>`), and `gqa.sh` still accepts `CKPT` as a fallback for the
  output label. The old `MODEL=<output label>` variable is now `MODEL_NAME`.
- `MODEL_NAME` (default `basename $MODEL`): name used for answer files and for
  the official converters, so keep it stable across runs you want to compare.
- `DATA_ROOT` (default `./playground/data/eval`): where the benchmark assets live.
- `OUT_DIR`: answer directory. Defaults to `${DATA_ROOT}/<benchmark>/answers`
  (`${DATA_ROOT}/gqa/answers/<split>/<MODEL_NAME>` for GQA, which is the pre-PR
  layout); set it per run if you want to keep several budgets/configs side by side.
- `REDUCTION_RATIO`, `MAX_NUM_TRUNCTION` (or the positional `$1`/`$2`): DIVE knobs.
- `MAX_NEW_TOKENS` (overrides the per-benchmark budget above), `TOP_P`,
  `NUM_BEAMS`, `SEED`, `NUM_WORKERS`: generation overrides.
- `SKIP_EVAL=1`: stop after writing the answers file.
- `PYTHON` (default `python`): interpreter to use, e.g. `PYTHON=python3`.

Example for a 64-token budget:

```Shell
MODEL=liuhaotian/llava-v1.5-7b MAX_NEW_TOKENS=64 bash scripts/v1_5/eval/textvqa.sh 0.889 64
```

Answers are always truncated/rewritten by the inference step, so an evaluator is
never run against a stale file from an earlier budget.

## Evaluate on Custom Datasets

You can evaluate LLaVA on your custom datasets by converting your dataset to LLaVA's jsonl format, and evaluate using [`model_vqa.py`](https://github.com/haotian-liu/LLaVA/blob/main/llava/eval/model_vqa.py).

Below we provide a general guideline for evaluating datasets with some common formats.

1. Short-answer (e.g. VQAv2, MME).

```
<question>
Answer the question using a single word or phrase.
```

2. Option-only for multiple-choice (e.g. MMBench, SEED-Bench).

```
<question>
A. <option_1>
B. <option_2>
C. <option_3>
D. <option_4>
Answer with the option's letter from the given choices directly.
```

3. Natural QA (e.g. LLaVA-Bench, MM-Vet).

No postprocessing is needed.

## Scripts

Before preparing task-specific data, **you MUST first download [eval.zip](https://drive.google.com/file/d/1atZSBBrAX54yYpxtVVW33zFvcnaHeFPy/view?usp=sharing)**. It contains custom annotations, scripts, and the prediction files with LLaVA v1.5. Extract to `./playground/data/eval`. This also provides a general structure for all datasets.

### VQAv2

1. Download [`test2015`](http://images.cocodataset.org/zips/test2015.zip) and put it under `./playground/data/eval/vqav2`.
2. Multi-GPU inference. `vqav2.sh` is not part of the env-var interface above: edit `CKPT=YOUR_MODEL_PATH` in the script (or export `CKPT`) first.
```Shell
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CKPT=/path/to/checkpoint bash scripts/v1_5/eval/vqav2.sh
```
3. There is no local score: the answers are only scored by the official server. Submit `./playground/data/eval/vqav2/answers_upload` to the [evaluation server](https://eval.ai/web/challenges/challenge-page/830/my-submission) and report the server number, not a locally recomputed one.

### GQA

1. Download the [data](https://cs.stanford.edu/people/dorarad/gqa/download.html) and [evaluation scripts](https://cs.stanford.edu/people/dorarad/gqa/evaluate.html) following the official instructions and put under `./playground/data/eval/gqa/data`. You may need to modify `eval.py` as [this](https://gist.github.com/haotian-liu/db6eddc2a984b4cbcc8a7f26fd523187) due to the missing assets in the GQA v1.2 release.
2. Multi-GPU inference, official evaluation. One chunk is generated per visible GPU; the script merges the chunks into `merge.jsonl`, refuses to merge on a failed/empty chunk, checks that the merged row count matches the question file, and only then converts and evaluates.
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/eval/gqa.sh 0.778 128
```

### VizWiz

1. Download [`test.json`](https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip) and extract [`test.zip`](https://vizwiz.cs.colorado.edu/VizWiz_final/images/test.zip) to `test`. Put them under `./playground/data/eval/vizwiz`.
2. Single-GPU inference.
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/vizwiz.sh 0.778 128
```
3. The budget is `1024` (the DART/paper lmms-eval VizWiz default, overridable
   with `MAX_NEW_TOKENS`); this repo's pre-PR runs used `128`, and the server
   scores whole answer strings, so 1024 and 128 runs are not directly comparable.
4. **val vs test.** The assets above are the **test** split, which has no public
   ground truth: `answers_upload/<MODEL_NAME>.json` has to be scored by the
   VizWiz challenge server. Any accuracy you compute locally on the test split
   is not a VizWiz score. The **val** split does ship annotations, and the same
   entrypoint can be pointed at it:
```Shell
MODEL=/path/to/checkpoint DATA_ROOT=./playground/data/eval \
QUESTIONS_FILE=./playground/data/eval/vizwiz/llava_val.jsonl \
IMAGES_DIR=./playground/data/eval/vizwiz/val \
SKIP_UPLOAD=1 bash scripts/v1_5/eval/vizwiz.sh 0.778 128
```
   Report which split a number came from.
5. Submit the results to the [evaluation server](https://eval.ai/web/challenges/challenge-page/2185/my-submission): `./playground/data/eval/vizwiz/answers_upload`.

### ScienceQA

1. Under `./playground/data/eval/scienceqa`, download `images`, `pid_splits.json`, `problems.json` from the `data/scienceqa` folder of the ScienceQA [repo](https://github.com/lupantech/ScienceQA).
2. Single-GPU inference and evaluate. **Two SQA budgets exist and they are not interchangeable:**
   - `16` new tokens is what the DART/paper path used (lmms-eval `scienceqa_img`, `max_new_tokens: 16`), and it is what `sqa.sh` uses now;
   - `1024` is what upstream LLaVA hardcodes in `model_vqa_science.py` and what this repo did before these fixes. `llava/eval/eval_science_qa.py` parses the full answer text (exact letter, `"X. ..."`, or `The answer is ([A-Z])`), so a model that opens with a preamble can be cut off at 16 tokens and silently scored `FAILED`.

   This is a **behaviour change** for a bare `bash scripts/v1_5/eval/sqa.sh`: it now uses 16, not 1024. Reproduce the older/upstream numbers with `MAX_NEW_TOKENS=1024`, and do not compare SQA numbers produced with different budgets.
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/sqa.sh 0.778 128
```

### TextVQA

1. Download [`TextVQA_0.5.1_val.json`](https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json) and [images](https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip) and extract to `./playground/data/eval/textvqa`.
2. Single-GPU inference and evaluate. The OCR-augmented prompt (`--is_textvqa`) is required for the reported number. The budget is `1024` (the DART/paper lmms-eval `textvqa` default) and **overridable with `MAX_NEW_TOKENS`**; this repo's pre-PR runs used the entrypoint default of `128`, and since the official TextVQA accuracy scores whole answer strings, 1024 and 128 runs are not directly comparable.
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/textvqa.sh 0.778 128
```

### POPE

1. Download `coco` from [POPE](https://github.com/AoiDragon/POPE/tree/e3e39262c85a6a83f26cf5094022a782cb0df58d/output/coco) and put under `./playground/data/eval/pope`.
2. Single-GPU inference and evaluate (128-token budget; answers are yes/no, the local `eval_pope.py` reports precision/recall/F1/accuracy).
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/pope.sh 0.778 128
```

### MME

1. Download the data following the official instructions [here](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation).
2. Downloaded images to `MME_Benchmark_release_version`.
3. put the official `eval_tool` and `MME_Benchmark_release_version` under `./playground/data/eval/MME`.
4. Single-GPU inference and evaluate (16-token budget; answers are `yes`/`no`). The answers file has to stay at `./playground/data/eval/MME/answers/<MODEL_NAME>.jsonl` because the official `convert_answer_to_mme.py` derives its own layout from it, so do not override `OUT_DIR` for MME.
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mme.sh 0.778 128
```

### OCRBench

1. Put `OCRBench.json` and `OCRBench_Images` under `./playground/data/eval/OCRBench` (see the [OCRBench repo](https://github.com/Yuliang-Liu/Multimodal-OCR)).
2. Single-GPU inference and the official scoring (128-token budget, one answer per image).
```Shell
MODEL=/path/to/checkpoint CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/ocrbench.sh 0.778 128
```
3. Results and the printed official score are in `./playground/data/eval/OCRBench/results/<MODEL_NAME>_OCRBench.json`. The script deletes a previous results file first, because the underlying `model_vqa_ocrbench.py` resumes from existing predictions and would otherwise mix generation settings; pass `RESUME=1` to keep it deliberately.

### MMBench

1. Download [`mmbench_dev_20230712.tsv`](https://download.openmmlab.com/mmclassification/datasets/mmbench/mmbench_dev_20230712.tsv) and put under `./playground/data/eval/mmbench`.
2. Single-GPU inference.
```Shell
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mmbench.sh
```
3. Submit the results to the [evaluation server](https://opencompass.org.cn/leaderboard-multimodal): `./playground/data/eval/mmbench/answers_upload/mmbench_dev_20230712`.

### MMBench-CN

1. Download [`mmbench_dev_cn_20231003.tsv`](https://download.openmmlab.com/mmclassification/datasets/mmbench/mmbench_dev_cn_20231003.tsv) and put under `./playground/data/eval/mmbench`.
2. Single-GPU inference.
```Shell
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mmbench_cn.sh
```
3. Submit the results to the evaluation server: `./playground/data/eval/mmbench/answers_upload/mmbench_dev_cn_20231003`.


### SEED-Bench

1. Following the official [instructions](https://github.com/AILab-CVC/SEED-Bench/blob/main/DATASET.md) to download the images and the videos. Put images under `./playground/data/eval/seed_bench/SEED-Bench-image`.
2. Extract the video frame in the middle from the downloaded videos, and put them under `./playground/data/eval/seed_bench/SEED-Bench-video-image`. We provide our script `extract_video_frames.py` modified from the official one.
3. Multiple-GPU inference and evaluate.
```Shell
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/eval/seed.sh
```
4. Optionally, submit the results to the leaderboard: `./playground/data/eval/seed_bench/answers_upload` using the official jupyter notebook.

### LLaVA-Bench-in-the-Wild

1. Extract contents of [`llava-bench-in-the-wild`](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild) to `./playground/data/eval/llava-bench-in-the-wild`.
2. Single-GPU inference and evaluate.
```Shell
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/llavabench.sh
```

### MM-Vet

1. Extract [`mm-vet.zip`](https://github.com/yuweihao/MM-Vet/releases/download/v1/mm-vet.zip) to `./playground/data/eval/mmvet`.
2. Single-GPU inference.
```Shell
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mmvet.sh
```
3. Evaluate the predictions in `./playground/data/eval/mmvet/results` using the official jupyter notebook.

## More Benchmarks

Below are awesome benchmarks for multimodal understanding from the research community, that are not initially included in the LLaVA-1.5 release.

### Q-Bench

1. Download [`llvisionqa_dev.json`](https://huggingface.co/datasets/nanyangtu/LLVisionQA-QBench/resolve/main/llvisionqa_dev.json) (for `dev`-subset) and [`llvisionqa_test.json`](https://huggingface.co/datasets/nanyangtu/LLVisionQA-QBench/resolve/main/llvisionqa_test.json) (for `test`-subset). Put them under `./playground/data/eval/qbench`. 
2. Download and extract [images](https://huggingface.co/datasets/nanyangtu/LLVisionQA-QBench/resolve/main/images_llvisionqa.tar) and put all the images directly under `./playground/data/eval/qbench/images_llviqionqa`.
3. Single-GPU inference (change `dev` to `test` for evaluation on test set).
```Shell
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/qbench.sh dev
```
4. Submit the results by instruction [here](https://github.com/VQAssessment/Q-Bench#option-1-submit-results): `./playground/data/eval/qbench/llvisionqa_dev_answers.jsonl`.

### Chinese-Q-Bench

1. Download [`质衡-问答-验证集.json`](https://huggingface.co/datasets/nanyangtu/LLVisionQA-QBench/resolve/main/%E8%B4%A8%E8%A1%A1-%E9%97%AE%E7%AD%94-%E9%AA%8C%E8%AF%81%E9%9B%86.json) (for `dev`-subset) and [`质衡-问答-测试集.json`](https://huggingface.co/datasets/nanyangtu/LLVisionQA-QBench/resolve/main/%E8%B4%A8%E8%A1%A1-%E9%97%AE%E7%AD%94-%E6%B5%8B%E8%AF%95%E9%9B%86.json) (for `test`-subset). Put them under `./playground/data/eval/qbench`. 
2. Download and extract [images](https://huggingface.co/datasets/nanyangtu/LLVisionQA-QBench/resolve/main/images_llvisionqa.tar) and put all the images directly under `./playground/data/eval/qbench/images_llviqionqa`.
3. Single-GPU inference (change `dev` to `test` for evaluation on test set).
```Shell
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/qbench_zh.sh dev
```
4. Submit the results by instruction [here](https://github.com/VQAssessment/Q-Bench#option-1-submit-results): `./playground/data/eval/qbench/llvisionqa_zh_dev_answers.jsonl`.
