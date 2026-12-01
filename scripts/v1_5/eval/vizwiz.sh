#!/bin/bash
# VizWiz evaluation for LLaVA-1.5 + DIVE.
#
# NOTE (val vs test): the LLaVA assets evaluate the **test** split
# (`llava_test.jsonl` + `test/` images). That split has no public ground truth,
# so answers can only be scored by the VizWiz challenge server; the local step
# just builds the upload file. To run the **val** split instead (which has
# annotations), override QUESTIONS_FILE/IMAGES_DIR and skip the upload step:
#   QUESTIONS_FILE=$DATA_ROOT/vizwiz/llava_val.jsonl \
#   IMAGES_DIR=$DATA_ROOT/vizwiz/val SKIP_UPLOAD=1 bash scripts/v1_5/eval/vizwiz.sh
#
# Usage (from anywhere):
#   MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/vizwiz.sh [reduction_ratio] [max_num_trunction]
#
# Environment overrides:
#   MODEL, MODEL_NAME, DATA_ROOT, OUT_DIR, QUESTIONS_FILE, IMAGES_DIR,
#   CUDA_VISIBLE_DEVICES, PYTHON, REDUCTION_RATIO, MAX_NUM_TRUNCTION,
#   MAX_NEW_TOKENS, TOP_P, NUM_BEAMS, SEED, NUM_WORKERS, SKIP_EVAL, SKIP_UPLOAD
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python}"

# --- model / data locations -------------------------------------------------
# `MODEL` is the checkpoint path; on main these scripts used `CKPT=<path>` and
# `MODEL=<output label>`, so `CKPT` is accepted as a fallback for the path and
# `MODEL_NAME` replaces the old label.
MODEL="${MODEL:-${CKPT:-YOUR_MODEL_PATH}}"
if [[ "${MODEL}" == "YOUR_MODEL_PATH" ]]; then
    echo "ERROR: set MODEL to your checkpoint path, e.g." >&2
    echo "  MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/vizwiz.sh 0.778 128" >&2
    exit 1
fi
MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL}")}"
DATA_ROOT="${DATA_ROOT:-./playground/data/eval}"

BENCH_DIR="${DATA_ROOT}/vizwiz"
QUESTIONS="${QUESTIONS_FILE:-${BENCH_DIR}/llava_test.jsonl}"
IMAGES="${IMAGES_DIR:-${BENCH_DIR}/test}"
OUT_DIR="${OUT_DIR:-${BENCH_DIR}/answers}"
ANSWERS="${OUT_DIR}/${MODEL_NAME}.jsonl"
UPLOAD_DIR="${UPLOAD_DIR:-${BENCH_DIR}/answers_upload}"

# --- DIVE knobs (positional args kept for backward compatibility) -----------
REDUCTION_RATIO="${1:-${REDUCTION_RATIO:-0.778}}"
MAX_NUM_TRUNCTION="${2:-${MAX_NUM_TRUNCTION:-128}}"

# --- generation settings ----------------------------------------------------
# 1024 = the DART/paper lmms-eval VizWiz task default. Before this PR vizwiz.sh
# passed no budget, so the entrypoint default (128, also upstream LLaVA's
# default) applied. The VizWiz server scores whole answer strings, so runs at
# 1024 and runs at 128 are NOT directly comparable: set MAX_NEW_TOKENS=128 to
# reproduce pre-PR/upstream numbers.
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TOP_P="${TOP_P:-1.0}"
NUM_BEAMS="${NUM_BEAMS:-1}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-0}"

for path in "${QUESTIONS}" "${IMAGES}"; do
    if [[ ! -e "${path}" ]]; then
        echo "ERROR: missing ${path} (see docs/Evaluation.md for the expected layout under DATA_ROOT=${DATA_ROOT})" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -m llava.eval.model_vqa_loader \
    --model-path "${MODEL}" \
    --question-file "${QUESTIONS}" \
    --image-folder "${IMAGES}" \
    --answers-file "${ANSWERS}" \
    --temperature 0 \
    --top_p "${TOP_P}" \
    --num_beams "${NUM_BEAMS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --seed "${SEED}" \
    --num_workers "${NUM_WORKERS}" \
    --conv-mode vicuna_v1 \
    --sparse \
    --attn_implementation sdpa \
    --pruned_layer 2 \
    --image_token_start_index 35 \
    --image_token_length 576 \
    --reduction_ratio "${REDUCTION_RATIO}" \
    --max_num_trunction "${MAX_NUM_TRUNCTION}" \
    --pivot_image_token 4 \
    --pivot_text_token 4

if [[ "${SKIP_EVAL:-0}" == "1" || "${SKIP_UPLOAD:-0}" == "1" ]]; then
    echo "Answers written to ${ANSWERS} (skipping upload file generation)."
    exit 0
fi

mkdir -p "${UPLOAD_DIR}"
"${PYTHON}" scripts/convert_vizwiz_for_submission.py \
    --annotation-file "${QUESTIONS}" \
    --result-file "${ANSWERS}" \
    --result-upload-file "${UPLOAD_DIR}/${MODEL_NAME}.json"

echo "Upload ${UPLOAD_DIR}/${MODEL_NAME}.json to the VizWiz challenge server for the official score."
