#!/bin/bash
# OCRBench evaluation for LLaVA-1.5 + DIVE.
#
# Usage (from anywhere):
#   MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/ocrbench.sh [reduction_ratio] [max_num_trunction]
#
# Environment overrides:
#   MODEL, MODEL_NAME, DATA_ROOT, OUT_DIR, CUDA_VISIBLE_DEVICES, PYTHON,
#   REDUCTION_RATIO, MAX_NUM_TRUNCTION, MAX_NEW_TOKENS, TOP_P, NUM_BEAMS, SEED,
#   SKIP_EVAL
#
# The OCRBench prompt asks for "a single word or phrase", so 128 new tokens is
# the historical budget for this benchmark.
#
# Note: model_vqa_ocrbench.py currently runs a single worker, so this script is
# effectively single-GPU; it passes the worker count only to keep the split and
# output naming identical to before.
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
    echo "  MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/ocrbench.sh 0.778 128" >&2
    exit 1
fi
MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL}")}"
DATA_ROOT="${DATA_ROOT:-./playground/data/eval}"

BENCH_DIR="${DATA_ROOT}/OCRBench"
IMAGES="${BENCH_DIR}/OCRBench_Images"
QUESTIONS="${BENCH_DIR}/OCRBench/OCRBench.json"
OUT_DIR="${OUT_DIR:-${BENCH_DIR}/results}"
SAVE_NAME="${SAVE_NAME:-${MODEL_NAME}_OCRBench}"

# --- DIVE knobs (positional args kept for backward compatibility) -----------
REDUCTION_RATIO="${1:-${REDUCTION_RATIO:-0.778}}"
MAX_NUM_TRUNCTION="${2:-${MAX_NUM_TRUNCTION:-128}}"

# --- generation settings (OCRBench = single word/phrase, 128) ---------------
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
TOP_P="${TOP_P:-1.0}"
NUM_BEAMS="${NUM_BEAMS:-1}"
SEED="${SEED:-0}"

for path in "${QUESTIONS}" "${IMAGES}"; do
    if [[ ! -e "${path}" ]]; then
        echo "ERROR: missing ${path} (see docs/Evaluation.md for the expected layout under DATA_ROOT=${DATA_ROOT})" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Count devices by comma-splitting, not by counting digits: "10" is one GPU,
# "10,11" is two, and a MIG/UUID value such as GPU-xxxx contains no digit count
# that means anything. The value is passed to --num_workers, which must be 1.
IFS=',' read -ra _GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
GPU_NUMS=${#_GPU_LIST[@]}
echo "GPU_NUM: ${GPU_NUMS} (${CUDA_VISIBLE_DEVICES})"
if [[ "${GPU_NUMS}" != "1" ]]; then
    # model_vqa_ocrbench.py only generates worker 0 while the result assembly
    # expects every worker, so more than one worker crashes or drops samples.
    echo "WARNING: model_vqa_ocrbench.py runs a single worker; using GPU ${_GPU_LIST[0]} only." >&2
    GPU_NUMS=1
    export CUDA_VISIBLE_DEVICES="${_GPU_LIST[0]}"
fi

# model_vqa_ocrbench resumes from an existing save_name file when present, which
# would silently mix generation settings from an older run. Start clean; set
# RESUME=1 to keep the old partial results on purpose.
if [[ "${RESUME:-0}" == "1" ]]; then
    echo "RESUME=1: reusing predictions already present in ${OUT_DIR}/${SAVE_NAME}.json"
else
    rm -f "${OUT_DIR}/${SAVE_NAME}.json"
fi

"${PYTHON}" -m llava.eval.model_vqa_ocrbench \
    --model_path "${MODEL}" \
    --image_folder "${IMAGES}" \
    --OCRBench_file "${QUESTIONS}" \
    --output_folder "${OUT_DIR}" \
    --save_name "${SAVE_NAME}" \
    --num_workers "${GPU_NUMS}" \
    --temperature 0 \
    --top_p "${TOP_P}" \
    --num_beams "${NUM_BEAMS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --seed "${SEED}" \
    --sparse \
    --attn_implementation sdpa \
    --pruned_layer 2 \
    --image_token_start_index 35 \
    --image_token_length 576 \
    --reduction_ratio "${REDUCTION_RATIO}" \
    --max_num_trunction "${MAX_NUM_TRUNCTION}" \
    --pivot_image_token 4 \
    --pivot_text_token 4

echo "OCRBench results and official score are in ${OUT_DIR}/${SAVE_NAME}.json (printed by the scorer above)."
