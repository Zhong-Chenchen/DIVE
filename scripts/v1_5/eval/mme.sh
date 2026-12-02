#!/bin/bash
# MME evaluation for LLaVA-1.5 + DIVE.
#
# Usage (from anywhere):
#   MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/mme.sh [reduction_ratio] [max_num_trunction]
#
# Environment overrides:
#   MODEL, MODEL_NAME, DATA_ROOT, OUT_DIR, CUDA_VISIBLE_DEVICES, PYTHON,
#   REDUCTION_RATIO, MAX_NUM_TRUNCTION, MAX_NEW_TOKENS, TOP_P, NUM_BEAMS, SEED,
#   NUM_WORKERS, SKIP_EVAL
#
# NOTE: the official MME converter/calculator expect the answers file at
# ${BENCH_DIR}/answers/<MODEL_NAME>.jsonl, so OUT_DIR defaults to that directory.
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
    echo "  MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/mme.sh 0.778 128" >&2
    exit 1
fi
MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL}")}"
DATA_ROOT="${DATA_ROOT:-./playground/data/eval}"

BENCH_DIR="${DATA_ROOT}/MME"
QUESTIONS="${BENCH_DIR}/llava_mme.jsonl"
IMAGES="${BENCH_DIR}/MME_Benchmark_release_version/MME_Benchmark"
OUT_DIR="${OUT_DIR:-${BENCH_DIR}/answers}"

# --- DIVE knobs (positional args kept for backward compatibility) -----------
REDUCTION_RATIO="${1:-${REDUCTION_RATIO:-0.778}}"
MAX_NUM_TRUNCTION="${2:-${MAX_NUM_TRUNCTION:-128}}"

# --- generation settings (MME = short yes/no style answer, 16 new tokens) ---
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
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
    --answers-file "${OUT_DIR}/${MODEL_NAME}.jsonl" \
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

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
    echo "Answers written to ${OUT_DIR}/${MODEL_NAME}.jsonl (SKIP_EVAL=1, skipping official MME tools)."
    exit 0
fi

(
    cd "${BENCH_DIR}"
    "${PYTHON}" convert_answer_to_mme.py --experiment "${MODEL_NAME}"
)

(
    cd "${BENCH_DIR}/eval_tool"
    "${PYTHON}" calculation.py --results_dir "answers/${MODEL_NAME}"
)
