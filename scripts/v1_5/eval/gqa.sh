#!/bin/bash
# GQA (testdev_balanced) evaluation for LLaVA-1.5 + DIVE.
#
# Usage (from anywhere):
#   MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/gqa.sh [reduction_ratio] [max_num_trunction]
#
# Environment overrides:
#   MODEL, MODEL_NAME, DATA_ROOT, OUT_DIR, CUDA_VISIBLE_DEVICES, PYTHON,
#   REDUCTION_RATIO, MAX_NUM_TRUNCTION, MAX_NEW_TOKENS, TOP_P, NUM_BEAMS, SEED,
#   NUM_WORKERS, SKIP_EVAL
#
# Backward compatibility: on main this script read the output label from
# `CKPT="llava-v1.5-7b"` and the checkpoint path from `MODEL`. The path is now
# `MODEL` and the label is `MODEL_NAME`, but a path-free `CKPT` is still accepted
# as a fallback for the label, so `CKPT=<label> MODEL=<path>` keeps writing to
# the same answers/<SPLIT>/<label>/ directory as before.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python}"

# --- model / data locations -------------------------------------------------
MODEL="${MODEL:-YOUR_MODEL_PATH}"
if [[ "${MODEL}" == "YOUR_MODEL_PATH" ]]; then
    echo "ERROR: set MODEL to your checkpoint path, e.g." >&2
    echo "  MODEL=liuhaotian/llava-v1.5-7b bash scripts/v1_5/eval/gqa.sh 0.778 128" >&2
    exit 1
fi
if [[ -z "${MODEL_NAME:-}" ]]; then
    # `CKPT` was the label on main (e.g. "llava-v1.5-7b"); a path with a slash is
    # treated as the model path elsewhere, so do not reuse it as a label.
    if [[ -n "${CKPT:-}" && "${CKPT}" != */* ]]; then
        MODEL_NAME="${CKPT}"
    else
        MODEL_NAME="$(basename "${MODEL}")"
    fi
fi
DATA_ROOT="${DATA_ROOT:-./playground/data/eval}"

BENCH_DIR="${DATA_ROOT}/gqa"
SPLIT="llava_gqa_testdev_balanced"
QUESTIONS="${BENCH_DIR}/${SPLIT}.jsonl"
IMAGES="${BENCH_DIR}/data/images"
GQA_DIR="${BENCH_DIR}/data"
OUT_DIR="${OUT_DIR:-${BENCH_DIR}/answers/${SPLIT}/${MODEL_NAME}}"

# --- DIVE knobs (positional args kept for backward compatibility) -----------
REDUCTION_RATIO="${1:-${REDUCTION_RATIO:-0.778}}"
MAX_NUM_TRUNCTION="${2:-${MAX_NUM_TRUNCTION:-128}}"

# --- generation settings (GQA = short answer, 16 new tokens) ----------------
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
TOP_P="${TOP_P:-1.0}"
NUM_BEAMS="${NUM_BEAMS:-1}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-0}"

for path in "${QUESTIONS}" "${IMAGES}" "${GQA_DIR}"; do
    if [[ ! -e "${path}" ]]; then
        echo "ERROR: missing ${path} (see docs/Evaluation.md for the expected layout under DATA_ROOT=${DATA_ROOT})" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}"

# Multi-GPU: one process per visible GPU, each writing its own chunk.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
gpu_list="${CUDA_VISIBLE_DEVICES}"
IFS=',' read -ra GPULIST <<< "${gpu_list}"
CHUNKS=${#GPULIST[@]}
echo "GQA: ${CHUNKS} chunk(s) on GPUs ${gpu_list}"

# Never mix answers from a previous run into this run's merge.
rm -f "${OUT_DIR}"/*.jsonl 2>/dev/null || true

pids=()
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES="${GPULIST[$IDX]}" "${PYTHON}" -m llava.eval.model_vqa_loader \
        --model-path "${MODEL}" \
        --question-file "${QUESTIONS}" \
        --image-folder "${IMAGES}" \
        --answers-file "${OUT_DIR}/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks "${CHUNKS}" \
        --chunk-idx "${IDX}" \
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
        --pivot_text_token 4 &
    pids+=("$!")
done

infer_status=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        infer_status=1
    fi
done
if [[ "${infer_status}" -ne 0 ]]; then
    echo "ERROR: GQA inference failed; not merging or evaluating partial answers." >&2
    exit 1
fi

output_file="${OUT_DIR}/merge.jsonl"
: > "${output_file}"
for IDX in $(seq 0 $((CHUNKS-1))); do
    chunk_file="${OUT_DIR}/${CHUNKS}_${IDX}.jsonl"
    if [[ ! -s "${chunk_file}" ]]; then
        echo "ERROR: chunk ${chunk_file} is missing or empty; refusing to merge." >&2
        exit 1
    fi
    cat "${chunk_file}" >> "${output_file}"
done

# Guard against silently dropped rows (e.g. a chunk that stopped early).
expected_rows=$(awk 'END{print NR}' "${QUESTIONS}")
merged_rows=$(awk 'END{print NR}' "${output_file}")
if [[ "${merged_rows}" != "${expected_rows}" ]]; then
    echo "ERROR: merged answers have ${merged_rows} rows, question file has ${expected_rows}." >&2
    exit 1
fi

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
    echo "Answers merged into ${output_file} (SKIP_EVAL=1, skipping official GQA evaluation)."
    exit 0
fi

"${PYTHON}" scripts/convert_gqa_for_eval.py \
    --src "${output_file}" \
    --dst "${GQA_DIR}/testdev_balanced_predictions.json"

(
    cd "${GQA_DIR}"
    "${PYTHON}" eval/eval.py --tier testdev_balanced
)
