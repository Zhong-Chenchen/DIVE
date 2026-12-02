#!/bin/bash
# Lightweight, dependency-free regression test for scripts/v1_5/eval/*.sh.
#
# The eval scripts are shell glue around `python -m llava.eval.*`, so they can be
# tested on a CPU-only machine (no torch, no GPU, no benchmark data) by replacing
# the interpreter with a stub that records its arguments and writes the same
# output files the real entrypoints write.
#
# Usage: bash tests/shell/test_eval_scripts.sh
# Exits non-zero if any expectation fails. No network, no python, bash 3.2 safe.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPTS_DIR="${REPO_ROOT}/scripts/v1_5/eval"
SCRIPTS=(gqa mme pope sqa textvqa vizwiz ocrbench)

entrypoint_for() {
    case "$1" in
        gqa|mme|pope|textvqa|vizwiz) echo "model_vqa_loader.py" ;;
        sqa) echo "model_vqa_science.py" ;;
        ocrbench) echo "model_vqa_ocrbench.py" ;;
    esac
}

TMP="$(mktemp -d "${TMPDIR:-/tmp}/dive-eval-shell-test.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT

FAILURES=0
fail() { echo "FAIL: $*" >&2; FAILURES=$((FAILURES + 1)); }
pass() { echo "ok   - $*"; }
check() { if eval "$2"; then pass "$1"; else fail "$1"; fi; }

DATA="${TMP}/data root"          # space in the path on purpose
MODEL_DIR="${TMP}/model dir"
LOG="${TMP}/calls.log"
mkdir -p "${MODEL_DIR}"
: > "${LOG}"

# --- stub interpreter ---------------------------------------------------------
# Records every invocation, optionally probes whether a given output file
# already exists (to check stale-output handling), then emulates the output
# shapes used by the entrypoints:
#   * --question-file + --num-chunks/--chunk-idx + --answers-file  -> that chunk
#   * --answers-file                                               -> one row
#   * --output_folder + --save_name                                -> a json file
# STUB_FAIL=1 makes it exit non-zero, like a crashed inference.
STUB="${TMP}/stub_python"
cat > "${STUB}" <<'STUB_EOF'
#!/bin/bash
printf '%s\n' "$*" >> "${STUB_LOG}"
if [[ -n "${STUB_PROBE:-}" ]]; then
    if [[ -f "${STUB_PROBE}" ]]; then echo "probe=exists" >> "${STUB_LOG}"; else echo "probe=absent" >> "${STUB_LOG}"; fi
fi
if [[ "${STUB_FAIL:-0}" == "1" ]]; then exit 3; fi
answers=""; outdir=""; save=""; questions=""; chunks=""; idx=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --answers-file) answers="$2"; shift 2 ;;
        --output_folder) outdir="$2"; shift 2 ;;
        --save_name) save="$2"; shift 2 ;;
        --question-file) questions="$2"; shift 2 ;;
        --num-chunks) chunks="$2"; shift 2 ;;
        --chunk-idx) idx="$2"; shift 2 ;;
        *) shift ;;
    esac
done
if [[ -n "${answers}" ]]; then
    mkdir -p "$(dirname "${answers}")"
    if [[ -n "${questions}" && -n "${chunks}" && -n "${idx}" ]]; then
        # emulate get_chunk(): ceil(n/chunks) rows per chunk, in file order
        awk -v c="${chunks}" -v k="${idx}" -v out="${answers}" '
            BEGIN { cs = 0 }
            { lines[NR] = $0 }
            END {
                total = NR
                cs = int((total + c - 1) / c)
                start = k * cs + 1
                finish = start + cs - 1
                if (finish > total) finish = total
                for (i = start; i <= finish; i++) print lines[i] > out
                close(out)
            }' "${questions}"
    else
        printf '%s\n' '{"question_id": 1, "text": "yes"}' > "${answers}"
    fi
elif [[ -n "${outdir}" && -n "${save}" ]]; then
    mkdir -p "${outdir}"
    printf '%s\n' '[]' > "${outdir}/${save}.json"
fi
STUB_EOF
chmod +x "${STUB}"
export STUB_LOG="${LOG}"

# --- fixture data root -------------------------------------------------------
mkdir -p "${DATA}/pope/val2014" "${DATA}/pope/coco" \
         "${DATA}/gqa/data/images" \
         "${DATA}/MME/MME_Benchmark_release_version/MME_Benchmark" \
         "${DATA}/scienceqa/images/test" \
         "${DATA}/textvqa/train_images" \
         "${DATA}/vizwiz/test" \
         "${DATA}/OCRBench/OCRBench_Images" "${DATA}/OCRBench/OCRBench"
printf '%s\n' '{"question_id": 1, "image": "a.jpg", "text": "q"}' > "${DATA}/pope/llava_pope_test.jsonl"
printf '%s\n' '{"question_id": 1, "image": "a.jpg", "text": "q"}' > "${DATA}/MME/llava_mme.jsonl"
printf '%s\n' '{"question_id": 1, "image": "a.jpg", "text": "q"}' > "${DATA}/textvqa/llava_textvqa_val_v051_ocr.jsonl"
printf '%s\n' '{}' > "${DATA}/textvqa/TextVQA_0.5.1_val.json"
printf '%s\n' '{"question_id": 1, "image": "a.jpg", "text": "q"}' > "${DATA}/vizwiz/llava_test.jsonl"
printf '%s\n' '[{"id": 1, "image": "a.jpg", "conversations": [{"value": "<image> q"}]}]' > "${DATA}/scienceqa/llava_test_CQM-A.json"
printf '%s\n' '[]' > "${DATA}/OCRBench/OCRBench/OCRBench.json"
# GQA question file: 3 rows, and the last one has no trailing newline.
printf '%s\n' \
    '{"question_id": 1, "image": "a.jpg", "text": "q"}' \
    '{"question_id": 2, "image": "a.jpg", "text": "q"}' > "${DATA}/gqa/llava_gqa_testdev_balanced.jsonl"
printf '%s' '{"question_id": 3, "image": "a.jpg", "text": "q"}' >> "${DATA}/gqa/llava_gqa_testdev_balanced.jsonl"

GQA_ANSWERS="${DATA}/gqa/answers/llava_gqa_testdev_balanced/$(basename "${MODEL_DIR}")"
OCR_RESULTS="${DATA}/OCRBench/results/$(basename "${MODEL_DIR}")_OCRBench.json"

# run <script> [args...] -> exit status in $STATUS.
# CV / SKIP_EVAL / STUB_FAIL / STUB_PROBE / MAX_NEW_TOKENS are read from the
# caller, so a test can write `SKIP_EVAL=0 run pope`.
run() {
    local script="$1"; shift
    ( cd "${REPO_ROOT}" && \
        MODEL="${MODEL_DIR}" DATA_ROOT="${DATA}" PYTHON="${STUB}" \
        CUDA_VISIBLE_DEVICES="${CV:-0}" SKIP_EVAL="${SKIP_EVAL:-1}" \
        STUB_FAIL="${STUB_FAIL:-0}" STUB_PROBE="${STUB_PROBE:-}" \
        MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-}" \
        bash "${SCRIPTS_DIR}/${script}.sh" "$@" ) > "${TMP}/out.txt" 2>&1
    STATUS=$?
}

echo "== syntax =="
for s in "${SCRIPTS[@]}"; do
    if bash -n "${SCRIPTS_DIR}/${s}.sh" 2>/dev/null; then pass "${s}.sh parses"; else fail "${s}.sh does not parse"; fi
done

echo "== every script passes only flags its entrypoint defines =="
for s in "${SCRIPTS[@]}"; do
    py="${REPO_ROOT}/llava/eval/$(entrypoint_for "${s}")"
    # the inference block: from the `-m llava.eval.` line through its continuations
    block="$(awk '/-m llava\.eval\./{f=1} f{print} f && !/\\[[:space:]]*$/{exit}' "${SCRIPTS_DIR}/${s}.sh")"
    unknown=""
    for flag in $(printf '%s\n' "${block}" | grep -oE -- '--[A-Za-z][A-Za-z0-9_-]*' | sort -u); do
        grep -q -- "${flag}" "${py}" || unknown="${unknown} ${flag}"
    done
    if [[ -z "${unknown}" ]]; then
        pass "${s}.sh flags exist in $(basename "${py}")"
    else
        fail "${s}.sh passes unknown flags:${unknown}"
    fi
done

echo "== MODEL is required =="
: > "${LOG}"
( cd "${REPO_ROOT}" && env -u MODEL -u CKPT DATA_ROOT="${DATA}" PYTHON="${STUB}" \
    bash "${SCRIPTS_DIR}/pope.sh" ) > "${TMP}/out.txt" 2>&1
check "missing MODEL aborts" '[[ $? -ne 0 ]]'
check "missing MODEL does not invoke the interpreter" '[[ ! -s "${LOG}" ]]'

echo "== CKPT fallback keeps the pre-PR interface working =="
: > "${LOG}"
( cd "${REPO_ROOT}" && env -u MODEL CKPT="${MODEL_DIR}" MODEL_NAME=ckpt-run DATA_ROOT="${DATA}" \
    PYTHON="${STUB}" SKIP_EVAL=1 bash "${SCRIPTS_DIR}/pope.sh" ) > "${TMP}/out.txt" 2>&1
check "CKPT is used as the model path" '[[ -s "${LOG}" ]]'
check "answers land under the MODEL_NAME label" '[[ -f "${DATA}/pope/answers/ckpt-run.jsonl" ]]'

echo "== inference then evaluator, and no evaluator on inference failure =="
: > "${LOG}"
SKIP_EVAL=0 run pope
check "pope evaluates after a successful inference" 'grep -q "eval_pope.py" "${LOG}"'
: > "${LOG}"
STUB_FAIL=1 SKIP_EVAL=0 run pope
check "failed inference exits non-zero" '[[ "${STATUS}" -ne 0 ]]'
check "failed inference does not run the evaluator" '! grep -q "eval_pope.py" "${LOG}"'

echo "== gqa chunked merge =="
: > "${LOG}"
CV=0,1 SKIP_EVAL=1 run gqa 0.778 128
check "gqa merges 2 chunks" '[[ -f "${GQA_ANSWERS}/merge.jsonl" ]]'
check "merge has one row per question (no trailing newline counted)" \
    '[[ "$(awk "END{print NR}" "${GQA_ANSWERS}/merge.jsonl")" = 3 ]]'
check "gqa does not convert when SKIP_EVAL=1" '! grep -q "convert_gqa_for_eval.py" "${LOG}"'
: > "${LOG}"
STUB_FAIL=1 SKIP_EVAL=1 CV=0,1 run gqa 0.778 128
check "gqa aborts when a chunk process fails" '[[ "${STATUS}" -ne 0 ]]'

echo "== ocrbench worker count and stale results =="
: > "${LOG}"
CV=10,11 SKIP_EVAL=1 run ocrbench 0.778 128
check "gpu count comma-splits (10,11 -> 2 -> forced to 1 worker)" \
    'grep -qE -- "--num_workers[[:space:]]+1( |$)" "${LOG}"'
check "ocrbench wrote a results file" '[[ -f "${OCR_RESULTS}" ]]'
: > "${LOG}"
STUB_PROBE="${OCR_RESULTS}" RESUME=1 SKIP_EVAL=1 run ocrbench 0.778 128
check "RESUME=1 keeps an existing results file at inference time" 'grep -q "probe=exists" "${LOG}"'
: > "${LOG}"
STUB_PROBE="${OCR_RESULTS}" SKIP_EVAL=1 run ocrbench 0.778 128
check "a fresh run deletes the stale results file first" 'grep -q "probe=absent" "${LOG}"'

echo "== MAX_NEW_TOKENS override reaches the entrypoint =="
: > "${LOG}"
MAX_NEW_TOKENS=1024 SKIP_EVAL=1 run sqa 0.778 128
check "MAX_NEW_TOKENS=1024 overrides the sqa budget" \
    'grep -qE -- "--max_new_tokens[[:space:]]+1024( |$)" "${LOG}"'
: > "${LOG}"
MAX_NEW_TOKENS= SKIP_EVAL=1 run sqa 0.778 128
check "sqa default budget is 16 (DART/paper path)" \
    'grep -qE -- "--max_new_tokens[[:space:]]+16( |$)" "${LOG}"'
: > "${LOG}"
MAX_NEW_TOKENS= SKIP_EVAL=1 run textvqa 0.778 128
check "textvqa default budget is 1024 (DART/paper path)" \
    'grep -qE -- "--max_new_tokens[[:space:]]+1024( |$)" "${LOG}"'

if [[ "${FAILURES}" -ne 0 ]]; then
    echo "${FAILURES} check(s) failed" >&2
    exit 1
fi
echo "all eval-script regression checks passed"
