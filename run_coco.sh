#!/usr/bin/env bash

set -euo pipefail

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

die() {
    log "ERROR: $*"
    exit 1
}

scale_lr() {
    python - "$1" <<'PY'
import sys
print(f"{float(sys.argv[1]) / 2.0:.6f}".rstrip("0").rstrip("."))
PY
}

double_int() {
    echo $(( $1 * 2 ))
}

summarize_results() {
    local run_root=$1
    local shots=$2
    local out_file=$3
    "${PYTHON_BIN}" - "${run_root}" "${shots}" "${out_file}" <<'PY'
import json
import math
import os
import sys

run_root, shots_str, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
shots = [int(x) for x in shots_str.split()]

def load_bbox(path):
    data = json.load(open(path, "r"))
    return data["bbox"] if "bbox" in data else data

with open(out_file, "w") as wf:
    for shot in shots:
        prefix = f"{shot}shot_seed"
        files = []
        if os.path.isdir(run_root):
            for name in sorted(os.listdir(run_root)):
                res_path = os.path.join(run_root, name, "inference", "res_final.json")
                if name.startswith(prefix) and os.path.isfile(res_path):
                    files.append(res_path)
        wf.write(f"== {shot}-shot ==\n")
        if not files:
            wf.write("No completed runs found.\n\n")
            continue
        rows = [load_bbox(path) for path in files]
        keys = list(rows[0].keys())
        wf.write("seeds: {}\n".format(", ".join(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in files)))
        for key in keys:
            values = [float(row[key]) for row in rows]
            mean = sum(values) / len(values)
            if len(values) > 1:
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                ci95 = 1.96 * math.sqrt(variance) / math.sqrt(len(values))
            else:
                ci95 = 0.0
            wf.write(f"{key}: mean={mean:.4f}, ci95={ci95:.4f}, n={len(values)}\n")
        wf.write("\n")
print(f"Wrote summary to {out_file}")
PY
}

get_coco_template_and_schedule() {
    local shot=$1
    case "${shot}" in
        10) echo "configs/COCO/R-101/10shot_baseline.yml|0.001|(20000,)|30000|200|10000|5000" ;;
        30) echo "configs/COCO/R-101/30shot_baseline.yml|0.001|(30000,)|40000|200|10000|5000" ;;
        *) return 1 ;;
    esac
}

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${REPO_ROOT}"

CONDA_BIN=${CONDA_BIN:-/home/cse/miniconda3/bin/conda}
CONDA_ENV=${CONDA_ENV:-fsod-env}
[[ -x "${CONDA_BIN}" ]] || die "Conda not found at ${CONDA_BIN}"
eval "$("${CONDA_BIN}" shell.bash hook)"
conda activate "${CONDA_ENV}"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN=${PYTHON_BIN:-python}

NUM_GPUS=${NUM_GPUS:-1}
EXP_NAME=${1:-${EXP_NAME:-fsce_r101_bs8}}
SHOTS=${SHOTS:-"10 30"}
SEEDS=${SEEDS:-"0"}
SKIP_BASE=${SKIP_BASE:-1}
SKIP_DONE=${SKIP_DONE:-1}

IMAGENET_PRETRAIN=${IMAGENET_PRETRAIN:-pretrain_weights/ImageNetPretrained/MSRA/R-101.pkl}
[[ -f "${IMAGENET_PRETRAIN}" ]] || die "Missing pretrained weights: ${IMAGENET_PRETRAIN}"
[[ -d datasets/coco ]] || die "Missing datasets/coco"
[[ -d datasets/cocosplit ]] || die "Missing datasets/cocosplit"

SAVE_DIR="checkpoints/coco/${EXP_NAME}"
BASE_DIR="${SAVE_DIR}/faster_rcnn_R_101_FPN_base"
INIT_DIR="${SAVE_DIR}/base_init"
BASE_FINAL="${BASE_DIR}/model_final.pth"
SURGERY_CKPT="${INIT_DIR}/model_reset_surgery.pth"
BASE_CONFIG="configs/COCO/R-101/base_training.yml"

mkdir -p "${SAVE_DIR}" "${INIT_DIR}" logs

BASE_OPTS=(
    MODEL.WEIGHTS "${IMAGENET_PRETRAIN}"
    SOLVER.IMS_PER_BATCH "8"
    SOLVER.BASE_LR "0.01"
    SOLVER.STEPS "(140000,160000)"
    SOLVER.MAX_ITER "180000"
    SOLVER.CHECKPOINT_PERIOD "20000"
    OUTPUT_DIR "${BASE_DIR}"
)

if [[ "${SKIP_BASE}" != "1" || ! -f "${BASE_FINAL}" ]]; then
    log "Starting COCO base training"
    "${PYTHON_BIN}" tools/train_net.py \
        --dist-url auto \
        --num-gpus "${NUM_GPUS}" \
        --config-file "${BASE_CONFIG}" \
        --resume \
        "${BASE_OPTS[@]}"
else
    log "Reusing existing base checkpoint ${BASE_FINAL}"
fi

if [[ ! -f "${BASE_FINAL}" ]]; then
    die "Base checkpoint not found after base stage: ${BASE_FINAL}"
fi

if [[ ! -f "${SURGERY_CKPT}" ]]; then
    log "Creating random-init surgery checkpoint for COCO"
    "${PYTHON_BIN}" tools/ckpt_surgery.py \
        --coco \
        --src1 "${BASE_FINAL}" \
        --method randinit \
        --save-dir "${INIT_DIR}"
else
    log "Reusing surgery checkpoint ${SURGERY_CKPT}"
fi

for SHOT in ${SHOTS}; do
    IFS='|' read -r TEMPLATE ORIG_LR ORIG_STEPS ORIG_MAX ORIG_WARMUP ORIG_CKPT ORIG_EVAL \
        <<< "$(get_coco_template_and_schedule "${SHOT}")"

    [[ -f "${TEMPLATE}" ]] || die "Missing template config ${TEMPLATE}"

    FT_LR=$(scale_lr "${ORIG_LR}")
    FT_MAX=$(double_int "${ORIG_MAX}")
    FT_WARMUP=$(double_int "${ORIG_WARMUP}")
    FT_CKPT=$(double_int "${ORIG_CKPT}")
    FT_EVAL=$(double_int "${ORIG_EVAL}")
    FT_STEPS=$("${PYTHON_BIN}" - "${ORIG_STEPS}" <<'PY'
import ast
import sys
steps = ast.literal_eval(sys.argv[1])
print("(" + ",".join(str(int(x) * 2) for x in steps) + ("," if len(steps) == 1 else "") + ")")
PY
)

    for SEED in ${SEEDS}; do
        DATASET_NAME="coco_trainval_all_${SHOT}shot"
        if [[ "${SEED}" != "0" ]]; then
            DATASET_NAME="${DATASET_NAME}_seed${SEED}"
        fi

        OUTPUT_DIR="${SAVE_DIR}/${SHOT}shot_seed${SEED}"
        RESULT_FILE="${OUTPUT_DIR}/inference/res_final.json"

        if [[ "${SKIP_DONE}" == "1" && -f "${RESULT_FILE}" ]]; then
            log "Skipping shot=${SHOT} seed=${SEED}; found ${RESULT_FILE}"
            continue
        fi

        COMMON_OPTS=(
            MODEL.WEIGHTS "${SURGERY_CKPT}"
            DATASETS.TRAIN "(\"${DATASET_NAME}\",)"
            SOLVER.IMS_PER_BATCH "8"
            SOLVER.BASE_LR "${FT_LR}"
            SOLVER.STEPS "${FT_STEPS}"
            SOLVER.MAX_ITER "${FT_MAX}"
            SOLVER.CHECKPOINT_PERIOD "${FT_CKPT}"
            SOLVER.WARMUP_ITERS "${FT_WARMUP}"
            TEST.EVAL_PERIOD "${FT_EVAL}"
            OUTPUT_DIR "${OUTPUT_DIR}"
        )

        log "Training COCO shot=${SHOT} seed=${SEED}"
        "${PYTHON_BIN}" tools/train_net.py \
            --dist-url auto \
            --num-gpus "${NUM_GPUS}" \
            --config-file "${TEMPLATE}" \
            --resume \
            "${COMMON_OPTS[@]}"

        log "Evaluating COCO shot=${SHOT} seed=${SEED}"
        "${PYTHON_BIN}" tools/test_net.py \
            --dist-url auto \
            --num-gpus "${NUM_GPUS}" \
            --config-file "${TEMPLATE}" \
            --resume \
            --eval-only \
            "${COMMON_OPTS[@]}"
    done
done

SUMMARY_FILE="${SAVE_DIR}/results.txt"
summarize_results "${SAVE_DIR}" "${SHOTS}" "${SUMMARY_FILE}"
log "COCO run complete. Summary: ${SUMMARY_FILE}"
