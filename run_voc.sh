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

get_voc_template_and_schedule() {
    local split_id=$1
    local shot=$2
    case "${split_id}:${shot}" in
        1:1) echo "configs/PASCAL_VOC/split1/1shot_baseline.yml|0.001|(3500,)|6000|20|5000|700" ;;
        1:2) echo "configs/PASCAL_VOC/split1/2shot_baseline.yml|0.001|(5000,)|7000|20|5000|700" ;;
        1:3) echo "configs/PASCAL_VOC/split1/3shot_CL_IoU.yml|0.001|(4000,6000)|8000|200|5000|700" ;;
        1:5) echo "configs/PASCAL_VOC/split1/5shot_CL_IoU.yml|0.001|(5000,7000)|9000|200|5000|700" ;;
        1:10) echo "configs/PASCAL_VOC/split1/10shot_CL_IoU.yml|0.001|(8000,13000)|15000|200|5000|700" ;;
        2:1) echo "configs/PASCAL_VOC/split2/1shot.yml|0.001|(2000,)|3000|20|5000|300" ;;
        2:2) echo "configs/PASCAL_VOC/split2/2shot.yml|0.001|(3000,)|5000|20|5000|500" ;;
        2:3) echo "configs/PASCAL_VOC/split2/3shot_CL_IoU.yml|0.001|(5000,7000)|9000|200|5000|700" ;;
        2:5) echo "configs/PASCAL_VOC/split2/5shot_CL_IoU.yml|0.001|(5000,7000)|9000|100|5000|700" ;;
        2:10) echo "configs/PASCAL_VOC/split2/10shot_CL_IoU.yml|0.001|(7000,9000)|12000|200|5000|700" ;;
        3:1) echo "configs/PASCAL_VOC/split3/1shot.yml|0.001|(6000,)|8000|20|5000|700" ;;
        3:2) echo "configs/PASCAL_VOC/split3/2shot.yml|0.001|(6000,)|8000|20|5000|700" ;;
        3:3) echo "configs/PASCAL_VOC/split3/3shot_CL_IoU.yml|0.001|(6000,8000)|10000|200|5000|700" ;;
        3:5) echo "configs/PASCAL_VOC/split3/5shot_CL_IoU.yml|0.001|(8000,10000)|12000|200|5000|700" ;;
        3:10) echo "configs/PASCAL_VOC/split3/10shot_CL_IoU.yml|0.001|(8000,13000)|15000|200|5000|700" ;;
        *) return 1 ;;
    esac
}

get_fsrw_schedule() {
    local shot=$1
    case "${shot}" in
        1) echo "0.005|(1280,)|1600|0|100000|0" ;;
        2) echo "0.005|(1920,)|2400|0|100000|0" ;;
        3) echo "0.005|(2560,)|3200|0|100000|0" ;;
        5) echo "0.005|(3200,)|4000|0|100000|0" ;;
        10) echo "0.005|(6400,)|8000|0|100000|0" ;;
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

SPLIT_ID=${1:-${SPLIT_ID:-1}}
case "${SPLIT_ID}" in
    1|2|3) ;;
    *) die "Split must be 1, 2, or 3" ;;
esac

SETTING=${SETTING:-fsce_official}
case "${SETTING}" in
    fsod)
        FEWSHOT_PREFIX=novel
        TEST_DATASET="voc_2007_test_novel${SPLIT_ID}"
        NUM_CLASSES=5
        SURGERY_METHOD=remove
        RUN_SUBDIR=fsrw-like
        FT_IMS_PER_BATCH=${FT_IMS_PER_BATCH:-8}
        SCHEDULE_MODE=fsrw
        ;;
    gfsod)
        FEWSHOT_PREFIX=all
        TEST_DATASET="voc_2007_test_all${SPLIT_ID}"
        NUM_CLASSES=20
        SURGERY_METHOD=randinit
        RUN_SUBDIR=tfa-like
        FT_IMS_PER_BATCH=${FT_IMS_PER_BATCH:-8}
        SCHEDULE_MODE=doubled
        ;;
    fsce_official|paper)
        FEWSHOT_PREFIX=all
        TEST_DATASET="voc_2007_test_all${SPLIT_ID}"
        NUM_CLASSES=20
        SURGERY_METHOD=randinit
        RUN_SUBDIR=fsce-official
        FT_IMS_PER_BATCH=${FT_IMS_PER_BATCH:-16}
        SCHEDULE_MODE=official
        ;;
    *)
        die "SETTING must be fsod, gfsod, or fsce_official"
        ;;
esac

NUM_GPUS=${NUM_GPUS:-1}
EXP_NAME=${EXP_NAME:-fsce_r101_bs8}
SHOTS=${SHOTS:-"10"}
SEEDS=${SEEDS:-"0"}
SKIP_BASE=${SKIP_BASE:-1}
SKIP_DONE=${SKIP_DONE:-1}

IMAGENET_PRETRAIN=${IMAGENET_PRETRAIN:-pretrain_weights/ImageNetPretrained/MSRA/R-101.pkl}
[[ -f "${IMAGENET_PRETRAIN}" ]] || die "Missing pretrained weights: ${IMAGENET_PRETRAIN}"
[[ -d datasets/VOC2007 ]] || die "Missing datasets/VOC2007"
[[ -d datasets/VOC2012 ]] || die "Missing datasets/VOC2012"
[[ -d datasets/vocsplit ]] || die "Missing datasets/vocsplit"

SAVE_DIR="checkpoints/voc/${EXP_NAME}"
BASE_DIR="${SAVE_DIR}/faster_rcnn_R_101_FPN_base${SPLIT_ID}"
INIT_DIR="${SAVE_DIR}/split${SPLIT_ID}"
BASE_FINAL="${BASE_DIR}/model_final.pth"
if [[ "${SURGERY_METHOD}" == "remove" ]]; then
    SURGERY_CKPT="${INIT_DIR}/model_reset_remove.pth"
else
    SURGERY_CKPT="${INIT_DIR}/model_reset_surgery.pth"
fi
BASE_CONFIG="configs/PASCAL_VOC/base-training/R101_FPN_base_training_split${SPLIT_ID}.yml"

mkdir -p "${SAVE_DIR}" "${INIT_DIR}" logs

BASE_OPTS=(
    MODEL.WEIGHTS "${IMAGENET_PRETRAIN}"
    SOLVER.IMS_PER_BATCH "8"
    SOLVER.BASE_LR "0.01"
    SOLVER.STEPS "(24000,32000)"
    SOLVER.MAX_ITER "36000"
    SOLVER.WARMUP_ITERS "200"
    OUTPUT_DIR "${BASE_DIR}"
)

if [[ "${SKIP_BASE}" != "1" || ! -f "${BASE_FINAL}" ]]; then
    log "Starting VOC base training for split ${SPLIT_ID}"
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
    log "Creating ${SURGERY_METHOD} surgery checkpoint for split ${SPLIT_ID}"
    "${PYTHON_BIN}" tools/ckpt_surgery.py \
        --src1 "${BASE_FINAL}" \
        --method "${SURGERY_METHOD}" \
        --save-dir "${INIT_DIR}"
else
    log "Reusing surgery checkpoint ${SURGERY_CKPT}"
fi

for SHOT in ${SHOTS}; do
    IFS='|' read -r TEMPLATE ORIG_LR ORIG_STEPS ORIG_MAX ORIG_WARMUP ORIG_CKPT ORIG_EVAL \
        <<< "$(get_voc_template_and_schedule "${SPLIT_ID}" "${SHOT}")"

    [[ -f "${TEMPLATE}" ]] || die "Missing template config ${TEMPLATE}"

    if [[ "${SCHEDULE_MODE}" == "fsrw" ]]; then
        IFS='|' read -r FT_LR FT_STEPS FT_MAX FT_WARMUP FT_CKPT FT_EVAL \
            <<< "$(get_fsrw_schedule "${SHOT}")"
    elif [[ "${SCHEDULE_MODE}" == "official" ]]; then
        FT_LR="${ORIG_LR}"
        FT_STEPS="${ORIG_STEPS}"
        FT_MAX="${ORIG_MAX}"
        FT_WARMUP="${ORIG_WARMUP}"
        FT_CKPT="${ORIG_CKPT}"
        FT_EVAL="0"
    else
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
    fi

    for SEED in ${SEEDS}; do
        DATASET_NAME="voc_2007_trainval_${FEWSHOT_PREFIX}${SPLIT_ID}_${SHOT}shot"
        if [[ "${SEED}" != "0" ]]; then
            DATASET_NAME="${DATASET_NAME}_seed${SEED}"
        fi

        OUTPUT_DIR="${INIT_DIR}/${RUN_SUBDIR}/${SHOT}shot_seed${SEED}"
        MODEL_FINAL="${OUTPUT_DIR}/model_final.pth"
        RESULT_FILE="${OUTPUT_DIR}/inference/res_final.json"

        if [[ "${SKIP_DONE}" == "1" && -f "${RESULT_FILE}" ]]; then
            log "Skipping setting=${SETTING} split=${SPLIT_ID} shot=${SHOT} seed=${SEED}; found ${RESULT_FILE}"
            continue
        fi

        COMMON_OPTS=(
            MODEL.WEIGHTS "${SURGERY_CKPT}"
            MODEL.ROI_HEADS.NUM_CLASSES "${NUM_CLASSES}"
            DATASETS.TRAIN "(\"${DATASET_NAME}\",)"
            DATASETS.TEST "(\"${TEST_DATASET}\",)"
            SOLVER.IMS_PER_BATCH "${FT_IMS_PER_BATCH}"
            SOLVER.BASE_LR "${FT_LR}"
            SOLVER.STEPS "${FT_STEPS}"
            SOLVER.MAX_ITER "${FT_MAX}"
            SOLVER.CHECKPOINT_PERIOD "${FT_CKPT}"
            SOLVER.WARMUP_ITERS "${FT_WARMUP}"
            TEST.EVAL_PERIOD "${FT_EVAL}"
            OUTPUT_DIR "${OUTPUT_DIR}"
        )

        EVAL_OPTS=(
            MODEL.WEIGHTS "${MODEL_FINAL}"
            MODEL.ROI_HEADS.NUM_CLASSES "${NUM_CLASSES}"
            DATASETS.TRAIN "(\"${DATASET_NAME}\",)"
            DATASETS.TEST "(\"${TEST_DATASET}\",)"
            SOLVER.IMS_PER_BATCH "${FT_IMS_PER_BATCH}"
            SOLVER.BASE_LR "${FT_LR}"
            SOLVER.STEPS "${FT_STEPS}"
            SOLVER.MAX_ITER "${FT_MAX}"
            SOLVER.CHECKPOINT_PERIOD "${FT_CKPT}"
            SOLVER.WARMUP_ITERS "${FT_WARMUP}"
            TEST.EVAL_PERIOD "${FT_EVAL}"
            OUTPUT_DIR "${OUTPUT_DIR}"
        )

        if [[ -f "${MODEL_FINAL}" ]]; then
            log "Reusing finished fine-tuning checkpoint ${MODEL_FINAL}"
        else
            log "Training VOC setting=${SETTING} split=${SPLIT_ID} shot=${SHOT} seed=${SEED}"
            "${PYTHON_BIN}" tools/train_net.py \
                --dist-url auto \
                --num-gpus "${NUM_GPUS}" \
                --config-file "${TEMPLATE}" \
                --resume \
                "${COMMON_OPTS[@]}"
        fi

        log "Evaluating VOC setting=${SETTING} split=${SPLIT_ID} shot=${SHOT} seed=${SEED}"
        "${PYTHON_BIN}" tools/test_net.py \
            --dist-url auto \
            --num-gpus "${NUM_GPUS}" \
            --config-file "${TEMPLATE}" \
            --resume \
            --eval-only \
            "${EVAL_OPTS[@]}"
    done
done

SUMMARY_ROOT="${INIT_DIR}/${RUN_SUBDIR}"
SUMMARY_FILE="${SUMMARY_ROOT}/results.txt"
summarize_results "${SUMMARY_ROOT}" "${SHOTS}" "${SUMMARY_FILE}"
log "VOC ${SETTING} run complete. Summary: ${SUMMARY_FILE}"
