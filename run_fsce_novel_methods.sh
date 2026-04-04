#!/usr/bin/env bash
set -euo pipefail

SPLIT_ID=${1:-}
# METHOD=${2:-"pcb_fma pcb_fma_enhanced pcb_fma_enhanced_neg neg_proto_guard"}
METHOD=${2:-"pcb_fma pcb_fma_enhanced pcb_fma_enhanced_neg"}
SHOTS=${3:-"10"}
SEEDS=${4:-"0"}
RUN_MODE=${5:-"infer_fsce_official"}

show_usage() {
    echo "Usage: bash run_fsce_novel_methods.sh <split_id> [method] [shots] [seeds] [run_mode]"
    echo ""
    echo "Methods default: pcb_fma pcb_fma_enhanced pcb_fma_enhanced_neg neg_proto_guard"
    echo "Run modes: infer_fsce_official (default), finetune"
    echo "Examples:"
    echo "  bash run_fsce_novel_methods.sh 1"
    echo "  bash run_fsce_novel_methods.sh 1 pcb_fma_enhanced \"1 5\" \"0\""
    echo "  bash run_fsce_novel_methods.sh 3 all \"1 2 5\" \"0\" infer_fsce_official"
}

log() {
    echo "[$(date '+%F %T')] $*"
}

if [ -z "${SPLIT_ID}" ]; then
    show_usage
    exit 1
fi

if [[ ! " ${SPLIT_ID} " =~ ^\ [123]\ $ ]]; then
    log "ERROR: split must be 1, 2, or 3"
    exit 1
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

CONDA_BIN=${CONDA_BIN:-/home/cse/miniconda3/bin/conda}
CONDA_ENV=${CONDA_ENV:-fsod-env}
if [ -x "${CONDA_BIN}" ]; then
    eval "$(${CONDA_BIN} shell.bash hook)"
    conda activate "${CONDA_ENV}"
fi

export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN=${PYTHON_BIN:-python3}
NUM_GPUS=${NUM_GPUS:-1}
EXP_NAME=${EXP_NAME:-fsce_r101_bs8}
IMAGENET_PRETRAIN_TORCH=${IMAGENET_PRETRAIN_TORCH:-pretrain_weights/ImageNetPretrained/torchvision/resnet101-5d3b4d8f.pth}
SKIP_MISSING=${SKIP_MISSING:-1}
TMP_CFG_DIR=${TMP_CFG_DIR:-configs/PASCAL_VOC/novelMethods/generated}
mkdir -p "${TMP_CFG_DIR}"

case "${RUN_MODE}" in
    infer_fsce_official|infer_pretrained_novel|eval)
        RUN_MODE="infer_fsce_official"
        ;;
    finetune|train)
        RUN_MODE="finetune"
        ;;
    *)
        log "ERROR: unknown run mode ${RUN_MODE}"
        exit 1
        ;;
esac

declare -A METHOD_DIRS
METHOD_DIRS["pcb_fma"]="pcb_fma"
METHOD_DIRS["pcb_fma_enhanced"]="pcb_fma_enhanced"
METHOD_DIRS["pcb_fma_enhanced_neg"]="pcb_fma_enhanced_neg"
METHOD_DIRS["neg_proto_guard"]="neg_proto_guard"

if [ "${METHOD}" = "all" ]; then
    METHODS="pcb_fma pcb_fma_enhanced pcb_fma_enhanced_neg neg_proto_guard"
else
    METHODS="${METHOD}"
fi

log "Split=${SPLIT_ID} Methods=${METHODS} Shots=${SHOTS} Seeds=${SEEDS} Mode=${RUN_MODE}"

for method in ${METHODS}; do
    METHOD_DIR=${METHOD_DIRS[$method]:-}
    if [ -z "${METHOD_DIR}" ]; then
        log "ERROR: unknown method ${method}"
        exit 1
    fi

    for shot in ${SHOTS}; do
        BASE_CFG="configs/PASCAL_VOC/novelMethods/${METHOD_DIR}/split${SPLIT_ID}/${shot}shot.yaml"
        if [ ! -f "${BASE_CFG}" ]; then
            log "ERROR: missing base config ${BASE_CFG}"
            exit 1
        fi

        for seed in ${SEEDS}; do
            TRAIN_DATASET="voc_2007_trainval_all${SPLIT_ID}_${shot}shot"
            if [ "${seed}" != "0" ]; then
                TRAIN_DATASET="${TRAIN_DATASET}_seed${seed}"
            fi

            if [ "${RUN_MODE}" = "infer_fsce_official" ]; then
                MODEL_WEIGHT="checkpoints/voc/${EXP_NAME}/split${SPLIT_ID}/fsce-official/${shot}shot_seed${seed}/model_final.pth"
                OUTPUT_DIR="checkpoints/voc/${EXP_NAME}/split${SPLIT_ID}/novelMethods/${METHOD_DIR}/fsce-official/${shot}shot_seed${seed}"
                ENTRYPOINT="tools/test_net.py"
                EXTRA_FLAGS=(--eval-only)
            else
                MODEL_WEIGHT="checkpoints/voc/${EXP_NAME}/split${SPLIT_ID}/model_reset_surgery.pth"
                OUTPUT_DIR="checkpoints/voc/${EXP_NAME}/split${SPLIT_ID}/novelMethods/${METHOD_DIR}/finetune/${shot}shot_seed${seed}"
                ENTRYPOINT="tools/train_net.py"
                EXTRA_FLAGS=()
            fi

            if [ ! -f "${MODEL_WEIGHT}" ]; then
                if [ "${SKIP_MISSING}" = "1" ]; then
                    log "Skipping missing model weight ${MODEL_WEIGHT}"
                    continue
                fi
                log "ERROR: missing model weight ${MODEL_WEIGHT}"
                exit 1
            fi

            TMP_CFG="${TMP_CFG_DIR}/${METHOD_DIR}_split${SPLIT_ID}_${shot}shot_seed${seed}_${RUN_MODE}.yaml"
            cat > "${TMP_CFG}" <<CFG
_BASE_: "../${METHOD_DIR}/split${SPLIT_ID}/${shot}shot.yaml"
DATASETS:
  TRAIN: ("${TRAIN_DATASET}",)
MODEL:
  WEIGHTS: "${MODEL_WEIGHT}"
TEST:
  PCB_MODELPATH: "${IMAGENET_PRETRAIN_TORCH}"
OUTPUT_DIR: "${OUTPUT_DIR}"
CFG

            log "Running ${method} split=${SPLIT_ID} shot=${shot} seed=${seed} mode=${RUN_MODE}"
            "${PYTHON_BIN}" "${ENTRYPOINT}" --dist-url auto --num-gpus "${NUM_GPUS}" --config-file "${TMP_CFG}" "${EXTRA_FLAGS[@]}"
            rm -f "${TMP_CFG}"
        done
    done
done
