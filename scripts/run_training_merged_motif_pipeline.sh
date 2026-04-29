#!/usr/bin/env bash
set -euo pipefail

CONDA_PY="/var/conda/envs/nlp/bin/python"
STREME_BIN="/var/conda/envs/nlp/bin/streme"
TOMTOM_BIN="/var/conda/envs/nlp/bin/tomtom"

PROJECT_ROOT="/home/wangxing/wwl"
CONFIG="${PROJECT_ROOT}/configs/motif_training_merged_seq_bio_mge_film_no_comp.yaml"
WEIGHTS="${PROJECT_ROOT}/zzzzzzzzisland/checkpoints/seq_bio_mge_film_no_comp/best_gi_model.pth"

RUN_TAG="${1:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${PROJECT_ROOT}/results/motif_training_merged_seq_bio_mge_film_no_comp_${RUN_TAG}"
WHITEBOX_DIR="${OUT_ROOT}/whitebox_groups"
MOTIF_DIR="${OUT_ROOT}/streme_fullwindow_g1_vs_controls"
LOG_DIR="${OUT_ROOT}/logs"

mkdir -p "${WHITEBOX_DIR}" "${MOTIF_DIR}" "${LOG_DIR}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F', ' '
      BEGIN {best=-1; best_free=-1}
      {
        idx=$1; total=$2; used=$3; util=$4; free=total-used;
        if (util <= 60 && free > best_free) {
          best=idx; best_free=free;
        }
      }
      END {
        if (best >= 0) print best;
      }'
}

GPU_ID="${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "${GPU_ID}" ]]; then
  GPU_ID="$(pick_gpu || true)"
fi
if [[ -z "${GPU_ID}" ]]; then
  GPU_ID="0"
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "[INFO] run_tag=${RUN_TAG}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] out_root=${OUT_ROOT}"
echo "[INFO] config=${CONFIG}"
echo "[INFO] weights=${WEIGHTS}"

"${CONDA_PY}" "${PROJECT_ROOT}/scripts/build_whitebox_groups.py" \
  --config "${CONFIG}" \
  --weights "${WEIGHTS}" \
  --out_dir "${WHITEBOX_DIR}" \
  --batch_size 128 \
  --num_workers 4 \
  --use_amp \
  > "${LOG_DIR}/01_build_whitebox_groups.log" 2>&1

"${CONDA_PY}" "${PROJECT_ROOT}/scripts/run_motif_discovery.py" \
  --positive_fasta "${WHITEBOX_DIR}/G1_high_conf_positive.windows.fa" \
  --negative_fasta "${WHITEBOX_DIR}/G2_G3_G4_controls.windows.fa" \
  --out_dir "${MOTIF_DIR}" \
  --streme_bin "${STREME_BIN}" \
  --tomtom_bin "${TOMTOM_BIN}" \
  --nmotifs 12 \
  --minw 5 \
  --maxw 16 \
  --time 1800 \
  --seed 42 \
  > "${LOG_DIR}/02_run_motif_discovery.log" 2>&1

echo "[OK] done"
echo "[OK] results=${OUT_ROOT}"
