#!/usr/bin/env bash
# Resumable Experiment 1 runner (all fits incl. LieSpline-DP + all same-machine 1,200-run MuJoCo screens + report).
# Usage:
#   WORKERS=24 bash scripts/run_exp1_remote.sh
#   PYTHON_CMD=python WORKERS=24 bash scripts/run_exp1_remote.sh   # conda env without uv

set -euo pipefail

WORKERS="${WORKERS:-16}"
PYTHON_CMD="${PYTHON_CMD:-uv run python}"
ROOT="data/robomimic/datasets/tool_hang/ph"
RAW="${ROOT}/low_dim_abs.hdf5"
BSP_DIR="${ROOT}/bsp_fits"
LS_DIR="${ROOT}/liespline_fits"
SCREEN_DIR="docs/tool_hang/exp1_bsp/screening"
REPORT_DIR="docs/tool_hang/exp1_bsp/report"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "${SCREEN_DIR}" "${REPORT_DIR}"

echo "=== [1/4] BSP-10D and BSP-9D fits (all 200 demos) ==="
if [ ! -f "${BSP_DIR}/bsp_9d_eps0.015.hdf5" ] || [ ! -f "${BSP_DIR}/bsp_10d_eps0.002.hdf5" ]; then
  ${PYTHON_CMD} scripts/fit_bsp.py --workers "${WORKERS}"
else
  echo "Skipping fit_bsp.py (outputs already exist)"
fi

echo "=== [2/4] S-fit and E-fit manifold Bezier fits (rest-start, L=[0.01, 0.165, 0.10]) ==="
for c in 3.5 3.0 2.5 2.35; do
  out="${ROOT}/bezier_h34_rest_c${c}_S.hdf5"
  if [ ! -f "${out}" ]; then
    echo "Fitting S-fit c=${c}..."
    ${PYTHON_CMD} scripts/fit_knots.py \
      --actions "${RAW}" --demos all --rules S --rest-start \
      --lengths 0.01 0.165 0.10 --c "${c}" --tag "h34_rest_c${c}" \
      --workers "${WORKERS}"
  else
    echo "Skipping ${out} (exists)"
  fi
done

for c in 2.5 2.35; do
  out="${ROOT}/bezier_exp1_rest_c${c}_E.hdf5"
  if [ ! -f "${out}" ]; then
    echo "Fitting E-fit c=${c}..."
    ${PYTHON_CMD} scripts/fit_knots.py \
      --actions "${RAW}" --demos all --rules E --rest-start \
      --lengths 0.01 0.165 0.10 --c "${c}" --tag "exp1_rest_c${c}" \
      --workers "${WORKERS}"
  else
    echo "Skipping ${out} (exists)"
  fi
done

echo "=== [2b/4] LieSpline-DP SE(3) B-spline fits (S=2,3; unweighted and contact-weighted) ==="
if [ ! -f "${LS_DIR}/liespline_unw_s2.hdf5" ] || [ ! -f "${LS_DIR}/liespline_unw_s3.hdf5" ] \
  || [ ! -f "${LS_DIR}/liespline_wt_s2.hdf5" ] || [ ! -f "${LS_DIR}/liespline_wt_s3.hdf5" ]; then
  ${PYTHON_CMD} scripts/fit_liespline.py --strides 2 3 --variants unw wt --workers "${WORKERS}" --out-dir "${LS_DIR}"
else
  echo "Skipping fit_liespline.py (outputs already exist)"
fi

screen_one() {
  local actions="$1"
  local out="$2"
  if [ -f "${out}" ]; then
    echo "Skipping screen ${out} (exists)"
    return
  fi
  echo "Screening ${actions} -> ${out} (workers=${WORKERS})..."
  ${PYTHON_CMD} scripts/screen_replay.py \
    --actions "${actions}" --demos all --seeds 5 --hold 60 \
    --workers "${WORKERS}" --out "${out}"
}

echo "=== [3/4] Same-machine MuJoCo screens (200 demos x 6 seeds = 1,200 runs each) ==="
screen_one "${RAW}" "${SCREEN_DIR}/raw.json"

for c in 3.5 3.0 2.5 2.35; do
  screen_one "${ROOT}/bezier_h34_rest_c${c}_S.hdf5" "${SCREEN_DIR}/s_c${c}.json"
done

for c in 2.5 2.35; do
  screen_one "${ROOT}/bezier_exp1_rest_c${c}_E.hdf5" "${SCREEN_DIR}/e_c${c}.json"
done

for eps in 0.05 0.03 0.02 0.01 0.002; do
  screen_one "${BSP_DIR}/bsp_10d_eps${eps}.hdf5" "${SCREEN_DIR}/bsp_10d_eps${eps}.json"
done

for eps in 0.03 0.02 0.015 0.01 0.002; do
  screen_one "${BSP_DIR}/bsp_9d_eps${eps}.hdf5" "${SCREEN_DIR}/bsp_9d_eps${eps}.json"
done

for v in unw wt; do
  for st in 2 3; do
    screen_one "${LS_DIR}/liespline_${v}_s${st}.hdf5" "${SCREEN_DIR}/liespline_${v}_s${st}.json"
  done
done

echo "=== [4/4] Generating Experiment 1 report and plots ==="
${PYTHON_CMD} scripts/exp1_report.py \
  --screen-dir "${SCREEN_DIR}" --raw "${SCREEN_DIR}/raw.json" --out-dir "${REPORT_DIR}"
