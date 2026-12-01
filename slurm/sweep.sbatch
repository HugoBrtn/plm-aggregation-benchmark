#!/bin/bash
# One job of the layer sweep: scripts/run_sweep.sh for the data sets, models and layers given in
# the environment (DATASETS, MODELS, LAYERS). Submitted by slurm/submit_sweep.sh; adapt the
# resources below (or pass them to sbatch) to your cluster.
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH -o logs/slurm.%x.%j.out
#SBATCH --signal=B:TERM@300
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "[INFO] $(date --iso-8601=seconds) host $(hostname) job ${SLURM_JOB_ID:-}: DATASETS=${DATASETS:-} MODELS=${MODELS:-} LAYERS=${LAYERS:-}"
if [[ -n "${CONDA_ENV:-}" ]]; then
  eval "$(conda shell.bash hook)"
  conda activate "$CONDA_ENV"
fi
export THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" NUMBA_NUM_THREADS="$THREADS"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$PWD/.cache/numba}"
# SIGTERM before the time limit: the running step saves its progress (exit 143); resubmit the
# same job (or run slurm/submit_sweep.sh again) to resume.
bash scripts/run_sweep.sh &
CHILD=$!
trap 'kill -TERM "$CHILD" 2>/dev/null' TERM
wait "$CHILD"; code=$?
kill -0 "$CHILD" 2>/dev/null && wait "$CHILD"
echo "[INFO] $(date --iso-8601=seconds) exit code $code"
exit "$code"
