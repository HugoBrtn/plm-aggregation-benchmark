#!/usr/bin/env bash
# Layer sweep on a Slurm cluster: one GPU job (slurm/sweep.sbatch) per data set, model and batch
# of LAYER_BATCH layers (default 4). Layers already done are skipped (python -m protcomp.plan),
# so the script can be run again after a failure or a time limit.
#
#   bash slurm/submit_sweep.sh                       # DRY_RUN=1 prints the sbatch commands only
#   DATASETS="uscg" MODELS="esm2 prott5" bash slurm/submit_sweep.sh
#   SBATCH_ARGS="--account=myproject --partition=gpu" CONDA_ENV=plmagg bash slurm/submit_sweep.sh
#
# MAX_JOBS (default 2) jobs run at a time: each job waits for the end of the job submitted
# MAX_JOBS earlier (disk: each job holds the embeddings of LAYER_BATCH layers, see run_sweep.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PROTCOMP_DATA="${PROTCOMP_DATA:-$ROOT/data}"
PYTHON="${PYTHON:-python}"
DATASETS="${DATASETS:-scope40 uscg species4}"
MODELS="${MODELS:-esm2 prott5 esmc}"
LAYER_BATCH="${LAYER_BATCH:-4}"
MAX_JOBS="${MAX_JOBS:-2}"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p logs
jobs=()
for ds in $DATASETS; do
  for model in $MODELS; do
    mapfile -t layers < <("$PYTHON" -m protcomp.plan "$ds" "$model" | awk '{print $2}' | sort -n -u)
    for ((i = 0; i < ${#layers[@]}; i += LAYER_BATCH)); do
      batch=$(IFS=,; echo "${layers[*]:i:LAYER_BATCH}")
      dep=()
      n=${#jobs[@]}
      (( n >= MAX_JOBS )) && dep=(--dependency="afterany:${jobs[n - MAX_JOBS]}")
      cmd=(sbatch --parsable -J "sweep_${ds}_${model}_${batch//,/-}" --export=ALL ${SBATCH_ARGS:-} "${dep[@]}" slurm/sweep.sbatch)
      if [[ "$DRY_RUN" == 1 ]]; then
        echo "DATASETS=$ds MODELS=$model LAYERS=$batch ${cmd[*]}"
        jobs+=("dry$n")
      else
        id=$(DATASETS="$ds" MODELS="$model" LAYERS="$batch" LAYER_BATCH="$LAYER_BATCH" "${cmd[@]}")
        echo "[INFO] $ds $model layers $batch: job $id"
        jobs+=("$id")
      fi
    done
  done
done
echo "[INFO] ${#jobs[@]} jobs; when all are done: python -m protcomp select"
