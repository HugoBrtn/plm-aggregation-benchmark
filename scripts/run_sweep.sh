#!/usr/bin/env bash
# Layer sweep on one machine with a GPU: for every data set and model, every layer (ESM-2 1-33,
# ProtT5 0-24, ESM C 1-36), normalised and raw hidden states, the four levels are computed,
# evaluated, and the intermediate files removed. What is already done is skipped
# (python -m protcomp.plan), so the script can be stopped and run again.
#
#   bash scripts/run_sweep.sh
#   DATASETS="uscg" MODELS="esm2" bash scripts/run_sweep.sh
#   DATASETS="scope40" MODELS="prott5" LAYERS="24" bash scripts/run_sweep.sh   # final layer only
#
# Per batch of LAYER_BATCH layers (default 4): embeddings of the batch (one pass of the model),
# then for each representation levels 1-3 (CPU, or GPU for the SWE descriptors) and DTW (GPU),
# then the evaluation, which writes <data>/<dataset>/results/layers/<rep>/ and removes the
# scores or pair measures (KEEP_MEASURES=1 keeps them); the embeddings of the batch are removed
# at the end (KEEP_EMBEDDINGS=1 keeps them).
#
# Disk: about 5 GB per SCOPe40 layer, 6 GB per four-proteome layer, 2.3 GB per single-copy-gene
# layer, for the layers of one batch. GPU: 16 GB or more recommended (ProtT5 embeddings).
# Environment: PROTCOMP_DATA (default ./data), DEVICE (cuda), THREADS, LAYER_BATCH, LAYERS
# (comma-separated subset of the layers), DATASETS, MODELS, KEEP_MEASURES, KEEP_EMBEDDINGS.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PROTCOMP_DATA="${PROTCOMP_DATA:-$ROOT/data}"
PYTHON="${PYTHON:-python}"
DATASETS="${DATASETS:-scope40 uscg species4}"
MODELS="${MODELS:-esm2 prott5 esmc}"
LAYER_BATCH="${LAYER_BATCH:-4}"
DEVICE="${DEVICE:-cuda}"
THREADS="${THREADS:-$(nproc)}"
export THREADS
KEEP_MEASURES="${KEEP_MEASURES:-0}"
KEEP_EMBEDDINGS="${KEEP_EMBEDDINGS:-0}"
step() { bash "$ROOT/run.sh" "$@"; }

for ds in $DATASETS; do
  for model in $MODELS; do
    plan_out=$("$PYTHON" -m protcomp.plan "$ds" "$model")
    declare -A reps_of=(); layers=(); evaluate_only=()
    while read -r rep layer status; do
      [[ -n "${rep:-}" ]] || continue
      if [[ -n "${LAYERS:-}" && ",$LAYERS," != *",$layer,"* ]]; then continue; fi
      if [[ "$status" == evaluate ]]; then evaluate_only+=("$rep"); continue; fi
      [[ -n "${reps_of[$layer]+set}" ]] || layers+=("$layer")
      reps_of[$layer]="${reps_of[$layer]:-}${reps_of[$layer]:+ }$rep"
    done <<<"$plan_out"
    remove=""
    if [[ "$KEEP_MEASURES" != 1 ]]; then
      [[ "$ds" == scope40 ]] && remove="--remove-scores" || remove="--remove-measures"
    fi
    evaluate() {
      local list; list=$(IFS=,; echo "$*")
      if [[ "$ds" == scope40 ]]; then step scope-evaluate --reps "$list" $remove; else step pairs-analyze "$ds" --reps "$list" $remove; fi
    }
    if [[ ${#evaluate_only[@]} -gt 0 ]]; then evaluate "${evaluate_only[@]}"; fi
    echo "[INFO] $ds $model: ${#layers[@]} layers to compute"
    for ((i = 0; i < ${#layers[@]}; i += LAYER_BATCH)); do
      batch=("${layers[@]:i:LAYER_BATCH}")
      new_stores=()
      for l in "${batch[@]}"; do
        d="$PROTCOMP_DATA/$ds/embeddings/${model}_l$l"
        [[ -e "$d" ]] || new_stores+=("$d")
      done
      step embed "$ds" --family "$model" --layers "$(IFS=,; echo "${batch[*]}")" --max-batch 64 --device "$DEVICE"
      reps=()
      for l in "${batch[@]}"; do reps+=(${reps_of[$l]}); done
      for rep in "${reps[@]}"; do
        if [[ "$ds" == scope40 ]]; then
          step scope-classic --rep "$rep" --device "$DEVICE"
          step scope-dtw --rep "$rep" --device "$DEVICE" --threads "$THREADS"
        else
          step pairs-classic "$ds" --rep "$rep" --device "$DEVICE"
          step pairs-dtw "$ds" --rep "$rep" --device "$DEVICE" --threads "$THREADS"
        fi
      done
      evaluate "${reps[@]}"
      if [[ "$KEEP_EMBEDDINGS" != 1 && ${#new_stores[@]} -gt 0 ]]; then rm -rf "${new_stores[@]}"; fi
    done
    unset reps_of
  done
done
echo "[INFO] sweep done; then: python -m protcomp select"
