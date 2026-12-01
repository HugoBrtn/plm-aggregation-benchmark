#!/usr/bin/env bash
# Runs one protcomp command, or an external tool, with timing, resource monitoring and
# signal handling:
#
#   bash run.sh <command> [options...]        # e.g. bash run.sh embed scope40 --family esmc --layers 1-36
#   bash run.sh --exec <label> [--category C] -- <program> [args...]   # external tool, e.g. foldseek
#
# Every attempt is appended to $PROTCOMP_DATA/logs/steps.tsv (command, status OK /
# FAILED / INTERRUPTED, seconds, start, end, job id, host, arguments). SIGTERM (Slurm,
# --signal=B:TERM@300) and SIGINT are forwarded to the Python process, which saves its
# progress when it can and exits with 143 (rerun the same command to resume; slurm/step.sbatch
# requeues the job).
# Throughput and peak GPU memory of each command: $PROTCOMP_DATA/logs/bench.tsv. Resources of
# every step (wall and CPU time, memory of the process tree, GPU use and energy), through
# protcomp/monitor.py: $PROTCOMP_DATA/logs/resources.tsv; the step
# id PROTCOMP_STEP_ID is shared with bench.tsv. MONITOR=0 runs without the monitor.
#
# Environment: PROTCOMP_DATA (default ./data), PYTHON (default python), DEVICE
# (passed as --device when the command takes it and none is given), THREADS.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROTCOMP_DATA="${PROTCOMP_DATA:-$ROOT/data}"
PYTHON="${PYTHON:-python}"
[[ $# -ge 1 ]] || { sed -n '2,15p' "$0"; exit 2; }
mkdir -p "$PROTCOMP_DATA/logs"
TIMES="$PROTCOMP_DATA/logs/steps.tsv"
[[ -f "$TIMES" ]] || printf 'command\tstatus\tseconds\tstarted_at\tended_at\tjob_id\thost\targs\n' > "$TIMES"

MON=()
if [[ "$1" == --exec ]]; then
  [[ $# -ge 4 ]] || { echo "[ERROR] usage: run.sh --exec <label> [--category C] -- <program> [args...]" >&2; exit 2; }
  cmd="$2"; shift 2
  MON=(--label "$cmd")
  if [[ "$1" == --category ]]; then MON+=(--category "$2"); shift 2; fi
  [[ "$1" == -- ]] && shift
  RUN=("$@")
else
  cmd="$1"
  RUN=("$PYTHON" -m protcomp "$@")
fi
export PROTCOMP_STEP_ID="$(date +%Y%m%d%H%M%S)-$$"
cd "$ROOT"
started="$(date --iso-8601=seconds)"; t0=$SECONDS
echo "[STEP] $* (data $PROTCOMP_DATA, host $(hostname), job ${SLURM_JOB_ID:-none})"
CHILD=""
trap 'echo "[WARN] signal received: stopping $cmd"; [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null' TERM INT
if [[ "${MONITOR:-1}" == 1 ]]; then
  "$PYTHON" -m protcomp.monitor "${MON[@]}" -- "${RUN[@]}" &
else
  "${RUN[@]}" &
fi
CHILD=$!
while :; do
  wait "$CHILD"; code=$?
  kill -0 "$CHILD" 2>/dev/null || break
done
case "$code" in 0) result=OK ;; 143) result=INTERRUPTED ;; *) result=FAILED ;; esac
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cmd" "$result" "$((SECONDS - t0))" "$started" "$(date --iso-8601=seconds)" "${SLURM_JOB_ID:-}" "$(hostname)" "$*" >> "$TIMES"
echo "[RESULT] $cmd: $result in $((SECONDS - t0)) s"
exit "$code"
