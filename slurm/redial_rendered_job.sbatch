#!/usr/bin/env bash
# One rendered-ReDial job (scripts/redial_rendered.py): GPU steps one GPU and 4 CPUs; rendering, collect, prompts and analyze CPU-only
# on the CPU partition; cached models only.
# Usage (via run_main.sh): sbatch ... slurm/redial_rendered_job.sbatch <env short name> <P> <redial_rendered.py args...>
#   P = 1: run the step once (inside an array, SLURM_ARRAY_TASK_ID is the shard index).
#   P > 1, "render": P render processes at the same time on this job's CPUs ("render P t" for t = 0..P-1); each resumes its shard.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source cluster.env
export HF_HOME HF_HUB_OFFLINE=1 NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export DIALECT_COMPRESSION_CONFIG="${DIALECT_COMPRESSION_CONFIG:-configs/main.yaml}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SHORT="$1"; P="$2"; shift 2
LIMIT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null || echo unknown)
echo "requested CPUs per task: ${SLURM_CPUS_PER_TASK:-unset}; GPUs: ${SLURM_GPUS_ON_NODE:-${SLURM_JOB_GPUS:-unset}}; wall time limit: $LIMIT"
echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname) env=env-$SHORT trial=${redial_rendered_TRIAL:-0} P=$P args=$*"
MV="MODULES_${SHORT}"; MODS="${!MV:-${MODULES:-}}"
[ -z "$MODS" ] || module load $MODS
source "$ENV_ROOT/env-$SHORT/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "no GPU in this job"
if [ "${redial_rendered_TRIAL:-0}" = 1 ]; then RDIR=runs/redial_rendered_TRIAL/render; else RDIR=runs/redial_rendered/render; fi
ID="${SLURM_JOB_ID:-local}"
start=$(date +%s)
if [ "$P" -eq 1 ]; then
  python scripts/redial_rendered.py "$@"
elif [ "${1:-}" = render ]; then
  [ $# -eq 2 ] && [ "$2" = "$P" ] || { echo "render: give 'render $P' (shard count equal to P)"; exit 1; }
  for t in $(seq 0 $((P - 1))); do
    python scripts/long_input_renderguard.py trim "$RDIR/shards/shard_$(printf %03d "$t").jsonl" || exit 1
  done
  for t in $(seq 0 $((P - 1))); do
    python scripts/redial_rendered.py render "$P" "$t" > "logs/redial_rendered_render_${ID}_$t.out" 2>&1 &
  done
  fail=0
  for j in $(jobs -p); do wait "$j" || fail=1; done
  grep -h "render task" "logs/redial_rendered_render_${ID}"_*.out || true
  [ "$fail" -eq 0 ] || { echo "a render task failed; see logs/redial_rendered_render_${ID}_*.out"; exit 1; }
else
  echo "P > 1 is for render only"; exit 1
fi
rt=$(( $(date +%s) - start ))
echo "runtime_seconds=$rt"
