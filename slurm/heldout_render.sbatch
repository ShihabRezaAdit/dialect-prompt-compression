#!/usr/bin/env bash
# Rendering for the held-out test: runs N render tasks, P at a time, on this job's CPU cores (no GPU is used, so the
# output does not depend on the partition). As a CPU array (P = 1) each array task runs its own one.
# Usage (via run_main.sh): sbatch ... slurm/heldout_render.sbatch <N> <P>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source cluster.env
export HF_HOME HF_HUB_OFFLINE NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export DIALECT_COMPRESSION_CONFIG="${DIALECT_COMPRESSION_CONFIG:-configs/main.yaml}" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
N="$1"; P="$2"
[ -z "${MODULES_render:-}" ] || module load $MODULES_render
source "$ENV_ROOT/env-render/bin/activate"
echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname): $N render tasks, $P at a time"
start=$(date +%s)
if [ "$P" -eq 1 ]; then
  python scripts/heldout.py render "$N"
else

  for t in $(seq 0 $((N - 1))); do
    while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 5; done
    python scripts/heldout.py render "$N" "$t" > "logs/heldout_render_${SLURM_JOB_ID:-local}_$t.out" 2>&1 &
  done
  for j in $(jobs -p); do wait "$j" || true; done
  grep -h "render task" "logs/heldout_render_${SLURM_JOB_ID:-local}"_*.out | wc -l
fi
echo "runtime_seconds=$(( $(date +%s) - start ))"
