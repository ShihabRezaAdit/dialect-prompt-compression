#!/usr/bin/env bash
# Rendering for an exploratory script as a Slurm CPU array (one render task per array task, no GPU).
# Usage (via run_main.sh): sbatch --array=0-<N-1> ... slurm/script_render_array.sbatch <script> <N>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source cluster.env
export HF_HOME HF_HUB_OFFLINE NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export DIALECT_COMPRESSION_CONFIG="${DIALECT_COMPRESSION_CONFIG:-configs/main.yaml}" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SCRIPT="$1"; N="$2"
[ -z "${MODULES_render:-}" ] || module load $MODULES_render
source "$ENV_ROOT/env-render/bin/activate"
echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0}/$N on $(hostname): $SCRIPT"
start=$(date +%s)
python "$SCRIPT" render "$N"
echo "runtime_seconds=$(( $(date +%s) - start ))"
