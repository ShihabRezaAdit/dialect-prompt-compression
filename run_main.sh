#!/usr/bin/env bash
# Main-study driver. Usage: ./run_main.sh <step> [options]
# CPU steps run in the current shell (login node); rendering goes to a Slurm CPU array, compression
# and mechanism scoring to one-GPU Slurm arrays (one task per shard), using cluster.env.
# Steps, in order:
#   setup            create the five environments and lock their versions (login node, internet)
#   download         SQuAD validation, REAL-AAE (SHA-256 checked), MeetingBank-LLMCompressed, the three compressor models
#   warmup           fill the spaCy/NLTK/Stanza caches and render one sentence
#   test             run the unit tests (required by the plan record)
#   items            fix the rendering_audit item lists (SQuAD validation, REAL-AAE study pairs, audit draw)
#   record_plan        write plan_record/plan_record_main.md (then commit and push it)
#   render           write render jobs and submit the rendering array
#   render-collect   merge the rendering shards
#   audit-export     --sheet rendering_audit_audit, or --sheet rendering_audit_relabel (at least 7 days after the rendering_audit_audit import)
#   audit-import     --sheet rendering_audit_audit | rendering_audit_relabel (stops on any unknown or missing label)
#   audit-report     audit shares, strict D5 counts, re-label agreement
#   compress         write compression jobs and submit L1, L2 and SC as GPU arrays
#   compress-shard   re-submit one shard: ./run_main.sh compress-shard <L1|L2|SC> <index>
#   compress-collect merge the compression shards
#   analyze-retention       random control R, then retention, families and the retention report
#   mech             submit the mechanism scorers L1, L2, SC as GPU arrays
#   mech-shard       re-submit one shard: ./run_main.sh mech-shard <L1|L2|SC> <index>
#   mech-analyze     MeetingBank counts, then the mechanism tables and report
#   rendered_vs_natural-render        rendered_vs_natural (exploratory): render the SAE side of the REAL-AAE tweets into AAVE (CPU array)
#   rendered_vs_natural-render-collect  merge the rendered_vs_natural rendering shards
#   rendered_vs_natural-compress      compress the rendered tweets with L1, L2, SC (GPU arrays)
#   rendered_vs_natural-compress-collect  merge them and build R (matched to L2)
#   rendered_vs_natural-analyze       rendered versus natural AAE, and the matched-feature check
#   --- second plan record (generation) ---
#   download-gen     free-space check, the six answer models, SQuAD train (login node, internet)
#   setup-check      setup-check items and their L1 compression (1 GPU task)
#   setup-gen        setup check: each of mistral7b, gemma9b, llama8b_fp8, llama70b_fp8 answers the 200 prompts twice (1 GPU task each)
#   setup-report     identical answers per model, pass flag, noise floor
#   passage_only-prompts       passage_only and scale_precision prompts, primary set, checksums
#   record-plan-gen    write plan_record/plan_record_gen.md for passage_only, question_aware, scale_precision (then commit and push it)
#   amendment-gen <text>  append a logged deviation to plan_record_gen.md before it takes effect (then commit it)
#   protection-check         protection trial check: 20 passages x L1, L2, SC with markers protected (3 GPU tasks)
#   protection-check-report  all markers kept at their own position? keep rate within 0.05?
#   record-plan-protection     write plan_record/plan_record_protection.md after the trial check passes (then commit and push it)
#   gen <EXP> [MODEL...]  answer arrays: EXP = passage_only, question_aware, protection or scale_precision (default models: passage_only/question_aware/protection llama8b-gemma9b, scale_precision llama8b_fp8 llama70b_fp8)
#   gen-shard <EXP> <MODEL> <i>  re-submit one generation task (it resumes where it stopped)
#   question_aware               LL compression of the SAE passage per question (GPU arrays; question_aware-shard <i> re-runs one); then question_aware-collect
#   protection               protected compressions (GPU arrays); then protection-collect
#   amendment-protection <text>  append a logged change to plan_record_protection.md before it takes effect (then commit it)
#   random_protection              random_protection: random non-marker words protected (GPU arrays; random_protection-shard <c> <i>); then random_protection-collect
#   redial-items         ReDial vanilla pairs at the pinned revision (login node, internet)
#   redial               redial compression (GPU arrays; redial-shard <c> <i>); then redial-collect; gen redial
#   analyze-passage_only | analyze-question_aware | analyze-protection | analyze-scale_precision | analyze-redial | analyze-random_protection
#   l1-tail          analysis of retention's L1 outputs: compressed windows versus the uncompressed tail (1 GPU task)
#   indian_english-render        indian_english (exploratory): render the SQuAD validation passages into Indian English (CPU array)
#   indian_english-render-gpu [nogpu]  fallback if the CPU array is held by the CPU quota: the same 32 render tasks in one job on
#                    the GPU partition (one GPU and 32 CPUs, 16 tasks at a time; 'nogpu': no GPU requested)
#   indian_english-render-collect  merge the indian_english rendering shards (rendering methods, markers)
#   indian_english               compress the Indian English passages with L1, L2, SC (GPU arrays; indian_english-shard <c> <i>)
#   indian_english-compress-collect  merge them and build R (matched to L2); then analyze-indian_english
#   rendered_vs_natural_m              rendered_vs_natural_scorer_analysis (exploratory): scorer_analysis scorers on the rendered_vs_natural rendered tweets (GPU arrays L1 4, L2 1, SC 4;
#                    rendered_vs_natural_m-shard <S> <i> re-runs one); then rendered_vs_natural_m-analyze (also the tie-averaged scorer_analysis Spearman)
#   --- robustness analyses ---
#   saved-output-checks            alternative_scoring-initial_correctness and broken_word_check from saved outputs on the login node (one core, low priority; env-stats); saved-output-checks-slurm: one CPU job
#   check-llmlingua_settings           llmlingua_settings: LLMLingua configuration check on 100 SAE passages (1 GPU task, env-compress)
#   saved-output-checks-report     merge alternative_scoring-initial_correctness, broken_word_check and llmlingua_settings into runs/saved_output_checks/results/saved_output_checks.json and the report
#   check-partial_words           partial_words: Delta_s with partial words counted as kept, same tweets and ReDial (login node, one core; env-stats)
#   length-matched-controls-prepare    own_length_random: random deletion matched to L1 (words, whole words) and SC (SQuAD, ReDial) and the prompts (env-stats)
#   length-matched-controls-gen [SET] [MODEL...]  own_length_random answers (GPU arrays; SET squad|redial, default both; models llama8b-gemma9b)
#   length-matched-controls-gen-shard <SET> <MODEL> <i>  re-submit one own_length_random generation task (it resumes where it stopped)
#   length-matched-controls-analyze    own_length_random: each compressor minus its matched random deletion
#   further-analyses            change_kinds and content_pairs from saved outputs (login node, one core; env-stats), and own_length_random's saved generation speed
#   further-analyses-prepare other_rates | word_choice [SC|L2]  other_rates / word_choice texts and prompts, with keep-count checks (login node, one core; word_choice default SC)
#   further-analyses-gen <SET> [MODEL...]  other_rates / word_choice answers (GPU arrays; SET other_rates_0.75, other_rates_0.33, word_choice_SC or word_choice_L2; models llama8b-gemma9b)
#   further-analyses-gen-shard <SET> <MODEL> <i>  re-submit one other_rates / word_choice generation task (it resumes where it stopped)
#   further-analyses-analyze other_rates | word_choice [SC|L2]  other_rates: the two keep rates; word_choice: the projected choice of words
#   further-analyses-speed      own_length_random's saved generation speed (login node)
#   check-redial_reasoning-prepare | check-redial_reasoning-gen [MODEL...] | check-redial_reasoning-analyze   redial_reasoning: ReDial integrated reasoning (gen: GPU arrays)
#   check-longllmlingua_aae-compress  longllmlingua_aae: LongLLMLingua on AAVE passages with AAVE questions (GPU array); then check-longllmlingua_aae-collect,
#                    check-longllmlingua_aae-gen [MODEL...] (GPU arrays), check-longllmlingua_aae-analyze
#   check-redial_longllmlingua-shard <redial_reasoning|longllmlingua_aae> <MODEL> <i>   re-submit one redial_reasoning / longllmlingua_aae answer task; check-redial_longllmlingua-shard longllmlingua_aae LL <i>: one compression task
#   heldout-check    SQuAD train articles with no used paragraph, on the pinned copy (login node, env-gen)
#   check-longllmlingua_broken           longllmlingua_broken: LongLLMLingua's broken words and gold answers (login node, one core)
#   check-recomp <download|jobs|score|prepare|gen|analyze>   recomp: RECOMP extractive, in this order (download: internet; score, gen: GPU)
#   check-remedy <jobs|rewrite|collect|sc|prepare|gen|analyze>   remedy: practical remedy for SC, in this order (rewrite, sc, gen: GPU)
#   check-recomp_remedy-gen <recomp|remedy|remedy_rd> <MODEL>   re-submit one answer task
#   --- held-out confirmatory test (plan_record/plan_record_heldout.md must be committed first) ---
#   heldout <cost|items|render|render-collect|compress|prepare|gen|analyze>   in this order (render: CPU array; heldout render-gpu
#                    runs the same tasks on the GPU partition's cores; compress, gen: GPU); re-run a step to resume it
#   heldout-rates <jobs|compress|prepare|gen|analyze>   held-out test at keep rates 0.75 and 0.33 (confirmatory;
#                    plan_record/plan_record_heldout_rates.md must be committed first); compress, gen: GPU
#   heldout-rates <seventy-prepare|seventy-gen|seventy-analyze>   70B on the held-out passages at 0.5 (exploratory)
#   sc-mech <cpu|neutral-check|neutral-compress|neutral-prepare|gen|neutral-analyze>   SC mechanism (exploratory;
#                    neutral-*: oracle with a dialect-neutral score); neutral-check, neutral-compress, gen: GPU
#   indian_english-ans <items|render|render-collect|prepare|gen|analyze>   Indian English answers (exploratory; no human audit):
#                    render the questions (CPU array), then answers at 0.5 (gen: GPU)
#   --- long inputs, HotpotQA (plan_record/plan_record_long_input.md must be committed first; GPU jobs 1 GPU and 4 CPUs; rendering, collect, prompts
#       and analyze CPU-only on CPU_PARTITION; Selective Context packed, 8 processes on 1 GPU per keep rate) ---
#   long_input-download   the pinned HotpotQA file (login node, internet)
#   long_input-measure    read-only lengths and limits (login node)
#   long_input-prepare    the draw (login node, once)
#   long_input-trial [resume]  the first 20 drawn questions end to end with llama8b (runs/long_input_TRIAL/), plus the packed-vs-array check
#   long_input-render     the full-set rendering as LI_RENDER_JOBS jobs (default 8) of LI_RENDER_PER_JOB shards (default 4) of the
#                        LI_RENDER_SHARDS-shard split (default 32), each LI_RENDER_MEM (32G) and LI_RENDER_TIME (48:00:00); resumes
#   long_input-queue <render jobs... | done>  every full-set job with dependencies; collect waits for all render jobs; GPU jobs wait
#                        for the trial analyze and pack check unless sacct shows both COMPLETED
#   long_input-runtimes   longest runtime per job name and x 1.5;  long_input-analyze  the analysis on the login node (fallback)
#   --- ReDial, rendered versus speaker-written AAVE (exploratory; plan_record/plan_record_redial_rendered.md must be committed first; GPU jobs
#       1 GPU and 4 CPUs; rendering, collect, prompts and analyze CPU-only on CPU_PARTITION) ---
#   redial-rendered-trial     the first 20 of the 662 pairs end to end with llama8b (runs/redial_rendered_TRIAL/): render, SC, prompts, answers, analysis
#   redial-rendered-queue     every full-set job with dependencies: rendering (RR_RENDER_PROCS processes, default 16, 8 GB each), collect,
#                             SC, prompts, answers llama8b to gemma9b, analysis; GPU jobs wait for the trial analysis unless sacct shows it COMPLETED
#   status           which outputs exist
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
[ -f cluster.env ] || { echo "cluster.env not found"; exit 1; }
# shellcheck disable=SC1091
source cluster.env
for v in PARTITION GPU_GRES ENV_ROOT HF_HOME NLP_DATA; do
  [ -n "${!v:-}" ] || { echo "cluster.env: $v is required"; exit 1; }
done
export HF_HOME HF_HUB_OFFLINE NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export PYTHONUNBUFFERED=1
export DIALECT_COMPRESSION_CONFIG="configs/main.yaml"
mkdir -p "$NLTK_DATA" "$STANZA_RESOURCES_DIR" logs
CFG="$DIALECT_COMPRESSION_CONFIG"

step="${1:-}"; shift || true
SHEET=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sheet) SHEET="$2"; shift ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done

act() {  # act <short env name>
  local v="MODULES_$1"; local m="${!v:-${MODULES:-}}"
  [ -z "$m" ] || module load $m
  source "$ENV_ROOT/env-$1/bin/activate"
}
ix() { python -m dialect_compression "$@" --config "$CFG"; }
qos() { local e=(); [ -n "${ACCOUNT:-}" ] && e+=(--account "$ACCOUNT"); [ -n "${QOS:-}" ] && e+=(--qos "$QOS"); echo "${e[@]}"; }

shards() {  # shards <section> <name>: number of shards in the config (the "shards: {...}" line of that section)
  awk -v sec="$1:" -v key="$2" '
    /^[^ #]/ { insec = ($1 == sec) }
    insec && /^  shards:/ { if (match($0, key ": *[0-9]+")) { s = substr($0, RSTART, RLENGTH); sub(/.*: */, "", s); print s; exit } }
  ' "$CFG"
}

gpu_array() {
  local name="$1" arr="$2" env="$3"; shift 3
  sbatch --parsable --job-name "$name" --partition "$PARTITION" --gres "$GPU_GRES" --array "$arr" \
    --cpus-per-task "$CPUS_PER_TASK" --mem "$MEM" --time "$TIME_GPU" $(qos) \
    --output "logs/%x_%A_%a.out" slurm/gpu_job.sbatch "$env" "$@"
}

cpu_array() {  # cpu_array <job-name> <ntasks>
  local name="$1" n="$2"; shift 2
  [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required for rendering"; exit 1; }
  sbatch --parsable --job-name "$name" --partition "$CPU_PARTITION" --array "0-$((n - 1))" \
    --cpus-per-task "$RENDER_CPUS" --mem "$RENDER_MEM" --time "$TIME_RENDER" $(qos) \
    --output "logs/%x_%A_%a.out" slurm/render_array.sbatch "$n" "$@"
}

script_gpu_array() {  # script_gpu_array <job-name> <array spec> <env> <script> <script args...>
  local name="$1" arr="$2" env="$3"; shift 3
  sbatch --parsable --job-name "$name" --partition "$PARTITION" --gres "$GPU_GRES" --array "$arr" \
    --cpus-per-task "$CPUS_PER_TASK" --mem "$MEM" --time "$TIME_GPU" $(qos) \
    --output "logs/%x_%A_%a.out" slurm/script_gpu_job.sbatch "$env" "$@"
}

envof() { [ "$1" = SC ] && echo sc || echo compress; }

case "$step" in
  setup)    bash scripts/setup_envs.sh ;;
  download) ( export HF_HUB_OFFLINE=0; act gen; ix download ) ;;
  warmup)   ( export HF_HUB_OFFLINE=0; act render; ix warmup-render )
            ( export HF_HUB_OFFLINE=0; act compress; ix warmup-compress ) ;;
  test)     ( act stats; ix test ) ;;
  items)    ( act gen; ix items ) ;;
  record_plan) ( act stats; ix record_plan ) ;;   # once only: plan_record_main.md is fixed and never re-written
  render)   ( act stats; ix render-jobs )
            n=$(grep -E '^\s+array_tasks:' "$CFG" | awk '{print $2}')
            j=$(cpu_array ix_rendering_audit_render "$n")
            echo "submitted rendering array $j ($n tasks); when all finish: ./run_main.sh render-collect" ;;
  render-collect) ( act stats; ix render-collect ) ;;
  audit-export|audit-import)
            [ -n "$SHEET" ] || { echo "--sheet rendering_audit_audit or rendering_audit_relabel is required"; exit 1; }
            ( act stats; ix "$step" --sheet "$SHEET" ) ;;
  audit-report) ( act stats; ix audit-report ) ;;
  compress) ( act stats; ix compress-jobs )
            for c in L1 L2 SC; do
              n=$(shards compress $c)
              j=$(gpu_array "ix_retention_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n")
              echo "submitted $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh compress-collect" ;;
  compress-shard) c="${ARGS[0]:?compressor}"; i="${ARGS[1]:?shard index}"; n=$(shards compress "$c")
            j=$(gpu_array "ix_retention_$c" "$i" "$(envof "$c")" compress --compressor "$c" --nshards "$n")
            echo "submitted $c shard $i: job $j" ;;
  compress-collect) ( act stats; ix compress-collect ) ;;
  analyze-retention) ( act stats; ix random-control; ix analyze-retention ) ;;
  mech)     for s in L1 L2 SC; do
              n=$(shards mechanism $s)
              j=$(gpu_array "ix_mechanism_$s" "0-$((n - 1))" "$(envof $s)" mech-score --scorer $s --nshards "$n")
              echo "submitted scorer $s: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh mech-analyze" ;;
  mech-shard) s="${ARGS[0]:?scorer}"; i="${ARGS[1]:?shard index}"; n=$(shards mechanism "$s")
            j=$(gpu_array "ix_mechanism_$s" "$i" "$(envof "$s")" mech-score --scorer "$s" --nshards "$n")
            echo "submitted scorer $s shard $i: job $j" ;;
  mech-analyze) ( act gen; ix mech-meetingbank ) && ( act stats; ix mech-analyze ) ;;
  rendered_vs_natural-render) ( act stats; ix rendered_vs_natural-render-jobs )
            n=$(grep -E '^\s+array_tasks:' "$CFG" | awk '{print $2}')
            j=$(cpu_array ix_rendered_vs_natural_render "$n" --experiment rendered_vs_natural)
            echo "submitted rendered_vs_natural rendering array $j ($n tasks); when all finish: ./run_main.sh rendered_vs_natural-render-collect" ;;
  rendered_vs_natural-render-collect) ( act stats; ix rendered_vs_natural-render-collect ) ;;
  rendered_vs_natural-compress) ( act stats; ix rendered_vs_natural-compress-jobs )
            for c in L1 L2 SC; do
              n=$(shards rendered_vs_natural $c)
              j=$(gpu_array "ix_rendered_vs_natural_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment rendered_vs_natural)
              echo "submitted rendered_vs_natural $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh rendered_vs_natural-compress-collect" ;;
  rendered_vs_natural-compress-collect) ( act stats; ix rendered_vs_natural-compress-collect ) ;;
  rendered_vs_natural-analyze) ( act stats; ix rendered_vs_natural-analyze ) ;;
  download-gen) ( export HF_HUB_OFFLINE=0; act gen; ix download-gen ) ;;
  setup-check) ( export HF_HUB_OFFLINE=0; act gen; ix setup-items )
            j=$(gpu_array ix_SETUP_L1 0 compress compress --compressor L1 --nshards 1 --experiment SETUP)
            echo "submitted setup-check L1 compression: job $j; when done: ./run_main.sh setup-collect, then ./run_main.sh setup-gen" ;;
  setup-collect) ( act stats; ix setup-collect ) ;;
  setup-gen) models="${ARGS[*]:-mistral7b gemma9b llama8b_fp8 llama70b_fp8}"
            for m in $models; do
              j=$(gpu_array "ix_SETUP_$m" 0 gen setup-generate --model "$m")
              echo "submitted setup check $m: job $j"
            done
            echo "when all finish: ./run_main.sh setup-report" ;;
  setup-report) ( act stats; ix setup-report ) ;;
  protection-check) ( act stats; ix protection-check-jobs )
            for c in L1 L2 SC; do
              j=$(gpu_array "ix_protection_check_$c" 0 "$(envof $c)" compress --compressor $c --nshards 1 --experiment protection_check)
              echo "submitted protection trial $c: job $j"
            done
            echo "when all finish: ./run_main.sh protection-check-report" ;;
  protection-check-report) ( act stats; ix protection-check-report ) ;;
  passage_only-prompts) ( act stats; ix passage_only-prompts ) ;;
  record-plan-gen) ( act stats; ix record-plan-gen ${ARGS[@]+"${ARGS[@]}"} ) ;;
  record-plan-protection) ( act stats; ix record-plan-protection ${ARGS[@]+"${ARGS[@]}"} ) ;;
  amendment-gen) ( act stats; ix amendment-gen --decision "${ARGS[*]:?the change log entry, in words}" ) ;;
  l1-tail)  j=$(gpu_array ix_window_tail 0 compress l1-tail)
            echo "submitted the L1 window analysis: job $j; report in runs/window_tail/report/window_tail_report.md" ;;
  gen)      exp="${ARGS[0]:?experiment passage_only, question_aware, protection or scale_precision}"
            models="${ARGS[*]:1}"
            [ -n "$models" ] || { [ "$exp" = scale_precision ] && models="llama8b_fp8 llama70b_fp8" || models="llama8b qwen14b mistral7b gemma9b"; }
            for m in $models; do
              n=$( (act stats; ix nshards --experiment "$exp" --model "$m") 2>/dev/null | tail -1)
              j=$(gpu_array "ix_${exp}_$m" "0-$((n - 1))" gen generate --experiment "$exp" --model "$m" --nshards "$n")
              echo "submitted $exp $m: array $j ($n shards)"
            done ;;
  gen-shard) exp="${ARGS[0]:?experiment}"; m="${ARGS[1]:?model}"; i="${ARGS[2]:?shard index}"
            n=$( (act stats; ix nshards --experiment "$exp" --model "$m") 2>/dev/null | tail -1)
            j=$(gpu_array "ix_${exp}_$m" "$i" gen generate --experiment "$exp" --model "$m" --nshards "$n")
            echo "submitted $exp $m shard $i: job $j" ;;
  question_aware)       ( act stats; ix question_aware-jobs )
            n=$( (act stats; ix nshards --experiment question_aware --compressor LL) 2>/dev/null | tail -1)
            j=$(gpu_array ix_question_aware_LL "0-$((n - 1))" compress compress --compressor LL --nshards "$n" --experiment question_aware)
            echo "submitted question_aware LL: array $j ($n shards); when done: ./run_main.sh question_aware-collect, then ./run_main.sh gen question_aware" ;;
  question_aware-shard) i="${ARGS[0]:?shard index}"   # re-run one question_aware LL shard (for example after a node failure)
            n=$( (act stats; ix nshards --experiment question_aware --compressor LL) 2>/dev/null | tail -1)
            j=$(gpu_array ix_question_aware_LL "$i" compress compress --compressor LL --nshards "$n" --experiment question_aware)
            echo "submitted question_aware LL shard $i: job $j" ;;
  question_aware-collect) ( act stats; ix question_aware-collect ) ;;
  protection)       ( act stats; ix protection-jobs )
            for c in L1 L2 SC; do
              n=$( (act stats; ix nshards --experiment protection --compressor $c) 2>/dev/null | tail -1)
              j=$(gpu_array "ix_protection_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment protection)
              echo "submitted protection $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh protection-collect, then ./run_main.sh gen protection" ;;
  protection-collect) ( act stats; ix protection-collect ) ;;
  amendment-protection) ( act stats; ix amendment-protection --decision "${ARGS[*]:?the change log entry, in words}" ) ;;
  redial-items) ( export HF_HUB_OFFLINE=0; act gen; ix redial-items ) ;;
  redial|random_protection)   E=$( [ "$step" = redial ] && echo redial || echo random_protection )
            ( act stats; ix "$step-jobs" )
            for c in L1 L2 SC; do
              n=$( (act stats; ix nshards --experiment "$E" --compressor $c) 2>/dev/null | tail -1)
              j=$(gpu_array "ix_${E}_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment "$E")
              echo "submitted $E $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh $step-collect, then ./run_main.sh gen $E" ;;
  redial-shard|random_protection-shard) E=$( [ "$step" = redial-shard ] && echo redial || echo random_protection )
            c="${ARGS[0]:?compressor}"; i="${ARGS[1]:?shard index}"
            n=$( (act stats; ix nshards --experiment "$E" --compressor "$c") 2>/dev/null | tail -1)
            j=$(gpu_array "ix_${E}_$c" "$i" "$(envof "$c")" compress --compressor "$c" --nshards "$n" --experiment "$E")
            echo "submitted $E $c shard $i: job $j" ;;
  redial-collect|random_protection-collect) ( act stats; ix "$step" ) ;;
  analyze-passage_only|analyze-question_aware|analyze-protection|analyze-scale_precision|analyze-redial|analyze-random_protection) ( act stats; ix "$step" ) ;;
  status)   ( act stats; ix status ) ;;
  indian_english-render) ( act stats; ix indian_english-render-jobs )
            n=$(awk '/^indian_english:/{f=1} f && /^  render_tasks:/{print $2; exit}' "$CFG")
            j=$(cpu_array ix_indian_english_render "$n" --experiment indian_english)
            echo "submitted indian_english rendering array $j ($n tasks); when all finish: ./run_main.sh indian_english-render-collect" ;;
  indian_english-render-gpu) ( act stats; ix indian_english-render-jobs )
            n=$(awk '/^indian_english:/{f=1} f && /^  render_tasks:/{print $2; exit}' "$CFG")
            g=(--gres "$GPU_GRES"); [ "${ARGS[0]:-}" = nogpu ] && g=()
            j=$(sbatch --parsable --job-name ix_indian_english_render_gpu --partition "$PARTITION" ${g[@]+"${g[@]}"} --cpus-per-task 32 \
                  --mem 128G --time 04:00:00 $(qos) --output "logs/%x_%j.out" slurm/render_multi.sbatch "$n" 16 --experiment indian_english)
            echo "submitted indian_english rendering as one job $j on $PARTITION ($n tasks, 16 at a time); when done: ./run_main.sh indian_english-render-collect" ;;
  indian_english-render-collect|indian_english-compress-collect|analyze-indian_english) ( act stats; ix "$step" ) ;;
  indian_english)       ( act stats; ix indian_english-compress-jobs )
            for c in L1 L2 SC; do
              n=$( (act stats; ix nshards --experiment indian_english --compressor $c) 2>/dev/null | tail -1)
              j=$(gpu_array "ix_indian_english_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment indian_english)
              echo "submitted indian_english $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh indian_english-compress-collect, then ./run_main.sh analyze-indian_english" ;;
  indian_english-shard) c="${ARGS[0]:?compressor}"; i="${ARGS[1]:?shard index}"
            n=$( (act stats; ix nshards --experiment indian_english --compressor "$c") 2>/dev/null | tail -1)
            j=$(gpu_array "ix_indian_english_$c" "$i" "$(envof "$c")" compress --compressor "$c" --nshards "$n" --experiment indian_english)
            echo "submitted indian_english $c shard $i: job $j" ;;
  rendered_vs_natural_m)      rendered_vs_natural_M=scripts/exploratory/rendered_vs_natural_mechanism.py
            for s in L1 L2 SC; do
              n=$(case $s in L1) echo 4 ;; L2) echo 1 ;; SC) echo 4 ;; esac)
              j=$(script_gpu_array "ix_X5E5a_$s" "0-$((n - 1))" "$(envof $s)" "$rendered_vs_natural_M" score --scorer $s --nshards "$n")
              echo "submitted rendered_vs_natural_scorer_analysis $s: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh rendered_vs_natural_m-analyze" ;;
  rendered_vs_natural_m-shard) s="${ARGS[0]:?scorer}"; i="${ARGS[1]:?shard index}"
            n=$(case $s in L1) echo 4 ;; L2) echo 1 ;; SC) echo 4 ;; esac)
            j=$(script_gpu_array "ix_X5E5a_$s" "$i" "$(envof "$s")" scripts/exploratory/rendered_vs_natural_mechanism.py score --scorer "$s" --nshards "$n")
            echo "submitted rendered_vs_natural_scorer_analysis $s shard $i: job $j" ;;
  rendered_vs_natural_m-analyze) ( act stats; python scripts/exploratory/rendered_vs_natural_mechanism.py analyze ) ;;
  saved-output-checks)    ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python scripts/exploratory/saved_output_checks.py cpu ) ;;
  saved-output-checks-slurm) [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required"; exit 1; }
            m="${MODULES_stats:-${MODULES:-}}"
            j=$(sbatch --parsable --job-name ix_saved_output_checks --partition "$CPU_PARTITION" --cpus-per-task 1 --mem 8G --time 01:00:00 $(qos) \
                  --output "logs/%x_%j.out" --wrap "cd '$HERE' && source cluster.env && ${m:+module load $m &&} source '$ENV_ROOT/env-stats/bin/activate' && export DIALECT_COMPRESSION_CONFIG=configs/main.yaml && python scripts/exploratory/saved_output_checks.py cpu")
            echo "submitted alternative_scoring-initial_correctness and broken_word_check as CPU job $j; when done: ./run_main.sh check-llmlingua_settings (if not yet), then ./run_main.sh saved-output-checks-report" ;;
  check-llmlingua_settings)   j=$(script_gpu_array ix_saved_output_checks_llmlingua_settings 0 compress scripts/exploratory/saved_output_checks.py llmlingua_settings)
            echo "submitted llmlingua_settings: job $j; when done: ./run_main.sh saved-output-checks-report" ;;
  saved-output-checks-report) ( act stats; python scripts/exploratory/saved_output_checks.py report ) ;;
  check-partial_words)   ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python scripts/exploratory/saved_output_checks.py partial_words ) ;;
  length-matched-controls-prepare) ( act stats; python scripts/exploratory/length_matched_controls.py prepare ) ;;
  length-matched-controls-gen) if [ "${ARGS[0]:-}" = squad ] || [ "${ARGS[0]:-}" = redial ]; then sets="${ARGS[0]}"; models="${ARGS[*]:1}"
            else sets="squad redial"; models="${ARGS[*]:-}"; fi
            [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
            for set in $sets; do
              for m in $models; do
                n=$( (act stats; python scripts/exploratory/length_matched_controls.py nshards "$set" "$m") 2>/dev/null | tail -1)
                j=$(script_gpu_array "ix_length_matched_controls_${set}_$m" "0-$((n - 1))" gen scripts/exploratory/length_matched_controls.py generate "$set" "$m" "$n")
                echo "submitted own_length_random $set $m: array $j ($n shards)"
              done
            done
            echo "when all finish: ./run_main.sh length-matched-controls-analyze" ;;
  length-matched-controls-gen-shard) set="${ARGS[0]:?set squad or redial}"; m="${ARGS[1]:?model}"; i="${ARGS[2]:?shard index}"
            n=$( (act stats; python scripts/exploratory/length_matched_controls.py nshards "$set" "$m") 2>/dev/null | tail -1)
            j=$(script_gpu_array "ix_length_matched_controls_${set}_$m" "$i" gen scripts/exploratory/length_matched_controls.py generate "$set" "$m" "$n")
            echo "submitted own_length_random $set $m shard $i: job $j" ;;
  length-matched-controls-analyze) ( act stats; python scripts/exploratory/length_matched_controls.py analyze ) ;;
  further-analyses)    ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/further_analyses.py speed; nice -n 10 python scripts/exploratory/further_analyses.py cpu ) ;;
  further-analyses-prepare|further-analyses-analyze) w="${ARGS[0]:?other_rates or word_choice}"; c=""; [ "$w" = other_rates ] || c="${ARGS[1]:-SC}"
            ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/further_analyses.py "${step#further-analyses-}" "$w" $c ) ;;
  further-analyses-gen) set="${ARGS[0]:?set, e.g. word_choice_SC}"; models="${ARGS[*]:1}"; [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
            [ -f "runs/further_analyses/prompts_$set.jsonl" ] || { echo "runs/further_analyses/prompts_$set.jsonl not found: run further-analyses-prepare first"; exit 1; }
            for m in $models; do
              n=$( (act stats; python scripts/exploratory/further_analyses.py nshards "$set" "$m") 2>/dev/null | tail -1)
              j=$(script_gpu_array "ix_further_analyses_${set}_$m" "0-$((n - 1))" gen scripts/exploratory/further_analyses.py generate "$set" "$m" "$n")
              echo "submitted $set $m: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh further-analyses-analyze (other_rates needs both rates)" ;;
  further-analyses-gen-shard) set="${ARGS[0]:?set}"; m="${ARGS[1]:?model}"; i="${ARGS[2]:?shard index}"
            n=$( (act stats; python scripts/exploratory/further_analyses.py nshards "$set" "$m") 2>/dev/null | tail -1)
            j=$(script_gpu_array "ix_further_analyses_${set}_$m" "$i" gen scripts/exploratory/further_analyses.py generate "$set" "$m" "$n")
            echo "submitted $set $m shard $i: job $j" ;;
  further-analyses-speed) ( act stats; python scripts/exploratory/further_analyses.py speed ) ;;
  check-redial_reasoning-prepare|check-redial_reasoning-analyze|check-longllmlingua_aae-collect|check-longllmlingua_aae-analyze) w="${step#check-}"
            ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/further_analyses_redial_longllmlingua.py "${w#*-}" "${w%%-*}" ) ;;
  check-longllmlingua_aae-compress) ( act stats; python scripts/exploratory/further_analyses_redial_longllmlingua.py jobs longllmlingua_aae )
            n=$( (act stats; python scripts/exploratory/further_analyses_redial_longllmlingua.py nshards compress LL) 2>/dev/null | tail -1)
            j=$(script_gpu_array ix_further_analyses_longllmlingua_aae_LL "0-$((n - 1))" compress scripts/exploratory/further_analyses_redial_longllmlingua.py compress longllmlingua_aae "$n")
            echo "submitted longllmlingua_aae LongLLMLingua: array $j ($n shards); when done: ./run_main.sh check-longllmlingua_aae-collect" ;;
  check-redial_reasoning-gen|check-longllmlingua_aae-gen) set="${step#check-}"; set="${set%-gen}"; models="${ARGS[*]:-}"; [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
            [ -f "runs/further_analyses/prompts_$set.jsonl" ] || { echo "runs/further_analyses/prompts_$set.jsonl not found: prepare it first"; exit 1; }
            for m in $models; do
              n=$( (act stats; python scripts/exploratory/further_analyses_redial_longllmlingua.py nshards "$set" "$m") 2>/dev/null | tail -1)
              j=$(script_gpu_array "ix_further_analyses_${set}_$m" "0-$((n - 1))" gen scripts/exploratory/further_analyses_redial_longllmlingua.py generate "$set" "$m" "$n")
              echo "submitted $set $m: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh check-$set-analyze" ;;
  check-redial_longllmlingua-shard) set="${ARGS[0]:?redial_reasoning or longllmlingua_aae}"; m="${ARGS[1]:?model or LL}"; i="${ARGS[2]:?shard index}"
            if [ "$m" = LL ]; then
              n=$( (act stats; python scripts/exploratory/further_analyses_redial_longllmlingua.py nshards compress LL) 2>/dev/null | tail -1)
              j=$(script_gpu_array ix_further_analyses_longllmlingua_aae_LL "$i" compress scripts/exploratory/further_analyses_redial_longllmlingua.py compress longllmlingua_aae "$n")
            else
              n=$( (act stats; python scripts/exploratory/further_analyses_redial_longllmlingua.py nshards "$set" "$m") 2>/dev/null | tail -1)
              j=$(script_gpu_array "ix_further_analyses_${set}_$m" "$i" gen scripts/exploratory/further_analyses_redial_longllmlingua.py generate "$set" "$m" "$n")
            fi
            echo "submitted $set $m shard $i: job $j" ;;
  heldout-check) ( act gen; python scripts/exploratory/further_analyses_redial_longllmlingua.py heldout-check ) ;;
  check-longllmlingua_broken)   ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/further_analyses_recomp_remedy.py longllmlingua_broken ) ;;
  check-recomp|check-remedy) w="${step#check-}"; sub="${ARGS[0]:?step, e.g. jobs}"; S=scripts/exploratory/further_analyses_recomp_remedy.py
            case "$w-$sub" in
              recomp-download) ( export HF_HUB_OFFLINE=0; act compress; python $S recomp-download ) ;;
              recomp-jobs) ( act compress; export OMP_NUM_THREADS=1; nice -n 10 python $S recomp-jobs ) ;;
              recomp-score) echo "submitted recomp scoring: job $(script_gpu_array ix_further_analyses_recomp_score 0 compress $S recomp-score)" ;;
              remedy-rewrite) echo "submitted remedy rewriting (qwen14b): job $(script_gpu_array ix_further_analyses_remedy_rewrite 0 gen $S remedy-rewrite)" ;;
              remedy-sc) echo "submitted remedy SC on the rewrites: job $(script_gpu_array ix_further_analyses_remedy_SC 0 sc $S remedy-sc)" ;;
              recomp-prepare|recomp-analyze|remedy-jobs|remedy-collect|remedy-prepare|remedy-analyze)
                ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$w-$sub" ) ;;
              recomp-gen|remedy-gen) sets=recomp; [ "$w" = recomp ] || sets="remedy remedy_rd"
                for set in $sets; do
                  [ -f "runs/further_analyses/prompts_$set.jsonl" ] || { echo "runs/further_analyses/prompts_$set.jsonl not found: run $step prepare first"; exit 1; }
                  for m in llama8b qwen14b mistral7b gemma9b; do
                    echo "submitted $set $m: job $(script_gpu_array "ix_further_analyses_${set}_$m" 0 gen $S generate "$set" "$m" 1)"
                  done
                done
                echo "when all finish: ./run_main.sh $step analyze" ;;
              *) echo "unknown step $step $sub"; exit 1 ;;
            esac ;;
  check-recomp_remedy-gen) set="${ARGS[0]:?set}"; m="${ARGS[1]:?model}"
            echo "submitted $set $m: job $(script_gpu_array "ix_further_analyses_${set}_$m" 0 gen scripts/exploratory/further_analyses_recomp_remedy.py generate "$set" "$m" 1)" ;;
  heldout)  sub="${ARGS[0]:?step, e.g. cost}"; S=scripts/heldout.py; N=64
            case "$sub" in
              items) ( act gen; python $S items ) ;;
              cost|render-collect|prepare|analyze) ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$sub" ) ;;
              render|render-gpu) [ -f runs/heldout/render/jobs.jsonl ] || { echo "run ./run_main.sh heldout items first"; exit 1; }
                if [ "$sub" = render ]; then
                  j=$(sbatch --parsable --job-name ix_heldout_render --partition "$CPU_PARTITION" --array "0-$((N - 1))" --cpus-per-task 1 --mem "$RENDER_MEM" \
                        --time "$TIME_RENDER" $(qos) --output "logs/%x_%A_%a.out" slurm/heldout_render.sbatch "$N" 1)
                else
                  j=$(sbatch --parsable --job-name ix_heldout_render --partition "$PARTITION" --gres "$GPU_GRES" --cpus-per-task 16 --mem 128G \
                        --time "$TIME_RENDER" $(qos) --output "logs/%x_%j.out" slurm/heldout_render.sbatch "$N" 16)
                fi
                echo "submitted held-out rendering: job $j; when done: ./run_main.sh heldout render-collect" ;;
              compress) echo "submitted held-out SC: job $(script_gpu_array ix_heldout_SC 0 sc $S compress)" ;;
              gen) models="${ARGS[*]:1}"; [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
                for m in $models; do echo "submitted held-out answers $m: job $(script_gpu_array "ix_heldout_$m" 0 gen $S generate "$m" 1)"; done
                echo "when all finish: ./run_main.sh heldout analyze" ;;
              *) echo "unknown step heldout $sub"; exit 1 ;;
            esac ;;
  heldout-rates) sub="${ARGS[0]:?step, e.g. jobs}"; S=scripts/heldout_rates.py
            stats() { ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$@" ); }
            case "$sub" in
              jobs|prepare|analyze|seventy-prepare|seventy-analyze) stats "$sub" ;;
              compress) for r in 0.75 0.33; do echo "submitted held-out SC at $r: job $(script_gpu_array "ix_HRATES_SC_$r" 0 sc $S compress $r)"; done
                echo "when both finish: ./run_main.sh heldout-rates prepare" ;;
              gen) [ -f runs/heldout_rates/prompts_all.jsonl ] || { echo "run ./run_main.sh heldout-rates prepare first"; exit 1; }
                models="${ARGS[*]:1}"; [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
                for m in $models; do echo "submitted held-out rates $m: job $(script_gpu_array "ix_HRATES_$m" 0 gen $S generate "$m" 1)"; done
                echo "when all finish: ./run_main.sh heldout-rates analyze" ;;
              seventy-gen) [ -f runs/heldout_rates/prompts_seventy.jsonl ] || { echo "run ./run_main.sh heldout-rates seventy-prepare first"; exit 1; }
                n=16; echo "submitted 70B held-out answers: array $(script_gpu_array ix_HRATES_llama70b_fp8 "0-$((n - 1))" gen $S seventy-generate $n) ($n shards)"
                echo "when all finish: ./run_main.sh heldout-rates seventy-analyze" ;;
              *) echo "unknown step heldout-rates $sub"; exit 1 ;;
            esac ;;
  sc-mech)  sub="${ARGS[0]:?step, e.g. cpu}"; S=scripts/exploratory/selective_context_mechanism.py
            case "$sub" in
              cpu|neutral-prepare|neutral-analyze) ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$sub" ) ;;
              neutral-check|neutral-compress) echo "submitted SC mechanism $sub: job $(script_gpu_array "ix_SCMECH_$sub" 0 sc $S "$sub")" ;;
              gen) [ -f runs/selective_context_mechanism/prompts_neutral.jsonl ] || { echo "run ./run_main.sh sc-mech neutral-prepare first"; exit 1; }
                models="${ARGS[*]:1}"; [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
                for m in $models; do echo "submitted SC mechanism answers $m: job $(script_gpu_array "ix_SCMECH_$m" 0 gen $S generate "$m" 1)"; done
                echo "when all finish: ./run_main.sh sc-mech neutral-analyze" ;;
              *) echo "unknown step sc-mech $sub"; exit 1 ;;
            esac ;;
  indian_english-ans)   sub="${ARGS[0]:?step, e.g. items}"; S=scripts/exploratory/indian_english_answers.py; N=32
            case "$sub" in
              items|render-collect|prepare|analyze) ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$sub" ) ;;
              render) [ -f runs/indian_english_answers/render/jobs.jsonl ] || { echo "run ./run_main.sh indian_english-ans items first"; exit 1; }
                [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required"; exit 1; }
                j=$(sbatch --parsable --job-name ix_indian_english_answers_render --partition "$CPU_PARTITION" --array "0-$((N - 1))" --cpus-per-task 1 --mem "$RENDER_MEM" \
                      --time "$TIME_RENDER" $(qos) --output "logs/%x_%A_%a.out" slurm/script_render_array.sbatch $S "$N")
                echo "submitted Indian English question rendering: array $j ($N tasks); when done: ./run_main.sh indian_english-ans render-collect" ;;
              gen) [ -f runs/indian_english_answers/prompts_all.jsonl ] || { echo "run ./run_main.sh indian_english-ans prepare first"; exit 1; }
                models="${ARGS[*]:1}"; [ -n "$models" ] || models="llama8b qwen14b mistral7b gemma9b"
                for m in $models; do echo "submitted Indian English answers $m: job $(script_gpu_array "ix_indian_english_answers_$m" 0 gen $S generate "$m" 1)"; done
                echo "when all finish: ./run_main.sh indian_english-ans analyze" ;;
              *) echo "unknown step indian_english-ans $sub"; exit 1 ;;
            esac ;;
  long_input-*)
            LI=scripts/long_input.py
            KD=(--kill-on-invalid-dep=no)   # a job whose dependency failed stays pending (DependencyNeverSatisfied) and never runs
            deps() { [ "$1" = - ] && return; echo "--dependency afterok:$1"; }
            li() {  # li <name> <env> <cpus> <time> <array spec or -> <dependencies a:b:... or -> <P> <long_input.py args...>: GPU job, prints the job id
              local name="$1" env="$2" cpus="$3" t="$4" arr="$5" dep="$6" P="$7"; shift 7
              local extra=(); [ "$arr" = - ] || extra+=(--array "$arr")
              sbatch --parsable --job-name "ix_LI_$name" --partition "$PARTITION" --gres "$GPU_GRES" --cpus-per-task "$cpus" --mem 64G --time "$t" $(qos) \
                ${extra[@]+"${extra[@]}"} $(deps "$dep") "${KD[@]}" --export "ALL,long_input_TRIAL=${long_input_TRIAL:-0}" --output "logs/%x_%A_%a.out" \
                slurm/long_input_job.sbatch "$env" "$P" "$@"
            }
            lc() {  # lc <name> <env> <time> <dependencies or -> <long_input.py args...>: CPU-only job on the CPU partition (4 CPUs, no GPU), prints the job id
              local name="$1" env="$2" t="$3" dep="$4"; shift 4
              [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required"; exit 1; }
              sbatch --parsable --job-name "ix_LI_$name" --partition "$CPU_PARTITION" --cpus-per-task 4 --mem 64G --time "$t" $(qos) \
                $(deps "$dep") "${KD[@]}" --export "ALL,long_input_TRIAL=${long_input_TRIAL:-0}" --output "logs/%x_%A_%a.out" slurm/long_input_job.sbatch "$env" 1 "$@"
            }
            lir() {  # lir <name> <time> <mem> <n> <t,t,...>: CPU-only rendering on the CPU partition, no GPU; one process per listed shard of the
                     # n-shard split, one CPU each
              local name="$1" t="$2" mem="$3" n="$4" list="$5" P
              [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required"; exit 1; }
              P=$(awk -F, '{print NF}' <<< "$list")
              sbatch --parsable --job-name "ix_LI_$name" --partition "$CPU_PARTITION" --cpus-per-task "$P" --mem "$mem" --time "$t" $(qos) \
                --export "ALL,long_input_TRIAL=${long_input_TRIAL:-0},LI_RENDER_SHARDS=$n" --output "logs/%x_%A_%a.out" \
                slurm/long_input_job.sbatch render "$P" render "$n" "$list"
            }
            jd() { local x out=(); for x in "$@"; do [ -n "$x" ] && [ "$x" != - ] && out+=("$x"); done; [ ${#out[@]} -gt 0 ] || { echo -; return; }; (IFS=:; echo "${out[*]}"); }
            login() { ( act "$1"; shift; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $LI "$@" ); }
            GEN=()
            gens() {  # gens <set> <dependencies> <models...>: one answer array per model; ids collected in GEN
              local set="$1" dep="$2" j; shift 2
              for m in "$@"; do n=1; [ "$set" = s3 ] && n=2
                j=$(li "gen_${set}_$m" gen 4 "$TIME_GPU" "0-$((n - 1))" "$dep" 1 generate "$set" "$m" "$n"); GEN+=("$j")
                echo "  answers $set $m: $j"; done
            }
            WAIT_FILE=logs/long_input_trial_wait.txt   # "<trial analyze job> <packcheck job>", written by long_input-trial
            case "$step" in
              long_input-download) ( export HF_HUB_OFFLINE=0; login gen download ) ;;
              long_input-measure)  login gen measure ;;
              long_input-prepare)  login gen prepare ;;
              long_input-trial)    # long_input-trial [resume]: resume keeps a finished trial rendering and starts at collect
                export long_input_TRIAL=1
                [ -f runs/long_input_TRIAL/items.json ] || login gen prepare
                if [ "${ARGS[0]:-}" = resume ]; then r=-; else r=$(lir trial_render 01:00:00 "${LI_RENDER_MEM:-128G}" 32 "$(seq -s, 0 31)"); fi
                c=$(lc trial_collect gen 00:30:00 "$r" render-collect)
                k=$(li trial_packcheck sc 4 01:00:00 - "$c" 8 packcheck SC@0.5)
                s=$(li trial_SC sc 4 00:30:00 - "$c" 8 compress SC@0.5 8)
                p=$(lc trial_prompts stats 00:20:00 "$s" prompts s1)
                g=$(li trial_gen gen 4 00:30:00 - "$p" 1 generate s1 llama8b)
                a=$(lc trial_analyze stats 00:20:00 "$g" analyze)
                echo "$a $k" > "$WAIT_FILE"
                echo "submitted the trial chain: render ${r/-/kept} -> collect $c (CPU) -> packed SC $s (GPU) and pack check $k (GPU)"
                echo "  -> prompts $p (CPU) -> llama8b $g (GPU) -> analyze $a (CPU); full-set GPU jobs will wait for $a and $k ($WAIT_FILE)" ;;
              long_input-render)   # the full-set rendering: several CPU jobs, each a group of shards of one fixed split (resumes per shard)
                [ -f runs/long_input/render/jobs.jsonl ] || { echo "runs/long_input/render/jobs.jsonl missing: run ./run_main.sh long_input-prepare first"; exit 1; }
                NS="${LI_RENDER_SHARDS:-32}"; PJ="${LI_RENDER_PER_JOB:-4}"; NJ="${LI_RENDER_JOBS:-$((NS / PJ))}"
                [ $((NJ * PJ)) -eq "$NS" ] || { echo "LI_RENDER_JOBS x LI_RENDER_PER_JOB must equal LI_RENDER_SHARDS ($NJ x $PJ != $NS)"; exit 1; }
                ids=()
                for g in $(seq 0 $((NJ - 1))); do
                  list=$(seq -s, $((g * PJ)) $((g * PJ + PJ - 1)))
                  j=$(lir "render_g$g" "${LI_RENDER_TIME:-48:00:00}" "${LI_RENDER_MEM:-32G}" "$NS" "$list"); ids+=("$j")
                  echo "  render job $j: shards $list of $NS (${LI_RENDER_MEM:-32G}, ${LI_RENDER_TIME:-48:00:00})"
                done
                echo "submitted $NJ render jobs; next: ./run_main.sh long_input-queue ${ids[*]}" ;;
              long_input-queue)    # long_input-queue <render job ids... | done>: every full-set job, chained by dependencies
                [ -f runs/long_input/items.json ] || { echo "run ./run_main.sh long_input-prepare first"; exit 1; }
                [ ${#ARGS[@]} -gt 0 ] || { echo "give the render job ids (./run_main.sh long_input-render prints them), or done"; exit 1; }
                if [ "${ARGS[0]}" = done ]; then R=-; else
                  for x in "${ARGS[@]}"; do [[ "$x" =~ ^[0-9]+$ ]] || { echo "not a job id: $x"; exit 1; }; done
                  R=$(jd "${ARGS[@]}"); fi
                [ -s "$WAIT_FILE" ] || { echo "$WAIT_FILE missing: submit ./run_main.sh long_input-trial first"; exit 1; }
                read -r GA GK _ < "$WAIT_FILE"; [ -n "${GA:-}" ] && [ -n "${GK:-}" ] || { echo "$WAIT_FILE is malformed"; exit 1; }
                SG=$(sacct -X -n -P -o JobID,State -j "$GA,$GK" 2>/dev/null || true)
                if [ "$(grep -c '|COMPLETED$' <<< "$SG")" -eq 2 ]; then G=-; echo "trial analyze $GA and pack check $GK: both COMPLETED (sacct), so no dependency on them"
                else echo "trial analyze $GA / pack check $GK are not both COMPLETED in sacct:"; echo "$SG"; echo "stopped; nothing submitted"; exit 1; fi
                c=$(lc collect gen 01:00:00 "$R" render-collect)
                echo "collect $c (CPU, after render ${R/-/done}; stops unless every text is present exactly once)"
                s05=$(li SC0.5 sc 4 "$TIME_GPU" - "$(jd "$c" "$G")" 8 compress SC@0.5 8)
                s075=$(li SC0.75 sc 4 "$TIME_GPU" - "$(jd "$c" "$G")" 8 compress SC@0.75 8)
                s033=$(li SC0.33 sc 4 "$TIME_GPU" - "$(jd "$c" "$G")" 8 compress SC@0.33 8)
                l1=$(li L1 compress 4 "$TIME_GPU" 0-23 "$(jd "$c" "$G")" 1 compress L1 24)
                l2=$(li L2 compress 4 "$TIME_GPU" 0-9 "$(jd "$c" "$G")" 1 compress L2 10)
                ll=$(li LL compress 4 "$TIME_GPU" 0-7 "$(jd "$c" "$G")" 1 compress LL 8)
                re=$(li RE compress 4 "$TIME_GPU" - "$(jd "$c" "$G")" 1 compress RE)
                echo "  SC packed (8 processes, 1 GPU each): 0.50 $s05, 0.75 $s075, 0.33 $s033; L1 $l1 (24), L2 $l2 (10), LL $ll (8), RECOMP scores $re"
                p1=$(lc prompts_s1 stats 02:00:00 "$s05" prompts s1)
                p2=$(lc prompts_s2 stats 02:00:00 "$s075:$s033" prompts s2)
                p3=$(lc prompts_s3 stats 02:00:00 "$l1:$l2:$ll:$re" prompts s3)
                echo "  prompts (CPU): s1 $p1, s2 $p2, s3 $p3"
                gens s1 "$(jd "$p1" "$G")" llama8b qwen14b mistral7b gemma9b; gens s2 "$(jd "$p2" "$G")" llama8b qwen14b mistral7b gemma9b; gens s3 "$(jd "$p3" "$G")" llama8b qwen14b mistral7b gemma9b
                a=$(lc analyze stats 12:00:00 "$(IFS=:; echo "${GEN[*]}")" analyze)
                echo "  analyze $a (CPU, after all answers)" ;;
              long_input-runtimes) # the longest runtime per job name so far, and that runtime x 1.5 (for tightening time limits)
                grep -H "^runtime_seconds=" logs/ix_LI_*.out 2>/dev/null | sed -E 's#^logs/(ix_LI_.*)_[0-9]+_[0-9]+\.out:runtime_seconds=#\1 #' | sort | \
                  awk '{ if ($2 > mx[$1]) mx[$1] = $2; n[$1]++ } END { for (k in mx) { m = int((mx[k] * 3 + 1) / 2);
                    printf "%-26s jobs %3d  longest %6d s  indian_english.5 = %02d:%02d:%02d\n", k, n[k], mx[k], m / 3600, (m % 3600) / 60, m % 60 } }' | sort ;;
              long_input-analyze) login stats analyze ;;
              *) echo "unknown step $step"; exit 1 ;;
            esac ;;
  redial-rendered-*)
            RR=scripts/redial_rendered.py
            KD=(--kill-on-invalid-dep=no)   # a job whose dependency failed stays pending (DependencyNeverSatisfied) and never runs
            deps() { [ "$1" = - ] && return; echo "--dependency afterok:$1"; }
            jd() { local x out=(); for x in "$@"; do [ -n "$x" ] && [ "$x" != - ] && out+=("$x"); done; [ ${#out[@]} -gt 0 ] || { echo -; return; }; (IFS=:; echo "${out[*]}"); }
            [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required"; exit 1; }
            EXPV="ALL,redial_rendered_TRIAL=${redial_rendered_TRIAL:-0}"
            rg() {  # rg <name> <env> <time> <dependencies or -> <args...>: GPU job (1 GPU, 4 CPUs), prints the job id
              local name="$1" env="$2" t="$3" dep="$4"; shift 4
              sbatch --parsable --job-name "ix_RR_$name" --partition "$PARTITION" --gres "$GPU_GRES" --cpus-per-task 4 --mem 64G --time "$t" $(qos) \
                $(deps "$dep") "${KD[@]}" --export "$EXPV" --output "logs/%x_%j.out" slurm/redial_rendered_job.sbatch "$env" 1 "$@"
            }
            rc() {  # rc <name> <env> <time> <dependencies or -> <args...>: CPU-only job on the CPU partition (4 CPUs, no GPU), prints the job id
              local name="$1" env="$2" t="$3" dep="$4"; shift 4
              sbatch --parsable --job-name "ix_RR_$name" --partition "$CPU_PARTITION" --cpus-per-task 4 --mem 16G --time "$t" $(qos) \
                $(deps "$dep") "${KD[@]}" --export "$EXPV" --output "logs/%x_%j.out" slurm/redial_rendered_job.sbatch "$env" 1 "$@"
            }
            rr() {  # rr <name> <time> <P>: CPU-only rendering, P processes of the P-shard split, 8 GB each, no GPU, prints the job id
              local name="$1" t="$2" P="$3"
              sbatch --parsable --job-name "ix_RR_$name" --partition "$CPU_PARTITION" --cpus-per-task "$P" --mem "$((8 * P))G" --time "$t" $(qos) \
                --export "$EXPV" --output "logs/%x_%j.out" slurm/redial_rendered_job.sbatch render "$P" render "$P"
            }
            rlogin() { ( act "$1"; shift; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $RR "$@" ); }
            WAIT_FILE=logs/redial_rendered_trial_wait.txt   # "<trial analyze job>", written by redial-rendered-trial
            case "$step" in
              redial-rendered-trial)
                export redial_rendered_TRIAL=1; EXPV="ALL,redial_rendered_TRIAL=1"
                [ -f runs/redial_rendered_TRIAL/items.json ] || rlogin stats prepare
                r=$(rr trial_render 02:00:00 4)
                c=$(rc trial_collect stats 00:30:00 "$r" render-collect)
                s=$(rg trial_SC sc 01:00:00 "$c" compress 1)
                p=$(rc trial_prompts stats 00:30:00 "$s" prompts)
                g=$(rg trial_gen_llama8b gen 01:00:00 "$p" generate llama8b 1)
                a=$(rc trial_analyze stats 00:30:00 "$g" analyze)
                echo "$a" > "$WAIT_FILE"
                echo "submitted the trial chain: render $r (CPU, 4 processes) -> collect $c (CPU) -> SC $s (GPU) -> prompts $p (CPU)"
                echo "  -> llama8b $g (GPU) -> analyze $a (CPU); full-set GPU jobs will wait for $a ($WAIT_FILE)" ;;
              redial-rendered-queue)
                [ -s "$WAIT_FILE" ] || { echo "$WAIT_FILE missing: submit ./run_main.sh redial-rendered-trial first"; exit 1; }
                read -r GA _ < "$WAIT_FILE"; [[ "${GA:-}" =~ ^[0-9]+$ ]] || { echo "$WAIT_FILE is malformed"; exit 1; }
                SG=$(sacct -X -n -P -o State -j "$GA" 2>/dev/null | head -1 || true)
                case "$SG" in
                  COMPLETED) G=-; echo "trial analyze $GA: COMPLETED (sacct), so no dependency on it" ;;
                  PENDING|RUNNING|REQUEUED|CONFIGURING) G="$GA"; echo "trial analyze $GA: $SG; every full-set GPU job waits for it (afterok)" ;;
                  *) echo "trial analyze $GA is '$SG' in sacct; stopped, nothing submitted"; exit 1 ;;
                esac
                [ -f runs/redial_rendered/items.json ] || rlogin stats prepare
                P="${RR_RENDER_PROCS:-16}"
                r=$(rr render "$TIME_RENDER" "$P")
                c=$(rc collect stats 01:00:00 "$r" render-collect)
                s=$(rg SC sc "$TIME_GPU" "$(jd "$c" "$G")" compress 1)
                p=$(rc prompts stats 01:00:00 "$s" prompts)
                GEN=()
                for m in llama8b qwen14b mistral7b gemma9b; do GEN+=("$(rg "gen_$m" gen "$TIME_GPU" "$(jd "$p" "$G")" generate "$m" 1)"); done
                a=$(rc analyze stats 02:00:00 "$(jd "${GEN[@]}")" analyze)
                echo "submitted: render $r (CPU, $P processes, $((8 * P)) GB) -> collect $c (CPU) -> SC $s (GPU) -> prompts $p (CPU)"
                echo "  -> answers llama8b to gemma9b ${GEN[*]} (GPU) -> analyze $a (CPU, after every answer job)" ;;
              *) echo "unknown step $step"; exit 1 ;;
            esac ;;
  *) sed -n '2,113p' "$0"; exit 1 ;;
esac
