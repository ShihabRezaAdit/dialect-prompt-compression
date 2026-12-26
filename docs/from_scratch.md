# Running the study from scratch

Every step is `./run_main.sh <step>`; the full list of steps with their arguments is at the top of `run_main.sh`.
CPU steps run in the current shell. Rendering runs as a Slurm CPU array, and compression, compressor scoring and
answer generation run as one-GPU Slurm arrays, one task per shard; shard counts are in `configs/main.yaml`. Each
array step ends with a collect step that merges the shards. All GPU tasks of the study ran on one NVIDIA H200 each.
The last column gives the compute each step used in the study, from the Slurm job accounting in
`results/compute_usage.json`: GPU-hours are elapsed time times allocated GPUs (NVIDIA H200), and core-h are allocated
CPU core-hours, elapsed time times allocated cores, GPU jobs included. Steps run in the login-node shell were not
recorded. Totals are in [compute.md](compute.md).

## Before the first step

1. Accept the licences of the gated models `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it` on Hugging
   Face and set `HF_TOKEN` where the downloads run. The other models were not gated when this repository was
   prepared; check each model page.
2. REAL-AAE is downloaded from its authors' anonymous release; the URL and the SHA-256 of the file are in
   `configs/main.yaml` (`data`). It may be used for non-commercial academic research only. If the link is no longer
   available, obtain REAL-AAE from its authors; `download` stops if the file's SHA-256 differs.
3. `cp cluster.env.example cluster.env` and fill in the partitions, the GPU request and the cache folders.
4. Steps that compress or generate first check the code and settings against a plan record, written once by
   `record_plan`, `record-plan-gen` and `record-plan-protection` (steps 5, 13 and 16 below).

## Steps

| # | Steps | What they do | Hardware | Measured compute |
|---|---|---|---|---|
| 1 | `setup` | the five environments, pinned in `envs/lock/` | CPU, internet | login node, not recorded |
| 2 | `download`, `warmup` | SQuAD, REAL-AAE, MeetingBank-LLMCompressed and the compressor models at their pinned revisions; NLP caches | CPU, internet | login node, not recorded |
| 3 | `test`, `items` | unit tests; the study's item lists with fixed seeds | CPU | login node, not recorded |
| 4 | `audit-export`, `audit-import`, `audit-report` | human audit sheets and their checks (the sheets are not included) | CPU | login node, not recorded |
| 5 | `record_plan` | plan record of the main study | CPU | login node, not recorded |
| 6 | `render`, `render-collect` | SQuAD passages and questions rendered into AAE | CPU array | 71.9 core-h |
| 7 | `compress`, `compress-collect` | LLMLingua, LLMLingua-2 and Selective Context at three keep rates | GPU arrays | 2.00 GPU-h, 32.0 core-h |
| 8 | `analyze-retention` | random-deletion control, marker survival and its tests | CPU | login node, not recorded |
| 9 | `mech`, `mech-analyze` | compressor scores of markers and their counterparts | GPU arrays, CPU | 1.55 GPU-h, 24.9 core-h |
| 10 | `rendered_vs_natural-render`, `-render-collect`, `-compress`, `-compress-collect`, `-analyze` | rendered and natural AAE on the same tweets (exploratory) | CPU array, GPU arrays, CPU | 2.66 GPU-h, 120.4 core-h |
| 11 | `download-gen`, `setup-check`, `setup-gen`, `setup-report` | answer models; repeatability check of the answer models | CPU, internet; GPU | 0.97 GPU-h, 15.6 core-h |
| 12 | `passage_only-prompts` | answer prompts and the primary question set | CPU | login node, not recorded |
| 13 | `record-plan-gen` | plan record of answer generation | CPU | login node, not recorded |
| 14 | `gen passage_only`, `analyze-passage_only` | answers of the four models; flips, gap change, accuracy and their tests | GPU arrays, CPU | 5.60 GPU-h, 89.5 core-h |
| 15 | `question_aware`, `question_aware-collect`, `gen question_aware`, `analyze-question_aware` | question-aware compression with LongLLMLingua | GPU arrays, CPU | 2.05 GPU-h, 32.8 core-h |
| 16 | `protection-check`, `protection-check-report`, `record-plan-protection`, `protection`, `protection-collect`, `gen protection`, `analyze-protection`; `random_protection`, `analyze-random_protection` | marker protection and random-word protection (exploratory) | GPU arrays, CPU | 4.03 GPU-h, 64.5 core-h |
| 17 | `redial-items`, `redial`, `gen redial`, `analyze-redial` | ReDial pairs: marker survival and answers | CPU, internet; GPU arrays, CPU | 3.94 GPU-h, 63.1 core-h |
| 18 | `gen scale_precision`, `analyze-scale_precision`; `l1-tail` | model scale and precision; LLMLingua's window | GPU arrays, CPU | 4.10 GPU-h, 65.6 core-h |
| 19 | `heldout <cost|items|render|render-collect|compress|prepare|gen|analyze>` | held-out test (confirmatory) | CPU array, GPU arrays, CPU | 1.09 GPU-h, 174.2 core-h |
| 20 | `heldout-rates <jobs|compress|prepare|gen|analyze>`; `heldout-rates <seventy-prepare|seventy-gen|seventy-analyze>` | held-out test at keep rates 0.75 and 0.33 (confirmatory); the 70B model on the held-out passages (exploratory) | GPU arrays, CPU | 1.83 GPU-h, 29.3 core-h |
| 21 | `long_input-download`, `-measure`, `-prepare`, `-trial`, `-render`, `-queue`, `-analyze` | long-input test on HotpotQA | CPU array, GPU arrays, CPU | 6.21 GPU-h, 772.5 core-h |
| 22 | `saved-output-checks`, `length-matched-controls-*`, `further-analyses-*`, `check-*`, `sc-mech`, `indian_english*`, `rendered_vs_natural_m*`, `redial-rendered-*` | robustness and further analyses (exploratory) | CPU, GPU arrays | 10.82 GPU-h, 311.4 core-h |

The held-out, held-out-rates and long-input steps read their plan record from `plan_record/` (see
[compute.md](compute.md#plan-records)).

## Running without Slurm

An array step submits a job script in `slurm/` with `--array 0-<N-1>`; each task reads its shard index from
`SLURM_ARRAY_TASK_ID`. Without Slurm, run the same job script once per task index, one at a time, on a machine with
one GPU (or CPU only, for rendering), then the collect step. For example, LLMLingua compression (24 shards,
`compress: shards` in `configs/main.yaml`), task 0:

```bash
SLURM_ARRAY_TASK_ID=0 bash slurm/gpu_job.sbatch compress compress --compressor L1 --nshards 24
```

Repeat with `SLURM_ARRAY_TASK_ID=1` to `23`, do the same for `L2` and `SC` (environment `sc` instead of `compress`
for Selective Context), then run `./run_main.sh compress-collect`. Answer generation, task 0 of Llama-3.1-8B on the
main answer set:

```bash
SLURM_ARRAY_TASK_ID=0 bash slurm/gpu_job.sbatch gen generate --experiment passage_only --model llama8b --nshards <N>
```

where `<N>` is printed by `python -m dialect_compression nshards --experiment passage_only --model llama8b --config configs/main.yaml`
(in env-stats). Rendering, task 0 of 64 (`render: array_tasks`):

```bash
SLURM_ARRAY_TASK_ID=0 bash slurm/render_array.sbatch 64
```

The arguments of every other array step are in the `sbatch` line that `run_main.sh` uses for that step. The job
scripts read `cluster.env` for the environment folder and caches; the Slurm settings in it are not used this way.
