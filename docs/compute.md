# Compute

Measured from the Slurm job accounting of every job the study submitted (`results/compute_usage.json`). GPU-hours
are elapsed time times allocated GPUs; core-hours are allocated CPU core-hours, elapsed time times allocated CPU
cores, summed over all jobs, GPU jobs included. Steps run in the login-node shell (downloads, item lists, collect
and analysis steps run there) were not recorded and are not included.

| Quantity | Value | Unit | Source |
|---|---|---|---|
| GPU type | NVIDIA H200, one per GPU task | | job scripts in `slurm/` |
| Whole study, GPU | 46.9 | GPU-hours | `results/compute_usage.json` (`total`) |
| Whole study, CPU | 1,868 | allocated core-hours | `results/compute_usage.json` (`total`) |
| of which in CPU-only jobs (mostly rendering) | 1,117 | allocated core-hours | `results/compute_usage.json` (`total`) |
| Long-input test, GPU | 6.2 | GPU-hours | `results/compute_usage.json` (`long_input`) |
| Long-input test, rendering | 656 | allocated core-hours | `results/compute_usage.json` (`long_input`) |

Per-step figures are in the last column of [from_scratch.md](from_scratch.md#steps) and in
`results/compute_usage.json` (`steps`).

- Rendering runs as a CPU array; compression, compressor scoring and answer generation run as one-GPU arrays, one
  task per shard (`run_main.sh`, `slurm/`). Shard counts are in `configs/main.yaml`.
- Answer generation uses vLLM with greedy decoding; settings in `configs/main.yaml` (`generate`).
- The CPU checks of the [README](../README.md#cpu-checks-minutes-no-gpu) need no GPU and run in minutes.

## Plan records

Steps that compress or generate check that the code and settings are those recorded before the run. In a fresh
checkout, write the records first:

```bash
./run_main.sh record_plan                    # before rendering and compression
./run_main.sh record-plan-gen                # before answer generation
./run_main.sh record-plan-protection         # before the marker-protection runs
python scripts/heldout.py state              # the held-out test reads this output from plan_record/plan_record_heldout.md,
python scripts/heldout_rates.py state        #   inside a ```json block; the same for plan_record_heldout_rates.md
python scripts/long_input.py state           #   and plan_record_long_input.md,
python scripts/redial_rendered.py state      #   and plan_record_redial_rendered.md
```
