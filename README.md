<div align="center">

# Dialect Markers Under Prompt Compression: Marker Survival and Answer Changes in African American English

Code and results

Code, configuration and result files for an anonymous submission under review.

[Overview](#overview) · [Design](#study-design) · [Findings](#findings) · [Reproduce](#reproduce) ·
[Paper map](docs/paper_map.md) · [Data](#data-and-licences)

</div>

<p align="center">
  <img src="figures/fig1_motivation.png" width="430" alt="Constructed example: the same passage in Standardized American English and in African American English is compressed; the dialect marker survives in the AAE passage, yet the compressed AAE passage leads to a different answer.">
</p>
<p align="center"><sub>Constructed example. In AAE, <i>be</i> marks a habitual action, so both passages mean the same. Only the passage is compressed; struck-through words are removed. Keeping the dialect marker does not protect the answer.</sub></p>

## Overview

Prompt compressors delete the words they judge least useful before a language model reads the input. They are tested
mostly on standard English, so a compressor may decide differently which of a dialect speaker's words the model sees.
We ask whether compressors treat African American English (AAE) and Standardized American English (SAE) alike.

Research questions:

1. Do compressors keep AAE markers as often as the SAE words they replace?
2. Does compression change AAE answers more often than SAE answers, beyond the effect of shortening alone?
3. Do questions that lose more AAE markers lose more accuracy, and does keeping the markers protect the answers?

Marker survival does not ensure stable answers: for the compressors we study, keeping dialect markers is not the same
as keeping the answers of dialect speakers stable.

## Study design

<p align="center">
  <img src="figures/fig2_design.png" width="860" alt="Study design: each AAE text is paired with an SAE text that says the same thing; both go through the same compressor at the same keep rate and the same answer models; marker survival, answer flips and the accuracy gap are measured, with random deletion of the same length as the control.">
</p>

Every AAE text is paired with an SAE text that says the same thing, and both are compressed the same way and answered
by the same models, so the content stays fixed. Random deletion of the same length drops words without reading them;
the difference from it is what the compressor itself prefers.

- **AAE in three kinds:** SQuAD passages rendered into AAE with Multi-VALUE rules; natural AAE tweets with SAE
  translations (REAL-AAE); reasoning problems rewritten by AAE speakers (ReDial). Held-out SQuAD passages and
  HotpotQA questions with up to ten paragraphs, both rendered, test the answer results again.
- **Compressors:** LLMLingua, LLMLingua-2 and Selective Context (extractive), LongLLMLingua (question-aware) and RECOMP
  (sentence-level, on SQuAD and HotpotQA).
- **Answer models:** Llama-3.1-8B-Instruct, Qwen2.5-14B-Instruct, Mistral-7B-Instruct-v0.3 and Gemma-2-9B-it, with
  greedy decoding; Llama-3.1-70B-Instruct in FP8 in two exploratory comparisons.
- **Measures**, all paired differences, AAE minus SAE:
  - *survival difference*: share of AAE markers kept minus share of their SAE counterparts kept, in percentage points
    (pp); above zero means AAE markers are kept more often;
  - *flip difference*: share of AAE answers that change after compression minus the same share for SAE; a flip is a
    change of the normalised answer between the compressed and the uncompressed text in the same variety;
  - *gap change*: change of the SAE-minus-AAE accuracy gap (F1 points) caused by compression; above zero widens the gap.
- **Statistics:** 95% percentile intervals from a paired cluster bootstrap with 2,000 resamples; test families are
  Holm-corrected. Which tests were fixed in advance (confirmatory) and which are exploratory is listed in the
  [analysis plan](docs/analysis_plan.md).

## Findings

All numbers are read from `results/summary/` (keep rate 0.50 unless stated; 95% intervals in brackets).

| Question | Finding |
|---|---|
| Are AAE markers kept as often as their SAE counterparts? | **No, and the direction depends on the compressor.** On rendered SQuAD, Selective Context keeps AAE markers more often (+21.0 pp [+20.3, +21.7]), and so does LLMLingua (+11.5 pp [+10.7, +12.3]); LLMLingua-2 keeps them less often (−8.1 pp [−8.7, −7.5]). Random deletion is equivalent to no difference (−0.7 pp, 90% interval [−1.6, +0.1], inside ±3 pp). Confirmatory. |
| Does natural AAE behave like rendered AAE? | **Not always.** On 16,323 natural tweet pairs, Selective Context again keeps AAE markers more often (+10.7 pp), LLMLingua-2 slightly more often (+0.9 pp) and LLMLingua less often (−4.9 pp). On the same 14,980 tweets in both versions, LLMLingua-2 keeps natural markers more often (+1.1 pp) but rendered markers less often (−4.0 pp). The same-tweet comparison is exploratory. |
| Do AAE answers change more often after compression? | **Yes.** The flip difference is above zero in 12 of 12 model–compressor settings on rendered SQuAD (+1.3 to +8.7 pp), largest under Selective Context in every model (confirmatory). The accuracy gap, already 2.8 to 6.4 F1 points without compression, has no consistent direction: wider in 4 settings, narrower in 3. |
| Is this more than the effect of shortening? | **For Selective Context, yes.** On 1,972 held-out passages, it raises the AAE–SAE flip difference by +4.0 to +5.2 pp and the gap by +3.3 to +4.2 F1 points beyond random deletion of the same length, in all four models; all eight tests reject after Holm correction (confirmatory). |
| Does it hold on long inputs? | **Partly.** On 1,644 of 2,000 drawn HotpotQA questions, Selective Context exceeds random deletion of its own length in all four models, by +2.0 to +7.3 pp in flips and +1.4 to +4.1 F1 points in the gap. After Holm correction this is significant for flips in 2 of 4 models and for the gap in 1 of 4; all eight estimates are above zero. The test was added after the main experiments, with its plan fixed before it ran. |
| Does keeping the markers protect the answers? | **No.** When Selective Context chooses its words on the SAE passage and the same words are kept in the AAE passage (an oracle), the flip difference changes by −2.9 to −2.6 pp and the gap change by −3.8 to −2.7 F1 points on the held-out passages, so much of the gap widening comes from the words it picks (confirmatory). RECOMP keeps AAE markers as often as SAE ones (+0.1 pp [−0.2, +0.4]) yet changes AAE answers more often, by +4.0 to +6.4 pp (exploratory). Questions that lose more AAE markers do not lose detectably more accuracy (none of the three slopes excludes zero; confirmatory), and forcing a compressor to keep every AAE marker on the AAE side widens the gap more than keeping as many random words does (exploratory oracle). |

These results are for four open 7B to 14B answer models and AAE rendered by rule, written naturally or rewritten by
speakers; the renderings were not checked by AAE speakers. The paper states the scope of each result, and its
Limitations section the remaining qualifications.

## Reproduce

### CPU checks (minutes, no GPU)

Python 3.11 or newer; the versions below are those of `envs/lock/env-stats.lock.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.6 scipy==1.17.1 PyYAML==6.0.4 openpyxl==3.1.5
python tests/run_tests.py                   # 179 tests on synthetic data: "179 passed, 0 failed"
python reproduce/make_tables.py --check     # "identical to the paper: 42 of 42"
python reproduce/make_figures.py --check    # "identical to the paper: 28" (the data blocks of the 14 figure sources)
python reproduce/recompute_answers.py       # "3 of 3 PASS"
python reproduce/compile_figures.py         # optional, needs pdflatex; SKIP_FIGURES=1 skips it
```

The same checks run in GitHub Actions on every push (`.github/workflows/cpu-checks.yml`). The tests need a git
checkout, because one test reads the current commit.

- **Tables and figures.** The paper has 42 tables; 41 are generated from `results/summary/` and compared with the
  paper's versions, and one more generated table is in `docs/extended_tables.md`. Table 3 (licences and terms of use)
  is written by hand. All 14 figure sources in `figures/tex/` are filled from `results/summary/`; the paper prints 5
  of them, and the other 9 are kept here only. `docs/proofs.md` holds the proofs of the paper's Appendix B.
- **What is recomputed.** `recompute_answers.py` recomputes the main answer results (flips, accuracy gap, accuracy)
  and the held-out tests from the per-answer scores in `results/per_item/` with the study's own analysis code, and
  compares them with `results/summary/`. Everything else, including all marker-survival estimates, is results only:
  rebuilt from `results/summary/` but not recomputed here. The last column of the [paper map](docs/paper_map.md)
  says which applies to each table and figure.

### From scratch (GPUs)

1. **Access.** Accept the licences of the gated models `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it`
   on Hugging Face and set `HF_TOKEN`. REAL-AAE is downloaded from its authors' anonymous release (URL and SHA-256
   in `configs/main.yaml`) and may be used for non-commercial academic research only ([data](docs/data.md)).
2. **Environments and site settings.** `scripts/setup_envs.sh` creates the five environments with the pinned versions
   in `envs/lock/`; copy `cluster.env.example` to `cluster.env` and fill it in.
3. **Steps.** `./run_main.sh <step>` in the order of [docs/from_scratch.md](docs/from_scratch.md): download, item
   lists, rendering, compression, generation, analysis, then each additional study. Array steps run as Slurm arrays;
   without Slurm, each task can be run by hand, one at a time ([how](docs/from_scratch.md#running-without-slurm)).

All GPU jobs ran on single NVIDIA H200 GPUs. Measured from the Slurm job accounting, the study used 46.9 GPU-hours
and 1,868 allocated CPU core-hours (elapsed time times allocated GPUs or cores); units, sources and per-step figures
are in [docs/compute.md](docs/compute.md).

## Repository

| Path | Contents |
|---|---|
| `src/dialect_compression/` | the study package: data loading, rendering, compression, marker survival, answer generation, scoring, statistics |
| `scripts/` | held-out test, long-input test, audit agreement; `scripts/exploratory/` the robustness and further analyses |
| `configs/main.yaml` | every setting: datasets and revisions, samples, keep rates, models and revisions, decoding, statistics |
| `envs/` | the five Python environments with pinned versions (`envs/lock/`) |
| `run_main.sh`, `slurm/` | step driver and Slurm job scripts; site settings in `cluster.env` |
| `results/summary/` | the result files behind every number, table and figure of the paper (`SHA256SUMS`) |
| `results/per_item/` | per-answer scores of the main answer runs and the held-out test (no text; `manifest.json` with SHA-256) |
| `results/compute_usage.json` | measured GPU-hours and allocated CPU core-hours per step (Slurm job accounting) |
| `reproduce/` | table and figure rebuild, answer recomputation ([reproduce/README.md](reproduce/README.md)) |
| `figures/` | the paper's figures (PDF and 300 dpi PNG); `figures/tex/` their TikZ/pgfplots sources |
| `docs/` | [paper map](docs/paper_map.md), [analysis plan](docs/analysis_plan.md), [from scratch](docs/from_scratch.md), [compute](docs/compute.md), [data](docs/data.md), [annotation](docs/annotation.md) |
| `tests/` | unit tests on synthetic data |

## Data and licences

No dataset text, rendered text, model output text or annotation sheet is included. `./run_main.sh download` fetches
every source at the revision in `configs/main.yaml` ([docs/data.md](docs/data.md)). Terms of use of every dataset,
model and tool: [DATA_NOTICE.md](DATA_NOTICE.md).

## Citation

```bibtex
@misc{anonymous_prompt_compression_dialect,
  title        = {Dialect Markers Under Prompt Compression: Marker Survival and Answer Changes in African American English},
  author       = {Anonymous},
  howpublished = {Submitted to ACL Rolling Review (ARR), January 2027 cycle},
  note         = {Under review},
  year         = {2027}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Datasets, models and tools keep their own licences ([DATA_NOTICE.md](DATA_NOTICE.md)).
