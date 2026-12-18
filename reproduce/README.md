# Reproduction without running the models

These scripts rebuild the paper's tables and figure data from the result files in `results/summary/`, without running
any model. They need Python 3 with PyYAML; compiling the figures also needs pdflatex with TikZ and pgfplots.

```bash
python reproduce/make_tables.py --check      # every generated table -> reproduce/output/tables/, compared with the paper
python reproduce/make_figures.py --check     # every number in the figures -> reproduce/output/figures/, compared with the paper
python reproduce/compile_figures.py          # optional: the filled figures as PDF files (SKIP_FIGURES=1 skips it;
                                             # each pdflatex run stops after COMPILE_TIMEOUT seconds, default 300)
```

`reproduce/expected/` holds the paper's own generated tables; `figures/tex/` holds the paper's figure sources. The
`--check` runs report how many tables and figure blocks are identical to the paper's.

`recompute_answers.py` recomputes the main answer results (answer changes, accuracy gap, accuracy) and the held-out
tests from the per-answer scores in `results/per_item/` with the study's analysis code, and compares them with
`results/summary/` (needs numpy, scipy and PyYAML):

```bash
python reproduce/recompute_answers.py        # PASS or FAIL per result file; exit 1 on any FAIL
```
