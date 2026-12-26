# Analysis plan: tests and decision rules

This page restates the tests and decision rules as the paper states them (Section 3.6 and the table "Tests fixed
before the main experiments"). Everything not listed here is exploratory.

## Estimation

- Every estimate is a paired difference, AAE minus SAE, of the same text under the same compression and the same
  answer model.
- Intervals are 95% percentile intervals from a paired cluster bootstrap with 2,000 resamples. Clusters are SQuAD
  passages, tweet pairs and ReDial pairs; each resample keeps all texts, conditions and models of a cluster together.

## Tests fixed before the main experiments

Five families, each Holm-corrected at the 0.05 level.

| Family | Tests | Measure |
|---|---|---|
| 1 | LLMLingua, LLMLingua-2, Selective Context on rendered SQuAD at keep rate 0.50 (3 tests) | survival difference of AAE marker words and their SAE counterparts |
| 2 | the same three tests on natural tweets (replication) | survival difference |
| 3 | LongLLMLingua (1 test) | answer-survival difference under question-aware compression |
| 4 | three compressors in four answer models (24 tests) | flip difference and gap change |
| 5 | three compressors (3 tests) | marker-loss slope (do questions that lose more AAE markers lose more accuracy?) |

Decision rules:

- A test rejects when its Holm-adjusted p-value is below 0.05; the direction is the sign of the estimate.
- A test that does not reject is checked for equivalence with two one-sided tests on the 90% interval, with a margin
  of ±3 pp or ±3 F1 points, fixed in advance. The paper also reports the smallest margin at which each equivalence
  still holds.
- Length-matched random deletion is tested for equivalence of AAE and SAE survival within ±3 pp.

## Held-out test

Fixed after the main experiments and before any held-out passage was rendered; drawn from SQuAD training
paragraphs.

- Family A (8 tests): Selective Context against random deletion of its own length, flip difference and gap change
  in four models.
- Family B (8 tests): words chosen on the SAE passage against words chosen on the AAE passage, the same two measures
  in four models.
- Each family is Holm-corrected at the 0.05 level.
- A third family of 16 tests, fixed later, repeats family A at keep rates 0.75 and 0.33.

## Long-input test

One family of 8 tests on HotpotQA (distractor setting): Selective Context minus random deletion of its own length at
keep rate 0.50, flip difference and gap change in four models, Holm-corrected at the 0.05 level.

## Exploratory analyses

All other analyses are exploratory and outside every test family, including the same comparisons on the validation
passages, the robustness analyses (own-length random deletion, alternative scoring, word counting) and the further
analyses in the appendices of the paper.
