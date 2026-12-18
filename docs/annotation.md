# Human audit of the rendering

Two annotators labelled the same sample of SQuAD passage pairs (SAE and rendered AAE) for whether the rendering keeps
the content, whether the gold answer to one question can still be found, and fluency (none, minor or severe
problems). The protocol, the label definitions and the agreement are reported in the paper's appendix on data,
rendering and human audit.

| Step | Code |
|---|---|
| draw the audit sample (part of the item lists) | `./run_main.sh items` (`src/dialect_compression/study.py`) |
| write the annotation sheets and read them back with checks that stop on any unknown or missing label | `./run_main.sh audit-export`, `./run_main.sh audit-import` (`src/dialect_compression/audit.py`) |
| shares with Wilson intervals | `./run_main.sh audit-report` → `results/summary/rendering_audit/audit.json` |
| agreement between the annotators (Cohen's kappa, Gwet's AC1) | `scripts/rendering_audit_agreement.py` → `results/summary/rendering_audit_agreement/agreement.json` |
| disagreement by rendering feature | `results/annotation_disagreement_features.md` |

The code refers to rules of the annotation guide by number:

| Rule | Meaning, as enforced in `src/dialect_compression/audit.py` |
|---|---|
| D1 | the pair view shows no Multi-VALUE rule names |
| D2 | a note is required for every NO and every SEVERE label |
| D3 | ANSWER_PRESERVED = NO requires CONTENT_PRESERVED = NO |
| D5 | a pair with a tense, habit or voice shift is flagged in a separate column, so content preservation is reported under two readings: as applied by the annotator, and strict (every flagged pair counts as a content change) |
| D6 | the pair view shows no automatic answer flag |

The annotation sheets themselves are not included.
