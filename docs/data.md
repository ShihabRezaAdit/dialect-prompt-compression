# Data

| Source | Study use | Size used (paper) | Revision |
|---|---|---|---|
| SQuAD v1.1 validation | passages and questions rendered into AAE: marker survival and answers | 2,067 passages rendered; 2,035 with a replaced span (marker survival); 9,508 question pairs (answers) | `configs/main.yaml` (`data`) |
| SQuAD v1.1 training paragraphs | held-out test | 1,972 passages | `configs/main.yaml` (`heldout`) |
| REAL-AAE | natural AAE tweets with SAE translations | 17,279 pairs; 16,323 with a replaced span | URL and SHA-256 of the file in `configs/main.yaml` |
| ReDial | AAE reasoning problems rewritten by AAE speakers | 1,216 pairs; 662 automatically graded pairs for the answer analyses | `configs/main.yaml` (`redial`) |
| HotpotQA, distractor setting, validation | long-input test | 1,644 of 2,000 drawn questions | `configs/main.yaml` |
| MeetingBank-LLMCompressed | compressor-score analysis | training split | `configs/main.yaml` |

- `./run_main.sh download` fetches every source at the revision recorded in `configs/main.yaml` and checks counts
  and checksums. Two models are gated on Hugging Face: `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it`
  (accept their licences and set `HF_TOKEN`).
- REAL-AAE comes from its authors' anonymous release, at the URL in `configs/main.yaml`; `download` checks the file
  against the SHA-256 recorded there. It may be used for non-commercial academic research only. If the link is no
  longer available, obtain the dataset from its authors.
- `./run_main.sh items` draws the study's item lists with fixed seeds (`configs/main.yaml`: `seed`, `sample`).
  Rows of REAL-AAE and SQuAD training paragraphs outside the study's samples are set aside and not used in any
  analysis.
- Rendering into AAE uses Multi-VALUE's rules that leave sentence content unchanged (`src/dialect_compression/render.py`,
  `configs/main.yaml`: `render`).
- Licences and terms: [DATA_NOTICE.md](../DATA_NOTICE.md).
