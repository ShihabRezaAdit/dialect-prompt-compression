# Data, models and tools: terms of use

The MIT license of this repository covers its code and documentation only. This repository contains no dataset
text, no rendered text, no model output text and no annotation sheet. The result files in `results/summary/` hold
aggregate numbers computed from the sources below. `results/per_item/` holds, for the main answer runs and the
held-out test, per-answer scores (exact match, F1) and salted hashes of the normalized answers, keyed by question
position, with SQuAD question IDs and, for REAL-AAE, neutral item numbers in place of the dataset's own row numbers.

| Resource | Use in the study | Terms (as stated by the source) |
|---|---|---|
| SQuAD v1.1 (validation; training paragraphs for the held-out test) | passages and questions, rendered into AAE | CC BY-SA 4.0 |
| HotpotQA (distractor setting, validation) | long-input test | CC BY-SA 4.0 |
| REAL-AAE | naturally occurring AAE tweets with SAE translations | non-commercial academic use, same terms as TwitterAAE |
| ReDial | human-written AAE reasoning queries and their SAE originals | MIT (dataset card); the source benchmarks have their own licences |
| MeetingBank-LLMCompressed | word counts for the compressor-score analysis | see its dataset card |
| Multi-VALUE (`value-nlp`) | rule-based rendering into AAE and Indian English | Apache-2.0 with added use restrictions |
| LLMLingua, LLMLingua-2, LongLLMLingua, Selective Context, RECOMP | compressors | see each project's license |
| Llama-3.1-8B/70B-Instruct, Qwen2.5-14B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9B-it | answer models | each model's license; exact revisions in `configs/main.yaml` |

Rows of REAL-AAE and SQuAD training paragraphs outside the study's samples are set aside and not used in any
analysis. Please cite the datasets and tools as listed in the paper.
