"""Exploratory: do gold answers survive passage-only compression?

Part A (SQuAD). For each of the 9,544 answer-preserved questions (runs/passage_only/sets.json, primary) and each of
L1, L2, SC and R at rho 0.5: does a gold answer survive in the compressed SAE passage, and in the compressed
AAVE passage? score.answer_survives (the existing test: a normalized gold answer is a substring of the
normalized passage) on the saved retention compressions, which are the passages passage_only put in its prompts. Reported:
survival with SAE, with AAVE, and SAE - AAVE (paired by question), each with the passage_only cluster bootstrap
(2,000 resamples, seed 86, clusters = SQuAD paragraphs). The uncompressed passages are given as a reference.

Part B (ReDial). For each of the 300 math pairs, form and condition: does every number of the
uncompressed problem text (score._NUM, with multiplicity) appear in the compressed problem text?
Shares per form, and original - AAVE, with a cluster bootstrap over pairs (2,000 resamples, seed 86).

Reads only:
  configs/main.yaml
  runs/rendering_audit/items.json, runs/rendering_audit/render/rendered.json       questions, golds, SAE and AAVE passages
  runs/passage_only/sets.json                                       the answer-preserved questions
  runs/retention/compress/{L1,L2,SC,R}.jsonl                     the saved compressed passages (rho 0.5 used)
  runs/redial/items.json                                      ReDial pairs
  runs/redial/compress/{L1,L2,SC,R}.jsonl                     the compressed problem segments
Writes:
  runs/passage_only_survival/answer_survival.json
  runs/passage_only_survival/answer_survival_report.md

Run from the repository root with env-stats active:  python scripts/exploratory/answer_survival.py
"""
import sys
from collections import Counter

import numpy as np

from dialect_compression import redial as REDIAL
from dialect_compression import gen as G
from dialect_compression import metrics as M
from dialect_compression import stats as S
from dialect_compression.config import load, read_json, write_json
from dialect_compression.score import _NUM, answer_survives
from dialect_compression.study import Study, load_compressed

OUT = "passage_only_survival"
CONDS = ("L1", "L2", "SC", "R")
RHO = 0.5

def cell(values: dict, cluster_of: dict, B: int, seed: int) -> dict:
    if not values:
        return {"n": 0}
    sums, counts = M.cluster_sums(values, cluster_of)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": int(counts.sum()), "clusters": len(sums)}

def squad_part(st, B, seed) -> dict:
    items, rendered = st.items(), st.rendered()
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    comp = load_compressed(st)
    out = {}
    for c in ("U",) + CONDS:
        s, a = {}, {}
        for q in qs:
            if c == "U":
                ps, pa = G.passage_text(items, rendered, q["ppos"], "S"), G.passage_text(items, rendered, q["ppos"], "A")
            else:
                ps = G.comp_text(comp, f"squad:{q['ppos']}:S:{c}:{RHO}")
                pa = G.comp_text(comp, f"squad:{q['ppos']}:A:{c}:{RHO}")
            if ps is None or pa is None:
                continue
            s[q["pos"]] = float(answer_survives(q["answers"], ps))
            a[q["pos"]] = float(answer_survives(q["answers"], pa))
        out[c] = {"SAE": cell(s, qmap, B, seed), "AAVE": cell(a, qmap, B, seed),
                  "SAE_minus_AAVE": cell({k: s[k] - a[k] for k in s}, qmap, B, seed),
                  "questions_skipped": len(qs) - len(s)}
    return out

def redial_part(st, B, seed) -> dict:
    pairs = [p for p in REDIAL.items(st) if p["task"] == "math"]
    comp = REDIAL.load_comp(st)
    cl = {p["pos"]: p["pos"] for p in pairs}
    out = {}
    for c in CONDS:
        kept = {}
        for g in REDIAL.FORMS:
            k = {}
            for p in pairs:
                q = REDIAL.compressed_problem(p, g, c, st.cfg["redial"]["gen_rate"], comp)
                if q is None:
                    continue
                need, have = Counter(_NUM.findall(REDIAL.problem_text(p, g))), Counter(_NUM.findall(q))
                k[p["pos"]] = float(all(have[x] >= n for x, n in need.items()))
            kept[g] = k
        shared = sorted(set(kept["S"]) & set(kept["A"]))
        out[c] = {"original": cell(kept["S"], cl, B, seed), "AAVE": cell(kept["A"], cl, B, seed),
                  "original_minus_AAVE": cell({k: kept["S"][k] - kept["A"][k] for k in shared}, cl, B, seed)}
    return out

def fmt(c: dict) -> str:
    if not c or c.get("estimate") is None:
        return "n/a"
    return f"{c['estimate']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]"

def main() -> None:
    cfg = load("configs/main.yaml")
    st = Study(cfg)
    out_dir = st.p(OUT)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; this exploratory analysis writes to a new folder only")
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    res = {"status": "exploratory; outside every Holm family",
           "bootstrap": {"resamples": B, "seed": seed}, "rho": RHO,
           "squad_answer_survival": squad_part(st, B, seed), "redial_math_numbers_kept": redial_part(st, B, seed)}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "answer_survival.json", res)

    L = ["# Gold-answer survival under passage-only compression (exploratory)", "",
         f"Config SHA-256: `{cfg.hash}`. rho {RHO}; cluster bootstrap ({B} resamples, seed {seed}). Shares on the 0-1 scale.", "",
         "## SQuAD, answer-preserved questions (clusters = paragraphs)", "",
         "| Condition | SAE passage | AAVE passage | SAE - AAVE | n | clusters | skipped |", "|---|---|---|---|---|---|---|"]
    for c, v in res["squad_answer_survival"].items():
        d = v["SAE_minus_AAVE"]
        L.append(f"| {c} | {fmt(v['SAE'])} | {fmt(v['AAVE'])} | {d['estimate']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['n']} | {d['clusters']} | {v['questions_skipped']} |")
    L += ["", "## ReDial, math pairs: every problem-text number kept (clusters = pairs)", "",
          "| Compressor | Original form | AAVE form | Original - AAVE | n |", "|---|---|---|---|---|"]
    for c, v in res["redial_math_numbers_kept"].items():
        d = v["original_minus_AAVE"]
        L.append(f"| {c} | {fmt(v['original'])} | {fmt(v['AAVE'])} | {d['estimate']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['n']} |")
    (out_dir / "answer_survival_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[answer-survival] {out_dir / 'answer_survival.json'}; report {out_dir / 'answer_survival_report.md'}")

if __name__ == "__main__":
    sys.exit(main())
