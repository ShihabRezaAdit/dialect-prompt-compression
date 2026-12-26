"""Robustness analyses, part B: random deletion matched to L1 and to SC.

Added after the main experiments, for robustness; exploratory; outside every Holm family.

own_length_random  R is matched to LLMLingua-2 (L2). Here random deletion is matched per text to the words kept by LLMLingua (RL1)
    and by Selective Context (RSC) on the same text, and to the number of WHOLE words LLMLingua kept (RL1W: original
    words in an equal block of the word alignment, PARTIAL not counted; if LLMLingua cuts inside words, its output
    has more word tokens than whole words), with R's seed rule (compress.random_delete:
    default_rng(86 + k_text + 1,000,000 * rendering index), k_text as in retention and redial), both varieties, keep rate 0.5:
      SQuAD: every usable SAE and AAVE passage (retention's k_text); Delta_s; the four answer models answer the
             primary-set questions with the passage compressed by RL1, RL1W and RSC (passage_only's prompt, max_tokens 64);
      ReDial: the problem segments of every math and logic pair (redial's k_text and template handling); the four
             models answer (redial's prompt, max_tokens 1024).
    Then each compressor minus its matched random deletion: L1 - RL1, L1 - RL1W, SC - RSC (and L2 - R, L1 - R, SC - R from
    the saved answers for reference), for the flip difference and the gap change, with the bootstrap of the
    passage-only comparison (passage_only_vs_random.py: paired cluster bootstrap, 2,000 resamples, seed 86, clusters =
    paragraphs); on ReDial resampling pairs (as redial); and for Delta_s, compressor minus matched random paired
    by passage (texts resampled, as retention). Levels, on one common question set (questions answered by every model in
    both varieties under all eight conditions): EM, F1 and raw flip rate, gold-answer survival, and F1 per variety,
    compressor minus matched random; on ReDial, accuracy and raw flip rate on the common pairs.

Reads: configs/main.yaml; runs/rendering_audit/items.json, runs/rendering_audit/render/rendered.json; runs/retention/compress/{L1,L2,SC,R}.jsonl;
       runs/passage_only/sets.json, runs/passage_only/prompts.jsonl, runs/passage_only/gen/<M>/; runs/redial/items.json, runs/redial/compress/*.jsonl,
       runs/redial/gen/<M>/, runs/redial/results/redial.json; runs/passage_only_vsR.
Writes only under runs/length_matched_controls/: compress/{squad,redial}_{RL1,RL1W,RSC}.jsonl, prompts_{squad,redial}.jsonl,
       gen/<set>/<M>/shard_*.jsonl, results/length_matched_controls.json, report/length_matched_controls_report.md.

Run from the repository root:
  python scripts/exploratory/length_matched_controls.py prepare                          (env-stats)
  python scripts/exploratory/length_matched_controls.py generate <squad|redial> <M> <n>  (env-gen, one GPU; shard = SLURM_ARRAY_TASK_ID)
  python scripts/exploratory/length_matched_controls.py analyze                          (env-stats)
"""
import json
import os
import sys

import numpy as np

from dialect_compression import metrics as M
from dialect_compression import stats as S
from dialect_compression import survival as sv
from dialect_compression.config import Config, load, read_json, read_jsonl, write_json, write_jsonl
from dialect_compression.isolation import install_guard
from dialect_compression.score import answer_survives, exact_match, f1_score, is_flip
from dialect_compression.study import Study

OUT = "length_matched_controls"
RHO = 0.5
MATCHED = {"RL1": "L1", "RL1W": "L1", "RSC": "SC"}
WHOLE = ("RL1W",)         # matched to the whole words kept, not to the output word tokens
CONDS = ("U", "L1", "L2", "SC", "R") + tuple(MATCHED)
SETS = ("squad", "redial")
SHARDS = {"squad": {"llama8b": 5, "qwen14b": 7, "mistral7b": 5, "gemma9b": 5}, "redial": {"llama8b": 2, "qwen14b": 3, "mistral7b": 2, "gemma9b": 2}}   # fewer prompts per task than passage_only and redial
PID = {"squad": "own_length_random_squad", "redial": "own_length_random_redial"}


def whole_words(text: str, compressed: str) -> int:
    """Original words that survive whole in the compressed text (survival.survived, PARTIAL not counted)."""
    return int(sv.survived(sv.word_survival(sv.tokens(text), sv.tokens(compressed))).sum())


def matched_random(jobs: list[dict], ref: dict, whole: bool) -> list[dict]:
    """Random deletion matched to the reference output's word tokens (compress.random_control) or, with `whole`, to
    its whole words; the same seed rule either way. Whole-word rows carry the matched count as k_match."""
    from dialect_compression.compress import random_control, random_delete, record

    if not whole:
        return random_control(jobs, ref)
    out = []
    for j in jobs:
        cp = ref[j["match_key"]].get("compressed")
        if cp is None:
            out.append(record(j, {"compressed_prompt": None, "excluded": "reference_missing"}, 0.0))
            continue
        k = whole_words(j["text"], cp)
        out.append({**record(j, {"compressed_prompt": random_delete(j["text"], k, j["k_text"], j["rendering"])}, 0.0), "k_match": k})
    return out


def keep_check(rows: list[dict], ref: dict) -> dict:
    """Word tokens kept by the random output against the count it was matched to (should be equal)."""
    diff, n, missing = [], 0, 0
    for r in rows:
        if r.get("compressed") is None:
            missing += 1
            continue
        k_ref = r["k_match"] if "k_match" in r else len(sv.tokens(ref[r["match_key"]]["compressed"]))
        diff.append(len(sv.tokens(r["compressed"])) - k_ref)
        n += 1
    d = np.array(diff) if diff else np.zeros(0)
    return {"texts": n, "without_reference": missing, "mismatched": int((d != 0).sum()),
            "max_abs_word_difference": int(np.abs(d).max()) if len(d) else 0}


def step_prepare(st, cfg) -> None:
    from dialect_compression import redial
    from dialect_compression.gen import question_text
    from dialect_compression.generate import squad_prompt
    from dialect_compression.study import text_units

    if st.p(OUT, "prompts_squad.jsonl").exists():
        raise SystemExit(f"{st.p(OUT, 'prompts_squad.jsonl')} exists; prepare runs once")
    items, rendered = st.items(), st.rendered()
    checks = {}
    # SQuAD passages (retention units, rho 0.5)
    retention = {}
    for c in ("L1", "SC"):
        for r in read_jsonl(st.p("retention", "compress", f"{c}.jsonl")):
            if r["corpus"] == "squad" and r["rho"] == RHO:
                retention[r["job_id"]] = r
    units = [u for u in text_units(items, rendered, cfg) if u["corpus"] == "squad"]
    comp_sq = {}
    for cond, ref in MATCHED.items():
        jobs = [{**u, "job_id": f"squad:{u['pos']}:{u['rendering']}:{cond}:{RHO}", "compressor": cond, "rho": RHO,
                 "match_key": f"squad:{u['pos']}:{u['rendering']}:{ref}:{RHO}"} for u in units]
        missing = [j["match_key"] for j in jobs if j["match_key"] not in retention]
        if missing:
            raise SystemExit(f"{len(missing)} retention {ref} records missing, e.g. {missing[:3]}")
        rows = matched_random(jobs, retention, cond in WHOLE)
        write_jsonl(st.p(OUT, "compress", f"squad_{cond}.jsonl"), rows)
        checks[f"squad|{cond}"] = keep_check(rows, retention)
        comp_sq.update({r["job_id"]: r for r in rows})
    sets = read_json(st.p("passage_only", "sets.json"))
    prompts = []
    for qi in sets["primary"]:
        q = items["questions"][qi]
        for g in ("S", "A"):
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for cond in MATCHED:
                r = comp_sq.get(f"squad:{q['ppos']}:{g}:{cond}:{RHO}")
                if r is None or r.get("compressed") is None:
                    continue
                prompts.append({"pid": f"{PID['squad']}:{q['pos']}:{g}:{cond}", "qpos": q["pos"], "ppos": q["ppos"],
                                "rendering": g, "condition": cond, "prompt": squad_prompt(r["compressed"], qt)})
    write_jsonl(st.p(OUT, "prompts_squad.jsonl"), prompts)
    # ReDial problem segments (redial jobs at gen_rate; k_text as redial)
    pairs = redial.items(st)
    ref6 = {}
    for c in ("L1", "SC"):
        for r in read_jsonl(st.p("redial", "compress", f"{c}.jsonl")):
            ref6[r["job_id"]] = r
    base = [j for j in redial.compress_jobs(pairs, cfg) if j["compressor"] == "L2" and j["rho"] == cfg["redial"]["gen_rate"]]
    comp_rd = {}
    for cond, ref in MATCHED.items():
        jobs = [{**j, "job_id": j["job_id"].replace(":L2:", f":{cond}:"), "compressor": cond,
                 "match_key": j["job_id"].replace(":L2:", f":{ref}:")} for j in base]
        missing = [j["match_key"] for j in jobs if j["match_key"] not in ref6]
        if missing:
            raise SystemExit(f"{len(missing)} redial {ref} records missing, e.g. {missing[:3]}")
        rows = matched_random(jobs, ref6, cond in WHOLE)
        write_jsonl(st.p(OUT, "compress", f"redial_{cond}.jsonl"), rows)
        checks[f"redial|{cond}"] = keep_check(rows, ref6)
        comp_rd.update({r["job_id"]: r for r in rows})
    rp = []
    for p in pairs:
        if p["task"] not in cfg["redial"]["accuracy_tasks"]:
            continue
        for g in redial.FORMS:
            for cond in MATCHED:
                qtext = redial.compressed_question(p, g, cond, cfg["redial"]["gen_rate"], comp_rd)
                if qtext is None:
                    continue
                rp.append({"pid": f"{PID['redial']}:{p['pos']}:{g}:{cond}", "pos": p["pos"], "task": p["task"],
                           "rendering": g, "condition": cond, "prompt": redial.prompt(qtext, cfg)})
    write_jsonl(st.p(OUT, "prompts_redial.jsonl"), rp)
    write_json(st.p(OUT, "results", "prepare_checks.json"), checks)
    print(f"[length-matched-controls] SQuAD: {len(prompts)} prompts per model; ReDial: {len(rp)} prompts per model; keep checks: {checks}")


def step_generate(st, cfg, which: str, model: str, n: int) -> None:
    from dialect_compression.generate import run
    from dialect_compression.study import shard

    if which not in SETS:
        raise SystemExit(f"set must be one of {SETS}")
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if which == "redial":
        cfg = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["redial"]["max_tokens"]}})
    pr = shard(read_jsonl(st.p(OUT, f"prompts_{which}.jsonl")), i, n)
    rows = run(pr, model, cfg, out_path=st.p(OUT, "gen", which, model, f"shard_{i:03d}.jsonl"))
    print(f"[length-matched-controls] {which} {model} shard {i}/{n}: {len(rows) - 1} new answers")


def load_retention(st) -> dict:
    """job_id -> compressed text and keep rate of the SQuAD compressions at RHO (read one row at a time)."""
    out = {}
    for c in ("L1", "L2", "SC", "R"):
        with open(st.p("retention", "compress", f"{c}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["corpus"] == "squad" and r["rho"] == RHO:
                    out[r["job_id"]] = {"compressed": r.get("compressed"), "achieved_keep_rate": r.get("achieved_keep_rate")}
    return out


def vs_random_file(st):
    """passage_only_vs_random.py writes to runs/passage_only_vsR/; the laptop copy has a results/ folder."""
    for f in (st.p("passage_only_vsR", "passage_only_vs_random.json"), st.p("passage_only_vsR", "results", "passage_only_vs_random.json")):
        if f.exists():
            return f
    raise SystemExit(f"{st.p('passage_only_vsR', 'passage_only_vs_random.json')} missing (the minus-R cells are checked against it)")


def _rows(st, *parts) -> list[dict]:
    return [r for f in sorted(st.p(*parts).glob("shard_*.jsonl")) for r in read_jsonl(f) if not r.get("_meta")]


def cell(values: dict, qmap: dict, B: int, seed: int) -> dict:
    if not values:
        return {"n": 0}
    sums, counts = M.cluster_sums(values, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws),
            "n": int(counts.sum()), "clusters": len(sums)}


def text_cell(values: dict, B: int, seed: int) -> dict:
    if len(values) < 2:
        return {"n": len(values)}
    v = np.array([values[k] for k in sorted(values)], float)
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws), "n": len(v)}


PAIRS_CMP = (("L1", "RL1"), ("L1", "RL1W"), ("SC", "RSC"), ("L2", "R"), ("L1", "R"), ("SC", "R"))
F1_CMP = (("L1", "RL1"), ("L1", "RL1W"), ("SC", "RSC"), ("L2", "R"))


def common_questions(qs: list[dict], answers: dict) -> list[dict]:
    """Questions with an answer from every model in both varieties under every condition."""
    return [q for q in qs if all((q["pos"], g, c) in a for a in answers.values() for g in ("S", "A") for c in CONDS)]


def squad_levels(qs: list[dict], answers: dict, text_of, qmap: dict, B: int, seed: int) -> dict:
    """EM, F1 and raw flip rate per model, variety and condition; F1 compressor minus matched random per variety;
    gold-answer survival per variety and condition. qs is the common question set; text_of(ppos, g, c) the passage."""
    out = {"questions": len(qs), "cells": {}, "f1_minus_random": {}, "gold_survival": {}}
    for m, a in answers.items():
        for g in ("S", "A"):
            f1 = {}
            for c in CONDS:
                f1[c] = {q["pos"]: f1_score(a[(q["pos"], g, c)], q["answers"]) for q in qs}
                v = {"EM": cell({q["pos"]: exact_match(a[(q["pos"], g, c)], q["answers"]) for q in qs}, qmap, B, seed),
                     "F1": cell(f1[c], qmap, B, seed)}
                if c != "U":
                    v["flip"] = cell({q["pos"]: float(is_flip(a[(q["pos"], g, c)], a[(q["pos"], g, "U")])) for q in qs}, qmap, B, seed)
                out["cells"][f"{m}|{g}|{c}"] = v
            for c, rc in F1_CMP:
                out["f1_minus_random"][f"{m}|{g}|{c}-{rc}"] = cell({k: f1[c][k] - f1[rc][k] for k in f1[c]}, qmap, B, seed)
    for g in ("S", "A"):
        for c in CONDS:
            out["gold_survival"][f"{g}|{c}"] = cell({q["pos"]: float(answer_survives(q["answers"], text_of(q["ppos"], g, c))) for q in qs},
                                                    qmap, B, seed)
    return out


def redial_levels(acc: list[dict], scored: dict, tasks, B: int, seed: int) -> dict:
    """Accuracy and raw flip rate per model, task, form and condition, on the pairs every model answered everywhere."""
    from dialect_compression.redial import FORMS

    common = [p for p in acc if all((p["pos"], g, c) in sc for sc in scored.values() for g in FORMS for c in CONDS)]
    out = {"pairs": len(common), "cells": {}}
    for m, sc in scored.items():
        for task in ("all",) + tuple(tasks):
            ps = [p["pos"] for p in common if task in ("all", p["task"])]
            for g in FORMS:
                for c in CONDS:
                    v = {"accuracy": text_cell({k: sc[(k, g, c)]["correct"] for k in ps}, B, seed)}
                    if c != "U":
                        v["flip"] = text_cell({k: float(sc[(k, g, c)]["answer"] != sc[(k, g, "U")]["answer"]) for k in ps}, B, seed)
                    out["cells"][f"{m}|{task}|{g}|{c}"] = v
    return out


def step_analyze(st, cfg) -> None:
    from dialect_compression import redial
    from dialect_compression.gen import answer_map, answers_of, passage_text
    from dialect_compression.study import pair_texts

    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    items, rendered = st.items(), st.rendered()
    models = cfg["generate"]["main_models"]
    res = {"status": "exploratory robustness analysis added after the main experiments; outside every Holm family",
           "prepare_checks": read_json(st.p(OUT, "results", "prepare_checks.json")), "squad": {}, "redial": {}}
    # ---- SQuAD answers
    sets = read_json(st.p("passage_only", "sets.json"))
    qs = [items["questions"][i] for i in sets["primary"]]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    passage_only_p = read_jsonl(st.p("passage_only", "prompts.jsonl"))
    passage_only_r = read_json(vs_random_file(st))
    redial_r = read_json(st.p("redial", "results", "redial.json"))["accuracy"]
    all_answers = {}
    pq = read_jsonl(st.p(OUT, "prompts_squad.jsonl"))
    for drop, part in ((False, "all_answers"), (True, "without_length_stops")):
        out = {}
        for m in models:
            a = answer_map(answers_of(st, "passage_only", m, None if drop else passage_only_p, drop_length_stops=drop), "passage_only")
            new = {}
            for r in _rows(st, OUT, "gen", "squad", m):
                if drop and r.get("length_stop"):
                    continue
                new[(r["qpos"], r["rendering"], r["condition"])] = r["answer"]
            if not drop:
                miss = [p["pid"] for p in pq if (p["qpos"], p["rendering"], p["condition"]) not in new]
                if miss:
                    raise SystemExit(f"SQuAD {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run those shards")
            a.update(new)
            if not drop:
                all_answers[m] = a
            for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
                items_ = {c: fn(qs, a, "A", c) for c in CONDS[1:]}
                for c in MATCHED:
                    out[f"{name}|{m}|{c}"] = cell(items_[c], qmap, B, seed)
                for c, rc in PAIRS_CMP:
                    shared = sorted(set(items_[c]) & set(items_[rc]))
                    d = cell({q: items_[c][q] - items_[rc][q] for q in shared}, qmap, B, seed)
                    out[f"{name}|{m}|{c}-{rc}"] = d
                    if rc == "R" and c in ("L1", "L2", "SC"):
                        rep = passage_only_r[part].get(f"{name}|{m}|{c}", {}).get("compressor_minus_random", {}).get("estimate")
                        if rep is None or abs(d["estimate"] - rep) > 1e-12:
                            raise SystemExit(f"{part} {name}|{m}|{c}-R: {d['estimate']} != passage_only_vs_random.json {rep}")
        res["squad"][part] = out
    # ---- SQuAD survival (Delta_s), compressor minus matched random, paired by passage
    retention = load_retention(st)
    for cond in MATCHED:
        for r in read_jsonl(st.p(OUT, "compress", f"squad_{cond}.jsonl")):
            retention[r["job_id"]] = r
    ds = {c: {} for c in CONDS[1:]}
    kr = {c: [] for c in ds}
    for pos, sae, dia in pair_texts(items, rendered, "squad"):
        for c in ds:
            cs, cd = retention.get(f"squad:{pos}:S:{c}:{RHO}"), retention.get(f"squad:{pos}:A:{c}:{RHO}")
            if not cs or not cd or cs.get("compressed") is None or cd.get("compressed") is None:
                continue
            v = M.delta_s_text(sae, dia, cs["compressed"], cd["compressed"])
            if v is not None:
                ds[c][pos] = v
            kr[c] += [x for x in (cs.get("achieved_keep_rate"), cd.get("achieved_keep_rate")) if x is not None and x == x]
    surv = {"delta_s": {c: text_cell(v, B, seed) for c, v in ds.items()},
            "keep_rate": {c: float(np.mean(v)) if v else None for c, v in kr.items()}}
    ret = read_json(st.p("retention", "results", "retention.json"))["cells"]
    for c in ("L1", "L2", "SC", "R"):
        rep = ret.get(f"squad|{c}|{RHO}", {}).get("estimate")
        if rep is None or abs(surv["delta_s"][c]["estimate"] - rep) > 1e-9:
            raise SystemExit(f"Delta_s {c}: {surv['delta_s'][c]['estimate']} != retention {rep}")
    for c, rc in PAIRS_CMP:
        shared = sorted(set(ds[c]) & set(ds[rc]))
        surv[f"{c}-{rc}"] = text_cell({k: ds[c][k] - ds[rc][k] for k in shared}, B, seed)
    res["squad"]["survival"] = surv

    def text_of(ppos, g, c):
        return passage_text(items, rendered, ppos, g) if c == "U" else retention[f"squad:{ppos}:{g}:{c}:{RHO}"]["compressed"]
    res["squad"]["levels"] = squad_levels(common_questions(qs, all_answers), all_answers, text_of, qmap, B, seed)
    # ---- ReDial answers (redial scoring), compressor minus matched random, paired by pair
    pairs = redial.items(st)
    by_pos = {p["pos"]: p for p in pairs}
    acc = [p for p in pairs if p["task"] in cfg["redial"]["accuracy_tasks"]]
    pr = read_jsonl(st.p(OUT, "prompts_redial.jsonl"))
    rd, sc_all = {}, {}
    for m in cfg["redial"]["models"]:
        rows = [r for f in sorted(st.p("redial", "gen", m).glob("shard_*.jsonl")) for r in read_jsonl(f)]
        new = _rows(st, OUT, "gen", "redial", m)
        have = {(r["pos"], r["rendering"], r["condition"]) for r in new}
        miss = [p["pid"] for p in pr if (p["pos"], p["rendering"], p["condition"]) not in have]
        if miss:
            raise SystemExit(f"ReDial {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run that shard")
        sc = sc_all[m] = redial.scored(rows + new, by_pos, cfg)
        for g in redial.FORMS:
            for c in ("U", "L1", "L2", "SC", "R"):
                got = float(np.mean([sc[(p["pos"], g, c)]["correct"] for p in acc if (p["pos"], g, c) in sc]))
                rep = redial_r.get(f"{m}|all|{g}|{c}", {}).get("estimate")
                if rep is None or abs(got - rep) > 1e-9:
                    raise SystemExit(f"ReDial accuracy {m}|{g}|{c}: {got} != redial.json {rep}")
        for task in ("all",) + tuple(cfg["redial"]["accuracy_tasks"]):
            ps = [p for p in acc if task in ("all", p["task"])]
            per = {}
            for c in CONDS[1:]:
                f, d = {}, {}
                for p in ps:
                    k = {(g, x): (p["pos"], g, x) for g in redial.FORMS for x in ("U", c)}
                    if any(v not in sc for v in k.values()):
                        continue
                    s = {gx: sc[v] for gx, v in k.items()}
                    fl = {g: float(s[(g, c)]["answer"] != s[(g, "U")]["answer"]) for g in redial.FORMS}
                    f[p["pos"]] = fl["A"] - fl["S"]
                    d[p["pos"]] = (s[("S", c)]["correct"] - s[("A", c)]["correct"]) - (s[("S", "U")]["correct"] - s[("A", "U")]["correct"])
                per[c] = {"phi": f, "gamma": d}
            for name in ("phi", "gamma"):
                for c in MATCHED:
                    rd[f"{name}|{m}|{task}|{c}"] = text_cell(per[c][name], B, seed)
                for c, rc in PAIRS_CMP:
                    shared = sorted(set(per[c][name]) & set(per[rc][name]))
                    rd[f"{name}|{m}|{task}|{c}-{rc}"] = text_cell({k: per[c][name][k] - per[rc][name][k] for k in shared}, B, seed)
    res["redial"] = rd
    res["redial_levels"] = redial_levels(acc, sc_all, cfg["redial"]["accuracy_tasks"], B, seed)
    write_json(st.p(OUT, "results", "length_matched_controls.json"), res)
    report(st, cfg, res, models)


def fmt(c) -> str:
    if not c or c.get("estimate") is None:
        return f"n/a (n={c.get('n') if c else 0})"
    lo, hi = c["ci95"]
    return f"{c['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={c['n']})"


def report(st, cfg, res: dict, models) -> None:
    L = ["# Robustness analyses, part B: random deletion matched to LLMLingua and to Selective Context (exploratory)", "",
         f"Config SHA-256: `{cfg.hash}`. Keep rate 0.5. RL1 and RSC keep, per text, as many words as L1 and SC output on the "
         "same text, and RL1W as many as L1 kept whole, chosen with R's seed rule. SQuAD: primary-set questions, paired cluster bootstrap (2,000 resamples, seed 86, "
         "clusters = paragraphs), as the passage-only comparison with R. ReDial (math and logic): pairs resampled. Delta_s: "
         "passages resampled. Estimates on the 0-1 scale.", "",
         f"Keep check (words kept by the random output minus the reference output): {res['prepare_checks']}", "",
         "Checked: the compressor minus R cells equal passage_only_vs_random.json, Delta_s equals retention, ReDial accuracy equals redial.json.", ""]
    conds = list(MATCHED)
    cmps = [f"{c}-{rc}" for c, rc in PAIRS_CMP]
    f3 = lambda c: "n/a" if not c or c.get("estimate") is None else f"{c['estimate']:.3f}"   # noqa: E731
    VN = {"S": "SAE", "A": "AAVE"}
    for part in ("all_answers", "without_length_stops"):
        o = res["squad"][part]
        L += [f"## SQuAD answers, {part.replace('_', ' ')}", "",
              "| Measure | Model | " + " | ".join(conds + cmps) + " |", "|---|---|" + "---|" * len(conds + cmps)]
        for name in ("phi", "gamma"):
            for m in models:
                L.append(f"| {name} | {m} | " + " | ".join(fmt(o[f"{name}|{m}|{x}"]) for x in conds + cmps) + " |")
        L.append("")
    lv = res["squad"]["levels"]
    L += ["## SQuAD levels on the common question set", "",
          f"{lv['questions']} questions answered by every model in both varieties under all eight conditions. Each entry: EM / F1 / flip rate "
          "(share of answers that differ from the uncompressed one); intervals are in length_matched_controls.json.", "",
          "| Model | Variety | " + " | ".join(CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    for m in models:
        for g in ("S", "A"):
            cs = [lv["cells"][f"{m}|{g}|{c}"] for c in CONDS]
            L.append(f"| {m} | {VN[g]} | " + " | ".join(f"{f3(x['EM'])} / {f3(x['F1'])} / {f3(x['flip']) if 'flip' in x else '-'}" for x in cs) + " |")
    L += ["", "Gold-answer survival in the passage:", "", "| Variety | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for g in ("S", "A"):
        L.append(f"| {VN[g]} | " + " | ".join(f3(lv["gold_survival"][f"{g}|{c}"]) for c in CONDS) + " |")
    fc = [f"{c}-{rc}" for c, rc in F1_CMP]
    L += ["", "F1, compressor minus matched random:", "", "| Model | Variety | " + " | ".join(fc) + " |", "|---|---|" + "---|" * len(fc)]
    for m in models:
        for g in ("S", "A"):
            L.append(f"| {m} | {VN[g]} | " + " | ".join(fmt(lv["f1_minus_random"][f"{m}|{g}|{x}"]) for x in fc) + " |")
    L.append("")
    s = res["squad"]["survival"]
    L += ["## SQuAD marker survival (Delta_s)", "", "| Condition | Delta_s | Mean keep rate |", "|---|---|---|"]
    for c in CONDS[1:]:
        kr = s["keep_rate"][c]
        L.append(f"| {c} | {fmt(s['delta_s'][c])} | {'n/a' if kr is None else f'{kr:.3f}'} |")
    L += ["", "| Comparison | Delta_s difference |", "|---|---|"]
    for c, rc in PAIRS_CMP:
        L.append(f"| {c} - {rc} | {fmt(s[f'{c}-{rc}'])} |")
    L += ["", "## ReDial answers (math and logic)", "",
          "| Measure | Model | Task | " + " | ".join(conds + cmps) + " |", "|---|---|---|" + "---|" * len(conds + cmps)]
    rd = res["redial"]
    for name in ("phi", "gamma"):
        for m in cfg["redial"]["models"]:
            for task in ("all",) + tuple(cfg["redial"]["accuracy_tasks"]):
                k = f"{name}|{m}|{task}"
                L.append(f"| {name} | {m} | {task} | " + " | ".join(fmt(rd[f"{k}|{x}"]) for x in conds + cmps) + " |")
    rl = res["redial_levels"]
    L += ["", f"Accuracy / flip rate on the {rl['pairs']} pairs every model answered in both forms under all eight conditions:", "",
          "| Model | Task | Form | " + " | ".join(CONDS) + " |", "|---|---|---|" + "---|" * len(CONDS)]
    for m in cfg["redial"]["models"]:
        for task in ("all",) + tuple(cfg["redial"]["accuracy_tasks"]):
            for g, form in (("S", "original"), ("A", "AAVE")):
                cs = [rl["cells"][f"{m}|{task}|{g}|{c}"] for c in CONDS]
                L.append(f"| {m} | {task} | {form} | " + " | ".join(f"{f3(x['accuracy'])} / {f3(x['flip']) if 'flip' in x else '-'}" for x in cs) + " |")
    p = st.p(OUT, "report", "length_matched_controls_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[length-matched-controls] report -> {p}")


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if a[:1] == ["prepare"]:
        step_prepare(st, cfg)
    elif a[:1] == ["generate"] and len(a) == 4:
        step_generate(st, cfg, a[1], a[2], int(a[3]))
    elif a[:1] == ["nshards"] and len(a) == 3:
        print(SHARDS[a[1]][a[2]])
    elif a[:1] == ["analyze"]:
        step_analyze(st, cfg)
    else:
        raise SystemExit("usage: length_matched_controls.py prepare | generate <squad|redial> <model> <nshards> | nshards <set> <model> | analyze")


if __name__ == "__main__":
    sys.exit(main())
