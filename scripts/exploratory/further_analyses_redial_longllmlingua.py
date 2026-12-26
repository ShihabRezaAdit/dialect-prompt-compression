"""Robustness analyses redial_reasoning and longllmlingua_aae and the held-out article check.

Added after the main experiments; exploratory; outside every Holm family; keep rate 0.5. They were requested as "rendering_audit" and
"retention", which are already the names of two main experiments.

  redial_reasoning  ReDial integrated reasoning ("comprehensive", 240 pairs of human-written AAVE): the uncompressed problem, L1, L2,
      SC, R (matched to L2), RL1 and RSC (matched to L1 and to SC), llama8b to gemma9b, with redial's template handling, prompt and
      token limit. Extraction and grading: ReDial's own (redial_time.py; no answer tags = wrong). A flip: the duration
      read from the answer changes (the answer's text where no duration can be read). Reported for the 240 pairs, the
      saved 662 math and logic pairs (must equal redial.json and length_matched_controls.json) and the 902 pooled, pairs resampled as in redial.
      Every compression is saved (redial; RL1 and RSC from own_length_random).
  longllmlingua_aae  LongLLMLingua (LL) on the AAVE passage with the AAVE question, against the saved SAE passage with the SAE question
      (question_aware), primary set, llama8b to gemma9b, U from passage_only. Control: random deletion keeping as many words as LL kept for the same
      question and variety (RLL; SAE side: question_aware's saved R, new answers; AAVE side: new, the same seed rule). Flip
      difference, gap change, gold-answer survival, and LL minus RLL. Stops unless question_aware's reported cells are reproduced.
  heldout-check  Counts, on the pinned SQuAD train split, the articles with no paragraph used by any experiment. The used
      paragraphs are the first 410 of the seed-86 shuffle of the paragraphs with at least two questions (positions up
      to setup_check.train_positions' end), recomputed here from the shuffle.

Reads: configs/main.yaml; runs/rendering_audit, passage_only, question_aware, redial, length_matched_controls (saved texts, prompts, answers, results).
Writes only under runs/further_analyses/.

Run from the repository root:
  python scripts/exploratory/further_analyses_redial_longllmlingua.py prepare redial_reasoning | analyze redial_reasoning | jobs longllmlingua_aae | collect longllmlingua_aae | analyze longllmlingua_aae   (env-stats)
  python scripts/exploratory/further_analyses_redial_longllmlingua.py compress longllmlingua_aae <n>         (env-compress, one GPU; shard = SLURM_ARRAY_TASK_ID)
  python scripts/exploratory/further_analyses_redial_longllmlingua.py generate <redial_reasoning|longllmlingua_aae> <M> <n>   (env-gen, one GPU)
  python scripts/exploratory/further_analyses_redial_longllmlingua.py heldout-check           (env-gen)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import redial_time as RT  # noqa: E402
import saved_output_checks as RA  # noqa: E402
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import redial  # noqa: E402
from dialect_compression import gen as G  # noqa: E402
from dialect_compression import metrics as M  # noqa: E402
from dialect_compression.config import Config, load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

OUT = RC.OUT
TASK = "comprehensive"
PAIRS = 240
redial_reasoning_C = ("U", "L1", "L2", "SC", "R", "RL1", "RSC")
redial_reasoning_CMP = (("L1", "RL1"), ("L2", "R"), ("SC", "RSC"))
longllmlingua_aae_C = ("LL", "RLL")
SHARDS = {"redial_reasoning": {"llama8b": 2, "qwen14b": 3, "mistral7b": 2, "gemma9b": 2}, "longllmlingua_aae": {"llama8b": 1, "qwen14b": 1, "mistral7b": 1, "gemma9b": 1}, "compress": {"LL": 8}}


# ---------------------------------------------------------------- redial_reasoning

def integrated(pairs) -> list[dict]:
    ps = [p for p in pairs if p["task"] == TASK]
    if len(ps) != PAIRS:
        raise SystemExit(f"redial_reasoning: {len(ps)} {TASK} pairs, expected {PAIRS}")
    for p in ps:
        RT.gold_range(p["answer"])      # stops on a gold answer the official grader would not read
    return ps


def redial_reasoning_texts(st) -> dict:
    """redial's compressions at the answer rate, with RL1 and RSC of own_length_random."""
    out = redial.load_comp(st)
    for c in ("RL1", "RSC"):
        for r in read_jsonl(st.p("length_matched_controls", "compress", f"redial_{c}.jsonl")):
            out[r["job_id"]] = r
    return out


def redial_reasoning_prompts(ps, comp, cfg) -> list[dict]:
    out = []
    for p in ps:
        for g in redial.FORMS:
            for c in redial_reasoning_C:
                q = p[g] if c == "U" else redial.compressed_question(p, g, c, cfg["redial"]["gen_rate"], comp)
                if q is not None:
                    out.append({"pid": f"redial_reasoning:{p['pos']}:{g}:{c}", "pos": p["pos"], "task": p["task"], "rendering": g,
                                "condition": c, "prompt": redial.prompt(q, cfg)})
    return out


def step_redial_reasoning_prepare(st, cfg) -> None:
    RC.once(st, "prompts_redial_reasoning.jsonl")
    ps, comp = integrated(redial.items(st)), redial_reasoning_texts(st)
    tmpl = redial.check_split(ps)
    chk = {}
    for c, ref in (("RL1", "L1"), ("R", "L2"), ("RSC", "SC")):
        keys = [(redial.job_key(p["pos"], g, c, cfg["redial"]["gen_rate"], i), redial.job_key(p["pos"], g, ref, cfg["redial"]["gen_rate"], i))
                for p in ps for g in redial.FORMS for i in range(len(redial.problem_segments(p, g)))]
        miss = [k for kk in keys for k in kk if k not in comp]
        if miss:
            raise SystemExit(f"redial_reasoning: {len(miss)} saved compressions missing, e.g. {miss[:3]}")
        chk[c] = RB.keep_check([{"compressed": comp[a]["compressed"], "match_key": b} for a, b in keys], comp)
        RC.require_equal_counts(f"redial_reasoning {c}", chk[c])
    pr = redial_reasoning_prompts(ps, comp, cfg)
    write_jsonl(st.p(OUT, "prompts_redial_reasoning.jsonl"), pr)
    info = {"pairs": len(ps), "prompts_per_model": len(pr), "full": len(ps) * 2 * len(redial_reasoning_C), "templates": tmpl, "keep_checks": chk}
    write_json(st.p(OUT, "results", "prepare_redial_reasoning.json"), info)
    print(f"[further-analyses] redial_reasoning: {info}")


def score_integrated(rows, by_pos) -> dict:
    """redial.scored's record for integrated-reasoning answers, with ReDial's extraction and grading."""
    out = {}
    for r in rows:
        a = RT.find_answer(r["output"])
        out[(r["pos"], r["rendering"], r["condition"])] = {
            "correct": float(RT.correct(a, RT.gold_range(by_pos[r["pos"]]["answer"]))), "answer": RT.flip_key(a),
            "how": "none" if not a else "tag" if RT.duration(a) else "unread", "length_stop": bool(r.get("length_stop"))}
    return out


def redial_reasoning_part(ps, scored: dict, B, seed) -> dict:
    """Accuracy, flip rate, flip difference (phi), gap change (gamma), compressor minus own-length random; pairs resampled."""
    out = {"pairs": len(ps), "levels": {}, "phi": {}, "gamma": {}, "acc_minus_random": {}, "format": {}}
    for m, sc in scored.items():
        items = {"phi": {}, "gamma": {}}
        for c in redial_reasoning_C:
            ph, ga = {}, {}
            for g in redial.FORMS:
                have = [sc[(p["pos"], g, c)] for p in ps if (p["pos"], g, c) in sc]
                n = len(have)
                lv = {"accuracy": RB.text_cell({p["pos"]: sc[(p["pos"], g, c)]["correct"] for p in ps if (p["pos"], g, c) in sc}, B, seed)}
                if c != "U":
                    lv["flip"] = RB.text_cell({p["pos"]: float(sc[(p["pos"], g, c)]["answer"] != sc[(p["pos"], g, "U")]["answer"]) for p in ps
                                               if (p["pos"], g, c) in sc and (p["pos"], g, "U") in sc}, B, seed)
                out["levels"][f"{m}|{g}|{c}"] = lv
                out["format"][f"{m}|{g}|{c}"] = {"answers": n, **{k: sum(v["how"] == k for v in have) / n if n else None for k in ("none", "unread")},
                                                 "length_stops": sum(v["length_stop"] for v in have) / n if n else None}
            if c == "U":
                continue
            for p in ps:
                k = {(g, x): (p["pos"], g, x) for g in redial.FORMS for x in ("U", c)}
                if any(v not in sc for v in k.values()):
                    continue
                s = {x: sc[v] for x, v in k.items()}
                fl = {g: float(s[(g, c)]["answer"] != s[(g, "U")]["answer"]) for g in redial.FORMS}
                ph[p["pos"]] = fl["A"] - fl["S"]
                ga[p["pos"]] = (s[("S", c)]["correct"] - s[("A", c)]["correct"]) - (s[("S", "U")]["correct"] - s[("A", "U")]["correct"])
            items["phi"][c], items["gamma"][c] = ph, ga
            out["phi"][f"{m}|{c}"], out["gamma"][f"{m}|{c}"] = RB.text_cell(ph, B, seed), RB.text_cell(ga, B, seed)
        for c, rc in redial_reasoning_CMP:
            for k in ("phi", "gamma"):
                a, b = items[k][c], items[k][rc]
                out[k][f"{m}|{c}-{rc}"] = RB.text_cell({x: a[x] - b[x] for x in set(a) & set(b)}, B, seed)
            for g in redial.FORMS:
                out["acc_minus_random"][f"{m}|{g}|{c}-{rc}"] = RB.text_cell(
                    {p["pos"]: sc[(p["pos"], g, c)]["correct"] - sc[(p["pos"], g, rc)]["correct"] for p in ps
                     if (p["pos"], g, c) in sc and (p["pos"], g, rc) in sc}, B, seed)
    return out


def step_redial_reasoning_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    pairs = redial.items(st)
    by_pos, ps = {p["pos"]: p for p in pairs}, integrated(pairs)
    old = [p for p in pairs if p["task"] in cfg["redial"]["accuracy_tasks"]]
    want = {p["pid"] for p in read_jsonl(st.p(OUT, "prompts_redial_reasoning.jsonl"))}
    scored = {}
    for m in cfg["redial"]["models"]:
        new = RB._rows(st, OUT, "gen", "redial_reasoning", m)
        miss = sorted(want - {r["pid"] for r in new})
        if miss:
            raise SystemExit(f"redial_reasoning {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run that shard")
        scored[m] = {**redial.scored(RB._rows(st, "redial", "gen", m) + RB._rows(st, "length_matched_controls", "gen", "redial", m), by_pos, cfg),
                     **score_integrated(new, by_pos)}
    res = {"status": "exploratory, added on 8 December 2026; outside every Holm family", "prepare": read_json(st.p(OUT, "results", "prepare_redial_reasoning.json")),
           "parts": {n: redial_reasoning_part(x, scored, B, seed) for n, x in (("integrated", ps), ("math_logic", old), ("pooled", old + ps))}}
    # the 662 pairs must reproduce the reported cells
    redial_r, rb, ml = read_json(st.p("redial", "results", "redial.json")), read_json(st.p("length_matched_controls", "results", "length_matched_controls.json"))["redial"], res["parts"]["math_logic"]
    for m in scored:
        for g in redial.FORMS:
            for c in redial_reasoning_C[:5]:
                RA.check(f"redial_reasoning accuracy {m}|{g}|{c}", ml["levels"][f"{m}|{g}|{c}"]["accuracy"]["estimate"], redial_r["accuracy"][f"{m}|all|{g}|{c}"]["estimate"])
        for c in redial_reasoning_C[1:5]:
            RA.check(f"redial_reasoning phi {m}|{c}", ml["phi"][f"{m}|{c}"]["estimate"], redial_r["flips"][f"{m}|all|{c}"]["estimate"])
            RA.check(f"redial_reasoning gamma {m}|{c}", ml["gamma"][f"{m}|{c}"]["estimate"], redial_r["gap_change"][f"{m}|all|{c}"]["estimate"])
        for k in ("phi", "gamma"):
            for x in ("RL1", "RSC", *(f"{c}-{rc}" for c, rc in redial_reasoning_CMP)):
                RA.check(f"redial_reasoning {k} {m}|{x}", ml[k][f"{m}|{x}"]["estimate"], rb[f"{k}|{m}|all|{x}"]["estimate"])
    res["retention_integrated"] = {c: redial_r["retention"].get(f"{c}|{cfg['redial']['gen_rate']}|{TASK}") for c in ("L1", "L2", "SC", "R")}
    write_json(st.p(OUT, "results", "redial_reasoning.json"), res)
    report_redial_reasoning(st, cfg, res)


# ---------------------------------------------------------------- longllmlingua_aae

def ll_key(qpos: int, g: str, c: str) -> str:
    """question_aware's key on the SAE side (SAE passage, SAE question); a new one for the AAVE passage with the AAVE question."""
    return f"armb:{qpos}:S:{'R' if c == 'RLL' else c}:0.5" if g == "S" else f"armb_aave:{qpos}:A:{c}:0.5"


def longllmlingua_aae_jobs(st, cfg) -> list[dict]:
    items, rendered = st.items(), st.rendered()
    off, out = cfg["render"]["k_offsets"]["squad_question"], []
    for qi in read_json(st.p("passage_only", "sets.json"))["primary"]:
        q = items["questions"][qi]
        qt, text = G.question_text(items, rendered, q["pos"], "A"), G.passage_text(items, rendered, q["ppos"], "A")
        if qt is not None and text is not None:
            out.append({"job_id": ll_key(q["pos"], "A", "LL"), "corpus": "armb_aave", "pos": q["pos"], "rendering": "A", "compressor": "LL",
                        "rho": 0.5, "text": text, "question_text": qt, "k_text": off + q["pos"]})
    return out


def step_longllmlingua_aae_jobs(st, cfg) -> None:
    jobs = longllmlingua_aae_jobs(st, cfg)
    write_jsonl(st.p(OUT, "compress", "jobs_longllmlingua_aae_LL.jsonl"), jobs)
    print(f"[further-analyses] longllmlingua_aae: {len(jobs)} LongLLMLingua compressions (AAVE passage, AAVE question)")


def step_longllmlingua_aae_compress(st, cfg, n: int) -> None:
    """One row per job, appended as it finishes (a re-submitted task resumes); a failed job is recorded with its error and
    the collect step stops on it."""
    from dialect_compression.compress import LLMLinguaFamily, _path, record

    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    f = st.p(OUT, "compress", "LL", f"shard_{i:03d}.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["job_id"] for r in read_jsonl(f) if "error" not in r} if f.exists() else set()
    jobs = [j for j in shard(read_jsonl(st.p(OUT, "compress", "jobs_longllmlingua_aae_LL.jsonl")), i, n) if j["job_id"] not in done]
    fam = LLMLinguaFamily(_path(cfg, "llama2"), None)
    bad = 0
    with f.open("a", encoding="utf-8") as h:
        for j in jobs:
            t0 = time.perf_counter()
            try:
                row = record(j, fam.ll(j["text"], j["question_text"], j["rho"]), time.perf_counter() - t0)
            except (AssertionError, RuntimeError, ValueError, IndexError) as e:
                bad += 1
                row = {"job_id": j["job_id"], "error": f"{type(e).__name__}: {str(e)[:200]}"}
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
            h.flush()
    print(f"[further-analyses] longllmlingua_aae LL shard {i}/{n}: {len(jobs)} compressions, {bad} failed, {len(done)} already done")


def question_aware_ll(st) -> dict:
    """question_aware's LL compressions (shards, as question_aware's own merge) and R."""
    out = {r["job_id"]: r for r in G._load(st, "question_aware", ("LL", "R")).values()}
    if not out:
        raise SystemExit("question_aware compressions missing")
    return out


def step_longllmlingua_aae_collect(st, cfg) -> None:
    from dialect_compression.compress import random_control
    from dialect_compression.generate import squad_prompt

    RC.once(st, "prompts_longllmlingua_aae.jsonl")
    jobs = read_jsonl(st.p(OUT, "compress", "jobs_longllmlingua_aae_LL.jsonl"))
    rows = {}
    for f in sorted(st.p(OUT, "compress", "LL").glob("shard_*.jsonl")):
        for r in read_jsonl(f):
            rows[r["job_id"]] = r                      # a later row (a retry) replaces an earlier failure
    miss = [j["job_id"] for j in jobs if j["job_id"] not in rows]
    bad = [r for r in rows.values() if "error" in r or r.get("compressed") is None]
    if miss or bad:
        raise SystemExit(f"longllmlingua_aae: {len(miss)} compressions missing (re-run that shard) and {len(bad)} failed; e.g. {miss[:2]} "
                         f"{[(r['job_id'], r.get('error')) for r in bad[:3]]}")
    ll = {j["job_id"]: rows[j["job_id"]] for j in jobs}
    rnd = random_control([{**j, "job_id": ll_key(j["pos"], "A", "RLL"), "compressor": "RLL", "match_key": j["job_id"]} for j in jobs], ll)
    write_jsonl(st.p(OUT, "compress", "longllmlingua_aae_LL.jsonl"), list(ll.values()))
    write_jsonl(st.p(OUT, "compress", "longllmlingua_aae_RLL.jsonl"), rnd)
    question_aware = question_aware_ll(st)
    qpos = [j["pos"] for j in jobs]
    absent = [ll_key(q, "S", c) for q in qpos for c in longllmlingua_aae_C if ll_key(q, "S", c) not in question_aware]
    if absent:
        raise SystemExit(f"longllmlingua_aae: {len(absent)} saved question_aware compressions missing, e.g. {absent[:3]}")
    ref = {**question_aware, **ll}
    chk = {"AAVE": RB.keep_check(rnd, ll),
           "SAE": RB.keep_check([{"compressed": question_aware[ll_key(q, "S", "RLL")]["compressed"], "match_key": ll_key(q, "S", "LL")} for q in qpos], ref)}
    for k, v in chk.items():
        RC.require_equal_counts(f"longllmlingua_aae RLL {k}", v)
    items, rendered = st.items(), st.rendered()
    text = {**{k: v["compressed"] for k, v in ref.items()}, **{r["job_id"]: r["compressed"] for r in rnd}}
    ppos, pr = RC.qmap_of(items), []
    for q in qpos:
        for g, c in (("A", "LL"), ("S", "RLL"), ("A", "RLL")):
            if text.get(ll_key(q, g, c)) is not None:
                pr.append({"pid": f"longllmlingua_aae:{q}:{g}:{c}", "qpos": q, "ppos": ppos[q], "rendering": g, "condition": c,
                           "prompt": squad_prompt(text[ll_key(q, g, c)], G.question_text(items, rendered, q, g))})
    write_jsonl(st.p(OUT, "prompts_longllmlingua_aae.jsonl"), pr)
    kr = lambda d, g: float(np.mean([d[ll_key(q, g, "LL")]["achieved_keep_rate"] for q in qpos]))   # noqa: E731
    info = {"questions": len(qpos), "prompts_per_model": len(pr), "keep_checks": chk, "words_kept_by_LL": {"SAE": kr(question_aware, "S"), "AAVE": kr(ll, "A")}}
    write_json(st.p(OUT, "results", "prepare_longllmlingua_aae.json"), info)
    print(f"[further-analyses] longllmlingua_aae: {info}")


def longllmlingua_aae_answers(st, models, drop: bool) -> dict:
    passage_only, out = RC.saved_answers(st, models, own_length_random=False, drop=drop), {}
    question_aware_p = None if drop else read_jsonl(st.p("question_aware", "prompts.jsonl"))
    for m in models:
        a = {k: v for k, v in passage_only[m].items() if k[2] == "U"}
        question_aware = G.answer_map(G.answers_of(st, "question_aware", m, question_aware_p, drop_length_stops=drop), "question_aware")
        a.update({k: v for k, v in question_aware.items() if k[1:] == ("S", "LL")})
        a.update(RC.new_answers(st, OUT, "longllmlingua_aae", m, drop))
        out[m] = a
    return out


def check_question_aware(st, cfg, items, question_aware: dict, models) -> dict:
    """Recompute question_aware's analysis from the saved answers; stops unless it equals question_aware.json."""
    rep = read_json(st.p("question_aware", "results", "question_aware.json"))
    question_aware_p = read_jsonl(st.p("question_aware", "prompts.jsonl"))
    got = G.question_aware_analysis(items, question_aware, cfg, {m: G.answer_map(G.answers_of(st, "question_aware", m, question_aware_p), "question_aware") for m in models},
                        RC.saved_answers(st, models, own_length_random=False))
    RA.check("longllmlingua_aae: question_aware delta_a LL", got["LL"]["delta_a"], rep["LL"]["delta_a"])
    for k, v in rep["arm_b_accuracy"].items():
        RA.check(f"longllmlingua_aae: question_aware {k}", got["arm_b_accuracy"][k]["estimate"], v["estimate"])
    return rep


def step_longllmlingua_aae_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    models, items = cfg["generate"]["main_models"], st.items()
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    question_aware = question_aware_ll(st)
    rep = check_question_aware(st, cfg, items, question_aware, models)
    res = {"status": "exploratory, added on 8 December 2026; outside every Holm family", "prepare": read_json(st.p(OUT, "results", "prepare_longllmlingua_aae.json")),
           "question_aware_all_questions": {"delta_a": {c: {k: rep[c][k] for k in ("delta_a", "ci95", "n")} for c in ("LL", "R")}, "answers": rep["arm_b_accuracy"]}}
    for drop, part in ((False, "all_answers"), (True, "without_length_stops")):
        ans = longllmlingua_aae_answers(st, models, drop)
        cells = {}
        for m in models:
            for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
                it = {c: fn(qs, ans[m], "A", c) for c in longllmlingua_aae_C}
                for c in longllmlingua_aae_C:
                    cells[f"{name}|{m}|{c}"] = RB.cell(it[c], qmap, B, seed)
                cells[f"{name}|{m}|LL-RLL"] = RC.diff_cell(it["LL"], it["RLL"], qmap, B, seed)
        res[part] = cells
        if not drop:
            full = ans
    text = {k: v["compressed"] for k, v in question_aware.items()}
    for c in longllmlingua_aae_C:
        text.update({r["job_id"]: r["compressed"] for r in RA.stream(st.p(OUT, "compress", f"longllmlingua_aae_{c}.jsonl"))})
    lv, raw = RC.level_cells(qs, full, [(g, c) for g in ("S", "A") for c in longllmlingua_aae_C], lambda q, g, c: text[ll_key(q["pos"], g, c)], qmap, B, seed)
    gap = {c: {k: raw[("gold", "S", c)][k] - raw[("gold", "A", c)][k] for k in raw[("gold", "S", c)]} for c in longllmlingua_aae_C}
    lv["gold_SAE_minus_AAVE"] = {**{c: RB.cell(gap[c], qmap, B, seed) for c in longllmlingua_aae_C}, "LL-RLL": RC.diff_cell(gap["LL"], gap["RLL"], qmap, B, seed)}
    lv["minus_random"] = {f"{m}|{g}|{k}": RC.diff_cell(raw[(m, k, g, "LL")], raw[(m, k, g, "RLL")], qmap, B, seed)
                          for m in models for g in ("S", "A") for k in ("EM", "F1", "flip")}
    res["levels"] = lv
    write_json(st.p(OUT, "results", "longllmlingua_aae.json"), res)
    report_longllmlingua_aae(st, cfg, res)


# ---------------------------------------------------------------- generation, held-out check, reports

def step_generate(st, cfg, which: str, model: str, n: int) -> None:
    from dialect_compression.generate import run

    if which == "redial_reasoning":
        cfg = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["redial"]["max_tokens"]}})
    elif which != "longllmlingua_aae":
        raise SystemExit("set must be redial_reasoning or longllmlingua_aae")
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(OUT, f"prompts_{which}.jsonl")), i, n), model, cfg, out_path=st.p(OUT, "gen", which, model, f"shard_{i:03d}.jsonl"))
    print(f"[further-analyses] {which} {model} shard {i}/{n}: {len(rows) - 1} new answers")


def heldout(paras: list[dict], last_used: int) -> dict:
    """Articles of the train split with no paragraph at positions 0..last_used of the seed-86 shuffle of the paragraphs
    with at least two questions."""
    eligible = [p for p in paras if len(p["questions"]) >= 2]
    used = [eligible[i] for i in np.random.default_rng(86).permutation(len(eligible))[:last_used + 1]]
    nums, titles = {p["pnum"] for p in used}, {p["title"] for p in used}
    free = [p for p in paras if p["title"] not in titles]
    unused = [p for p in paras if p["pnum"] not in nums]
    return {"articles": len({p["title"] for p in paras}), "paragraphs": len(paras), "questions": sum(len(p["questions"]) for p in paras),
            "used_paragraphs": len(nums), "unused_paragraphs": len(unused), "unused_questions": sum(len(p["questions"]) for p in unused),
            "heldout_articles": len({p["title"] for p in free}), "heldout_paragraphs": len(free),
            "heldout_questions": sum(len(p["questions"]) for p in free), "heldout_titles": sorted({p["title"] for p in free})}


def step_heldout(st, cfg) -> None:
    from dialect_compression.data import load_squad

    train, val = load_squad(cfg, split="train"), load_squad(cfg, split="validation")
    r = heldout(train, cfg["setup_check"]["train_positions"][1])
    r["heldout_titles_also_in_validation"] = sorted(set(r["heldout_titles"]) & {p["title"] for p in val})
    ctx = {p["context"] for p in val}
    r["heldout_paragraphs_also_in_validation"] = sum(p["context"] in ctx for p in train if p["title"] in set(r["heldout_titles"]))
    r["revision"] = cfg["data"]["squad"]["revision"]
    write_json(st.p(OUT, "results", "heldout_articles.json"), r)
    print("[further-analyses] held-out SQuAD train: " + json.dumps({k: v for k, v in r.items() if k != "heldout_titles"}))


def report_redial_reasoning(st, cfg, res: dict) -> None:
    cm = [f"{c}-{rc}" for c, rc in redial_reasoning_CMP]
    L = [f"Prepare: {res['prepare']}", "", "Pairs resampled. Integrated reasoning: ReDial's own extraction and grading; math and logic: the saved redial scoring.", "",
         "Marker survival on the integrated problems (saved redial): " + "; ".join(f"{c} {RB.fmt((v or {}).get('delta_s'))}" for c, v in res["retention_integrated"].items()), ""]
    for n, r in res["parts"].items():
        L += [f"## {n.replace('_', ' ')} ({r['pairs']} pairs)", "", "Flip difference (phi, AAVE minus original) and gap change (gamma, original minus AAVE):", ""]
        L += RC.table(["Measure", "Model", *redial_reasoning_C[1:], *cm], [[k, m] + [RB.fmt(r[k][f"{m}|{x}"]) for x in [*redial_reasoning_C[1:], *cm]]
                                                          for k in ("phi", "gamma") for m in cfg["redial"]["models"]])
        L += ["Accuracy / flip rate:", ""]
        L += RC.table(["Model", "Form", *redial_reasoning_C], [[m, redial.FORM_NAME[g]] + [" / ".join(RC.f3(r["levels"][f"{m}|{g}|{c}"].get(k)) for k in (("accuracy",) if c == "U" else ("accuracy", "flip")))
                      for c in redial_reasoning_C] for m in cfg["redial"]["models"] for g in redial.FORMS])
        L += ["Accuracy, compressor minus own-length random:", ""]
        L += RC.table(["Model", "Form", *cm], [[m, redial.FORM_NAME[g]] + [RB.fmt(r["acc_minus_random"][f"{m}|{g}|{x}"]) for x in cm] for m in cfg["redial"]["models"] for g in redial.FORMS])
    pc = lambda x: "n/a" if x is None else f"{x:.1%}"   # noqa: E731
    f = res["parts"]["integrated"]["format"]
    L += ["## Integrated reasoning: no answer tags / answer not readable as a duration / stopped by the token limit", ""]
    L += RC.table(["Model", "Form", *redial_reasoning_C], [[m, redial.FORM_NAME[g]] + [" / ".join(pc(f[f"{m}|{g}|{c}"][k]) for k in ("none", "unread", "length_stops")) for c in redial_reasoning_C]
                                          for m in cfg["redial"]["models"] for g in redial.FORMS])
    RC.save_report(st, cfg, "robustness_redial_reasoning_report.md", "Robustness redial_reasoning: ReDial integrated reasoning", L)


def report_longllmlingua_aae(st, cfg, res: dict) -> None:
    models = cfg["generate"]["main_models"]
    xs = (*longllmlingua_aae_C, "LL-RLL")
    L = [f"Prepare: {res['prepare']}", "", "SAE side: SAE passage and question (saved question_aware LL). AAVE side: AAVE passage and question. RLL: random deletion of LL's own length.", ""]
    for part in ("all_answers", "without_length_stops"):
        L += [f"## Flip difference (phi) and gap change (gamma), {part.replace('_', ' ')}", ""]
        L += RC.table(["Measure", "Model", *xs], [[k, m] + [RB.fmt(res[part][f"{k}|{m}|{x}"]) for x in xs] for k in ("phi", "gamma") for m in models])
    lv = res["levels"]
    cols = [(g, c) for g in ("S", "A") for c in longllmlingua_aae_C]
    L += [f"## EM / F1 / flip rate on {lv['questions']} common questions", ""]
    L += RC.table(["Model", *(f"{RC.VN[g]} {c}" for g, c in cols)], [[m] + [" / ".join(RC.f3(lv["cells"][f"{m}|{g}|{c}"][k]) for k in ("EM", "F1", "flip")) for g, c in cols] for m in models])
    L += ["LL minus RLL:", ""]
    L += RC.table(["Model", "Variety", "EM", "F1", "flip rate"], [[m, RC.VN[g]] + [RB.fmt(lv["minus_random"][f"{m}|{g}|{k}"]) for k in ("EM", "F1", "flip")] for m in models for g in ("S", "A")])
    L += ["Gold-answer survival: " + "; ".join(f"{RC.VN[g]} {c} {RC.f3(lv['gold_survival'][f'{g}|{c}'])}" for g, c in cols) + ".", "",
          "Gold-answer survival, SAE minus AAVE: " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in lv["gold_SAE_minus_AAVE"].items()) + ".", "",
          "For reference, question_aware (SAE passage in both, AAVE question only; all questions): " +
          "; ".join(f"{k} {RB.fmt(v)}" for k, v in sorted(res["question_aware_all_questions"]["answers"].items())) + ".", ""]
    RC.save_report(st, cfg, "robustness_longllmlingua_aae_report.md", "Robustness longllmlingua_aae: LongLLMLingua with AAVE passages and AAVE questions", L)


def main() -> None:
    a = sys.argv[1:]
    if a[:1] == ["nshards"] and len(a) == 3:
        print(SHARDS[a[1]][a[2]])
        return
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    steps = {("prepare", "redial_reasoning"): step_redial_reasoning_prepare, ("analyze", "redial_reasoning"): step_redial_reasoning_analyze, ("jobs", "longllmlingua_aae"): step_longllmlingua_aae_jobs, ("collect", "longllmlingua_aae"): step_longllmlingua_aae_collect,
             ("analyze", "longllmlingua_aae"): step_longllmlingua_aae_analyze, ("heldout-check",): step_heldout}
    if tuple(a) in steps:
        steps[tuple(a)](st, cfg)
    elif a[:2] == ["compress", "longllmlingua_aae"] and len(a) == 3:
        step_longllmlingua_aae_compress(st, cfg, int(a[2]))
    elif a[:1] == ["generate"] and len(a) == 4:
        step_generate(st, cfg, a[1], a[2], int(a[3]))
    else:
        raise SystemExit("usage: further_analyses_redial_longllmlingua.py prepare redial_reasoning | analyze redial_reasoning | jobs longllmlingua_aae | compress longllmlingua_aae <n> | collect longllmlingua_aae | analyze longllmlingua_aae | "
                         "generate <redial_reasoning|longllmlingua_aae> <model> <n> | nshards <set> <model> | heldout-check")


if __name__ == "__main__":
    sys.exit(main())
