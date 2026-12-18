"""Indian English answers. Outside every Holm family;
no tests; 95% intervals only. There is no human audit of the Indian English rendering (passages or questions).

indian_english rendered the SQuAD validation passages into Indian English (rendering C, Multi-VALUE IndianDialect with its feature subset)
and compressed them, but rendered no questions. This script:

  1. renders the questions into Indian English exactly as rendering_audit rendered the AAVE questions (whole question, quotation protection,
     no length check), with rendering_audit's question seeds (set_seed(86 + 100,000 + question)): only the questions whose Indian English
     passage is usable and contains a gold answer (normalised substring);
  2. builds the Indian English primary set: those questions with a usable rendered question;
  3. answers, at keep rate 0.5, with llama8b to gemma9b and passage_only's prompt: the Indian English passage with the Indian English question under
     U, L1, L2, SC and R (indian_english's compressions; R is matched to L2) and random deletion of L1's and SC's own length (RL1, RSC:
     robustness own_length_random's rule, on indian_english's outputs). The SAE side is the saved SAE answers (passage_only and own_length_random); for primary-set questions
     outside the AAVE primary set, own_length_random has no SAE answers for RL1 and RSC, so those SAE prompts are added here (own_length_random's texts);
  4. reports per model: flip difference and gap change (Indian English minus SAE) for L1, L2, SC, R, RL1, RSC and each
     compressor minus its own-length random deletion (L1 - RL1, L2 - R, SC - RSC); EM, F1 and flip rate per condition;
     gold-answer survival.

Steps (run through run_main.sh indian_english-ans <step>):
  items                (env-stats)   question jobs
  render <N> [task]    (env-render, CPU array)   resumes
  render-collect       (env-stats)
  prepare              (env-stats)   random deletions and prompts (runs once)
  generate <M> <n>     (env-gen, GPU)
  analyze              (env-stats)
Reads runs/rendering_audit, runs/retention, runs/passage_only, runs/indian_english, runs/length_matched_controls. Writes only under runs/indian_english_answers/.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import metrics as M  # noqa: E402
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.score import answer_survives  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

OUT, INDIAN_ENGLISH = "indian_english_answers", "indian_english"
RHO = 0.5
OWN = {"RL1": "L1", "RSC": "SC"}                  # random deletion of the compressor's own length (own_length_random's rule)
CONDS = ("L1", "L2", "SC", "R", "RL1", "RSC")
CMP = (("L1", "RL1"), ("L2", "R"), ("SC", "RSC"))
SAE_ADDED = ("RL1", "RSC")                        # SAE conditions own_length_random answered only for the AAVE primary set


def dialect(cfg) -> tuple[str, str]:
    return cfg["indian_english"]["dialect"], cfg["indian_english"]["dialect_class"]


def passage_c(indian_english_r: dict, pos: int, d: str) -> str | None:
    r = indian_english_r.get(f"passage:{pos}:{d}")
    return r["text"] if r and r.get("ok") else None


# ---------------------------------------------------------------- 1. questions to render

def question_jobs(items: dict, indian_english_r: dict, cfg) -> list[dict]:
    d, cls = dialect(cfg)
    off = cfg["render"]["k_offsets"]["squad_question"]
    out = []
    for q in items["questions"]:
        p = passage_c(indian_english_r, q["ppos"], d)
        if p is None or not answer_survives(q["answers"], p):
            continue
        out.append({"job_id": f"question:{q['pos']}:{d}", "kind": "question", "pos": q["pos"], "k": off + q["pos"],
                    "dialect": d, "dialect_class": cls, "text": q["question"]})
    return out


def step_items(st, cfg) -> None:
    f = st.p(OUT, "render", "jobs.jsonl")
    if f.exists():
        raise SystemExit(f"{f} exists; the jobs are built once")
    jobs = question_jobs(st.items(), read_json(st.p(INDIAN_ENGLISH, "render", "rendered.json")), cfg)
    write_jsonl(f, jobs)
    print(f"[indian_english-ans] {len(jobs)} questions to render into {dialect(cfg)[1]} (usable passage with a gold answer)")


def step_render(st, cfg, task: int, n: int) -> None:
    from dialect_compression.render import disabled_for, make_dialect, render_job

    f = st.p(OUT, "render", "shards", f"shard_{task:03d}.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["job_id"] for r in read_jsonl(f)} if f.exists() else set()
    jobs = [j for j in shard(read_jsonl(st.p(OUT, "render", "jobs.jsonl")), task, n) if j["job_id"] not in done]
    bad = 0
    if jobs:
        cls = jobs[0]["dialect_class"]
        dd = make_dialect(cls, cfg["render"]["morphosyntax"], disabled_for(cfg, cls))
        with f.open("a", encoding="utf-8") as h:
            for j in jobs:
                r = {k: j[k] for k in ("job_id", "kind", "pos", "k", "dialect")} | render_job(dd, j, cfg["render"])
                bad += not r["ok"]
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
                h.flush()
    print(f"[indian_english-ans] render task {task}/{n}: {len(jobs)} questions, {bad} not usable, {len(done)} already done")


# ---------------------------------------------------------------- 2. primary set

def primary_c(items: dict, rendered: dict, d: str) -> list[int]:
    """Questions with a usable Indian English passage that contains a gold answer and a usable Indian English question."""
    out = []
    for q in items["questions"]:
        p, qr = rendered.get(f"passage:{q['ppos']}:{d}"), rendered.get(f"question:{q['pos']}:{d}")
        if p and p.get("ok") and qr and qr.get("ok") and answer_survives(q["answers"], p["text"]):
            out.append(q["pos"])
    return out


def combined(st, cfg) -> dict:
    """rendering_audit's renderings (SAE questions are read from items) plus indian_english's Indian English passages and the new questions."""
    return {**st.rendered(), **read_json(st.p(INDIAN_ENGLISH, "render", "rendered.json")), **read_json(st.p(OUT, "render", "rendered.json"))}


def step_render_collect(st, cfg) -> None:
    rows = {r["job_id"]: r for f in sorted(st.p(OUT, "render", "shards").glob("shard_*.jsonl")) for r in read_jsonl(f)}
    miss = [j["job_id"] for j in read_jsonl(st.p(OUT, "render", "jobs.jsonl")) if j["job_id"] not in rows]
    if miss:
        raise SystemExit(f"{len(miss)} question renderings missing, e.g. {miss[:3]}; re-run the render step (it resumes)")
    write_json(st.p(OUT, "render", "rendered.json"), rows)
    d, _ = dialect(cfg)
    prim = primary_c(st.items(), combined(st, cfg), d)
    aave = set(read_json(st.p("passage_only", "sets.json"))["primary"])
    changed = sum(r.get("ok") and r["text"].strip() != st.items()["questions"][r["pos"]]["question"].strip() for r in rows.values())
    info = {"questions_rendered": len(rows), "not_usable": sum(not r["ok"] for r in rows.values()), "changed_by_rules": int(changed),
            "primary": len(prim), "primary_also_in_aave_primary": len(set(prim) & aave), "seconds": sum(r.get("seconds") or 0 for r in rows.values())}
    write_json(st.p(OUT, "sets.json"), {"primary": prim})
    write_json(st.p(OUT, "results", "rendering.json"), info)
    print(f"[indian_english-ans] {info}")


# ---------------------------------------------------------------- 3. random deletions and prompts

def load_indian_english(st) -> dict:
    out = {}
    for c in ("L1", "L2", "SC", "R"):
        for r in read_jsonl(st.p(INDIAN_ENGLISH, "compress", f"{c}.jsonl")):
            if r.get("rho") == RHO:
                out[r["job_id"]] = r
    return out


def sae_added(prim: list[int], aave_primary: set) -> list[int]:
    """Primary-set questions for which own_length_random has no SAE answers under RL1 and RSC."""
    return [q for q in prim if q not in aave_primary]


def step_prepare(st, cfg) -> None:
    from dialect_compression.study import text_units

    if st.p(OUT, "prompts_all.jsonl").exists():
        raise SystemExit("prompts exist; prepare runs once")
    d, _ = dialect(cfg)
    items, rendered = st.items(), combined(st, cfg)
    prim = read_json(st.p(OUT, "sets.json"))["primary"]
    comp = load_indian_english(st)
    off = cfg["render"]["k_offsets"]["squad_passage"]
    units = [{"corpus": "squad", "pos": p["pos"], "rendering": d, "text": t, "k_text": off + p["pos"]}
             for p in items["passages"] for t in [passage_c(rendered, p["pos"], d)] if t is not None]
    checks = {}
    for cond, ref in OWN.items():
        jobs = [{**u, "job_id": f"squad:{u['pos']}:{d}:{cond}:{RHO}", "compressor": cond, "rho": RHO, "match_key": f"squad:{u['pos']}:{d}:{ref}:{RHO}"} for u in units]
        miss = [j["match_key"] for j in jobs if j["match_key"] not in comp]
        if miss:
            raise SystemExit(f"{len(miss)} indian_english {ref} records missing, e.g. {miss[:3]}")
        rows = RB.matched_random(jobs, comp, False)
        checks[cond] = RB.keep_check(rows, comp)
        RC.require_equal_counts(f"Indian English {cond}", checks[cond])
        write_jsonl(st.p(OUT, "compress", f"{cond}.jsonl"), rows)
        comp.update({r["job_id"]: r for r in rows})
    checks["R"] = RB.keep_check([{"compressed": comp[f"squad:{u['pos']}:{d}:R:{RHO}"]["compressed"], "match_key": f"squad:{u['pos']}:{d}:L2:{RHO}"} for u in units
                                 if comp.get(f"squad:{u['pos']}:{d}:R:{RHO}", {}).get("compressed") is not None], comp)
    RC.require_equal_counts("Indian English saved R", checks["R"])
    tx = [(d, "U", lambda p: passage_c(rendered, p, d))]
    tx += [(d, c, lambda p, c=c: (comp.get(f"squad:{p}:{d}:{c}:{RHO}") or {}).get("compressed")) for c in CONDS]
    pr = RC.prompt_rows(OUT, items, rendered, prim, tx)
    # SAE prompts own_length_random never answered: RL1 and RSC for primary-set questions outside the AAVE primary set (own_length_random's texts)
    own_length_random = {r["job_id"]: r for c in SAE_ADDED for r in read_jsonl(st.p("length_matched_controls", "compress", f"squad_{c}.jsonl"))}
    extra = sae_added(prim, set(read_json(st.p("passage_only", "sets.json"))["primary"]))
    pr += RC.prompt_rows(OUT, items, rendered, extra, [("S", c, lambda p, c=c: (own_length_random.get(f"squad:{p}:S:{c}:{RHO}") or {}).get("compressed")) for c in SAE_ADDED])
    write_jsonl(st.p(OUT, "prompts_all.jsonl"), pr)
    info = {"primary": len(prim), "prompts_per_model": len(pr), "sae_prompts_added": len(pr) - sum(p["rendering"] == d for p in pr),
            "questions_with_added_sae": len(extra), "keep_checks": checks}
    write_json(st.p(OUT, "results", "prepare.json"), info)
    print(f"[indian_english-ans] {info}")


def step_generate(st, cfg, model: str, n: int) -> None:
    from dialect_compression.generate import run

    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(OUT, "prompts_all.jsonl")), i, n), model, cfg, out_path=st.p(OUT, "gen", "all", model, f"shard_{i:03d}.jsonl"))
    print(f"[indian_english-ans] {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- 4. analysis

def step_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    d, cls = dialect(cfg)
    models = cfg["generate"]["main_models"]
    items, rendered = st.items(), combined(st, cfg)
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p(OUT, "sets.json"))["primary"]]
    base = RC.saved_answers(st, models)          # passage_only (all questions) and own_length_random (AAVE primary set)
    res = {"status": "exploratory, added on 12 December 2026; outside every Holm family; no human audit of the rendering",
           "dialect": cls, "prepare": read_json(st.p(OUT, "results", "prepare.json")),
           "rendering": read_json(st.p(OUT, "results", "rendering.json")), "cells": {}}
    answers = {}
    for m in models:
        a = {k: v for k, v in base[m].items() if k[1] == "S"}
        a.update(RC.new_answers(st, OUT, "all", m))
        answers[m] = a
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, d, c) for c in CONDS}
            for c in CONDS:
                res["cells"][f"{name}|{m}|{c}"] = RC_no_p(RB.cell(it[c], qmap, B, seed))
            for c, rc in CMP:
                res["cells"][f"{name}|{m}|{c}-{rc}"] = RC_no_p(RC.diff_cell(it[c], it[rc], qmap, B, seed))
    texts = [(g, c) for g in ("S", d) for c in CONDS]

    def text_of(q, g, c):
        if g == "S":
            r = read_retention_or_own_length_random(st, c).get(f"squad:{q['ppos']}:S:{c}:{RHO}")
        else:
            r = comp_c(st, d).get(f"squad:{q['ppos']}:{d}:{c}:{RHO}")
        return (r or {}).get("compressed")

    # RC.level_cells keeps the questions with U answers under ("S", "U") and ("A", "U"); here the dialect's U stands in for "A"
    lv_answers = {m: {**a, **{(k[0], "A", "U"): v for k, v in a.items() if k[1] == d and k[2] == "U"}} for m, a in answers.items()}
    lv, _ = RC.level_cells(qs, lv_answers, texts, text_of, qmap, B, seed)
    res["levels"] = lv
    write_json(st.p(OUT, "results", "indian_english_answers.json"), res)
    report(st, cfg, res, models, d)


_CACHE: dict = {}


def read_retention_or_own_length_random(st, c: str) -> dict:
    if c not in _CACHE:
        if c in SAE_ADDED:
            _CACHE[c] = {r["job_id"]: r for r in read_jsonl(st.p("length_matched_controls", "compress", f"squad_{c}.jsonl"))}
        else:
            _CACHE[c] = RC.load_retention(st, (c,), (RHO,))
    return _CACHE[c]


def comp_c(st, d: str) -> dict:
    if "C" not in _CACHE:
        x = load_indian_english(st)
        for c in OWN:
            x.update({r["job_id"]: r for r in read_jsonl(st.p(OUT, "compress", f"{c}.jsonl"))})
        _CACHE["C"] = x
    return _CACHE["C"]


def RC_no_p(c: dict) -> dict:     # noqa: N802 - exploratory cells carry no p-value
    return {k: v for k, v in c.items() if k != "p"}


def report(st, cfg, res, models, d) -> None:
    L = ["# Indian English answers (exploratory; no tests; no human audit of the rendering)", "",
         f"Config SHA-256: `{cfg.hash}`. Rendering {d} = {res['dialect']}. Keep rate 0.5. Rendering: {res['rendering']}. Prepare: {res['prepare']}.",
         "Flip difference (phi) and gap change (gamma): Indian English minus SAE; 95% paired cluster-bootstrap intervals (clusters = paragraphs).", ""]
    cols = [*CONDS, *(f"{c}-{rc}" for c, rc in CMP)]
    L += RC.table(["Measure", "Model", *cols], [[n, m, *(RB.fmt(res["cells"][f"{n}|{m}|{c}"]) for c in cols)] for n in ("phi", "gamma") for m in models])
    lv = res["levels"]
    L += [f"EM / F1 / flip rate on {lv['questions']} common questions:", ""]
    texts = [(g, c) for g in ("S", d) for c in CONDS]
    L += RC.table(["Model", *(f"{g} {c}" for g, c in texts)], [[m] + [" / ".join(RC.f3(lv["cells"][f"{m}|{g}|{c}"][k]) for k in ("EM", "F1", "flip")) for g, c in texts] for m in models])
    L += ["Gold-answer survival: " + "; ".join(f"{g} {c} {RC.f3(lv['gold_survival'][f'{g}|{c}'])}" for g, c in texts), ""]
    p = st.p(OUT, "report", "indian_english_answers_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[indian_english-ans] report -> {p}")


STEPS = {"items": step_items, "render-collect": step_render_collect, "prepare": step_prepare, "analyze": step_analyze}


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if len(a) == 1 and a[0] in STEPS:
        STEPS[a[0]](st, cfg)
    elif a[:1] == ["render"] and len(a) == 2:
        step_render(st, cfg, int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")), int(a[1]))
    elif a[:1] == ["render"] and len(a) == 3:
        step_render(st, cfg, int(a[2]), int(a[1]))
    elif a[:1] == ["generate"] and len(a) == 3:
        step_generate(st, cfg, a[1], int(a[2]))
    else:
        raise SystemExit(f"usage: indian_english_answers.py {' | '.join(STEPS)} | render <ntasks> [task] | generate <model> <nshards>")


if __name__ == "__main__":
    sys.exit(main())
