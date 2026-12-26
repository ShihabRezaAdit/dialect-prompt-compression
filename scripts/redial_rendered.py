"""ReDial: answers on rule-rendered versus speaker-written AAVE for the same problems. Exploratory: no confirmatory test, every result reported.

Data: the 662 math and logic pairs of the main ReDial answer analysis (runs/redial/items.json, the pinned revision in
configs/main.yaml redial.revision, its checksum checked). The original (SAE) problem text of each pair is rendered into AAVE
with rendering_audit's rules (Multi-VALUE AAVE, the 100-feature subset, quotation protection, fallbacks, length check at 1.3 x the SAE
segment), one problem segment at a time, seed set_seed(86 + k) with k = 4,000,000 + 10 x pair + segment (used by nothing
else). The template text is never rendered or compressed: the rendered problem segments go inside ReDial's own AAVE
template, the exact template text of the speaker-written item, so rendered and speaker-written AAVE differ only in the
problem text. A pair is unusable if any of its segments failed to render, failed the length check, or changed a number or
a math or logic symbol (SYMBOLS); counts by reason are reported. The usable pairs are the comparison set.

Conditions on rendered AAVE (form label "RA"): no compression (U), Selective Context at 0.5 (SC, each problem segment
compressed separately, as in redial) and random deletion of SC's own length at 0.5 (RSC, segment by segment, R's seed rule with
variety "A" and redial's k_text, so each rendered segment uses the random stream of its speaker-written segment). llama8b to gemma9b, redial's
prompt, temperature 0, at most 1,024 new tokens, seed 86, redial's answer extraction and grading. The SAE ("S") and
speaker-written AAVE ("A") answers are reused: U and SC from runs/redial/gen/<M>/, RSC from runs/length_matched_controls/gen/redial/<M>/
(every shard of each model is read; a missing answer for any comparison pair stops the analysis).

Measures per model (paired by problem pair, 95% intervals, paired bootstrap over pairs, 2,000 resamples, seed 86): flip
difference AAVE minus SAE under SC and under RSC, for rendered and for speaker-written AAVE; SC's excess over RSC for each;
rendered minus speaker-written for the SC flip difference and for the excess.

Steps (run_main.sh redial-rendered-*), each writing only under runs/redial_rendered/ (runs/redial_rendered_TRIAL/ with
redial_rendered_TRIAL=1: the first 20 of the 662 pairs, llama8b only, not analysed for the paper):
  prepare            (env-stats, login node)  the pairs, the template check and the render jobs (runs once; the plan must be committed)
  render <N> [task]  (env-render, CPU)        resumes
  render-collect     (env-stats)              usable rule and the SC jobs
  compress [n]       (env-sc, GPU)            SC at 0.5 (shard = SLURM_ARRAY_TASK_ID); resumes
  prompts            (env-stats)              RSC and the prompts (runs once)
  generate <M> [n]   (env-gen, GPU)           resumes
  analyze            (env-stats)              only when every answer exists
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exploratory"))
import heldout as H  # noqa: E402
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import config as C  # noqa: E402
from dialect_compression import redial  # noqa: E402
from dialect_compression.config import Config, load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

TRIAL = os.environ.get("redial_rendered_TRIAL") == "1"
EXP = "redial_rendered_TRIAL" if TRIAL else "redial_rendered"
N_PAIRS, N_TRIAL = 662, 20
EXPECT_TASKS = {"math": 300, "logic": 362}
RHO = 0.5
K_RENDER = 4_000_000                       # rendering seeds 86 + K_RENDER + 10 x pair + segment (used by nothing else)
RA = "RA"                                  # form label of rendered AAVE in job ids, prompts and answers
CONDS = ("U", "SC", "RSC")
FORMS = ("S", "A", RA)
MODELS = ("llama8b",) if TRIAL else ("llama8b", "qwen14b", "mistral7b", "gemma9b")
# numbers (digits with internal . or ,) and math or logic symbols; their sequence must not change in a rendered segment
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
SYMBOLS = set("+-\u2212\u00d7\u00f7*/=<>\u2264\u2265\u2260^%$\u20ac\u00a3()[]{}|&~\u00ac\u2227\u2228\u2192\u2190\u2194"
              "\u21d2\u21d4\u2200\u2203\u221a\u03c0\u221e\u00b0")
FIXED = ("scripts/redial_rendered.py", "scripts/heldout.py", "scripts/exploratory/length_matched_controls.py", "scripts/exploratory/further_analyses.py")
PLAN = "plan_record_redial_rendered.md"
SECTIONS = H.SECTIONS + ("redial",)


# ---------------------------------------------------------------- the plan is fixed

def state(cfg) -> dict:
    return {"scripts": {f: C.sha256_text((C.ROOT / f).read_text(encoding="utf-8").replace("\r\n", "\n")) for f in FIXED},
            "package": {p.name: C.sha256_text(p.read_text(encoding="utf-8").replace("\r\n", "\n")) for p in sorted(C.PKG_DIR.glob("*.py"))},
            "config": {k: C.stable_hash(cfg[k]) for k in SECTIONS}}


def verify(cfg, committed: bool = False) -> None:
    f = cfg.path("plan_record_dir", PLAN)
    if not f.exists():
        raise SystemExit(f"{f} missing")
    a, b = H.recorded(f), json.loads(json.dumps(state(cfg)))
    if a != b:
        bad = [f"{k}:{x}" for k in b for x in set(a.get(k, {})) | set(b[k]) if a.get(k, {}).get(x) != b[k].get(x)]
        raise SystemExit(f"the rendered-ReDial plan is fixed, but these differ from {PLAN}: {bad}")
    if committed:
        for cmd in (["git", "ls-files", "--error-unmatch", str(f)], ["git", "diff", "--quiet", "HEAD", "--", str(f)]):
            if subprocess.run(cmd, cwd=C.ROOT, capture_output=True).returncode != 0:
                raise SystemExit(f"plan_record/{PLAN} must be committed, without later edits, before the rendered-ReDial experiment starts")


# ---------------------------------------------------------------- the pairs

def select_pairs(redial_items: dict, cfg) -> list[dict]:
    """The math and logic pairs of the main ReDial answer analysis, in item order; stops on any other revision or count."""
    if redial_items.get("revision") != cfg["redial"]["revision"] or redial_items.get("repo") != cfg["redial"]["repo"]:
        raise SystemExit(f"runs/redial/items.json is {redial_items.get('repo')}@{redial_items.get('revision')}, "
                         f"not the pinned {cfg['redial']['repo']}@{cfg['redial']['revision']}")
    pairs = redial_items["pairs"]
    if redial.items_checksum(pairs) != redial_items.get("checksum"):
        raise SystemExit("runs/redial/items.json: the checksum does not match its pairs")
    acc = [p for p in pairs if p["task"] in cfg["redial"]["accuracy_tasks"]]
    by = {t: sum(p["task"] == t for p in acc) for t in EXPECT_TASKS}
    if len(acc) != N_PAIRS or by != EXPECT_TASKS:
        raise SystemExit(f"expected {N_PAIRS} math and logic pairs {EXPECT_TASKS}, found {len(acc)} {by}")
    return acc[:N_TRIAL] if TRIAL else acc


def render_jobs(pairs: list[dict], cfg) -> list[dict]:
    """One job per problem segment of the original (SAE) form; kind 'passage', so the length check applies."""
    cls = cfg["render"]["dialects"]["A"]
    out = []
    for p in pairs:
        for i, seg in enumerate(redial.problem_segments(p, "S")):
            out.append({"job_id": f"redial:{p['pos']}:{i}:{RA}", "kind": "passage", "pos": p["pos"], "segment": i,
                        "k": K_RENDER + 10 * p["pos"] + i, "dialect": "A", "dialect_class": cls, "text": seg})
    return out


def step_prepare(st, cfg) -> None:
    verify(cfg, committed=True)
    if st.p(EXP, "items.json").exists():
        raise SystemExit(f"{st.p(EXP, 'items.json')} exists; prepare runs once")
    f = st.p("redial", "items.json")
    if not f.exists():
        raise SystemExit(f"{f} missing: the main ReDial items are needed")
    pairs = select_pairs(read_json(f), cfg)
    tmpl = redial.check_split(pairs)
    jobs = render_jobs(pairs, cfg)
    write_json(st.p(EXP, "items.json"), {"pairs": pairs, "checksum": redial.items_checksum(pairs), "repo": cfg["redial"]["repo"],
                                         "revision": cfg["redial"]["revision"]})
    write_jsonl(st.p(EXP, "render", "jobs.jsonl"), jobs)
    info = {"pairs": len(pairs), "segments": len(jobs), "templates": tmpl}
    write_json(st.p(EXP, "results", "prepare.json"), info)
    print(f"[redial-rendered] {info}")


def items(st) -> list[dict]:
    f = st.p(EXP, "items.json")
    if not f.exists():
        raise SystemExit(f"{f} missing: run the prepare step first")
    return read_json(f)["pairs"]


# ---------------------------------------------------------------- rendering

def step_render(st, cfg, task: int, n: int) -> None:
    from dialect_compression.render import disabled_for, make_dialect, render_job

    verify(cfg)
    f = st.p(EXP, "render", "shards", f"shard_{task:03d}.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["job_id"] for r in read_jsonl(f)} if f.exists() else set()
    jobs = [j for j in shard(read_jsonl(st.p(EXP, "render", "jobs.jsonl")), task, n) if j["job_id"] not in done]
    bad = 0
    if jobs:
        cls = jobs[0]["dialect_class"]
        d = make_dialect(cls, cfg["render"]["morphosyntax"], disabled_for(cfg, cls))
        with f.open("a", encoding="utf-8") as h:
            for j in jobs:
                r = {k: j[k] for k in ("job_id", "kind", "pos", "segment", "k", "dialect")} | render_job(d, j, cfg["render"])
                bad += not r["ok"]
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
                h.flush()
    print(f"[redial-rendered] render task {task}/{n}: {len(jobs)} segments, {bad} not rendered, {len(done)} already done")


def symbols_kept(sae: str, rendered: str) -> bool:
    """True if the numbers and the math or logic symbols of the SAE segment appear unchanged and in the same order."""
    return NUMBER.findall(sae) == NUMBER.findall(rendered) and \
        [ch for ch in sae if ch in SYMBOLS] == [ch for ch in rendered if ch in SYMBOLS]


def segment_status(sae: str, r: dict | None) -> str:
    """ok, or the reason the segment is unusable: rendering (failed), length (too long) or symbol (a number or symbol changed)."""
    if not r or (not r.get("ok") and r.get("method") != "too_long"):
        return "rendering"
    if not r.get("ok"):
        return "length"
    return "ok" if symbols_kept(sae, r["text"]) else "symbol"


def pair_status(p: dict, rows: dict) -> tuple[str, list[str] | None]:
    """(ok, rendered segments) or (the first reason in the order rendering, length, symbol, None)."""
    segs = redial.problem_segments(p, "S")
    sts = [segment_status(s, rows.get(f"redial:{p['pos']}:{i}:{RA}")) for i, s in enumerate(segs)]
    for reason in ("rendering", "length", "symbol"):
        if reason in sts:
            return reason, None
    return "ok", [rows[f"redial:{p['pos']}:{i}:{RA}"]["text"] for i in range(len(segs))]


def rendered_question(p: dict, segs: list[str]) -> str:
    """The question field: ReDial's AAVE template parts unchanged, its problem segments replaced by `segs` in order."""
    parts = redial.split(p, "A")
    n = sum(prob for _, prob in parts)
    if n != len(segs):
        raise SystemExit(f"ReDial pair {p['pos']}: {len(segs)} rendered segments for {n} problem segments")
    out, i = [], 0
    for t, prob in parts:
        if prob:
            out.append(segs[i])
            i += 1
        else:
            out.append(t)
    return "".join(out)


def sc_job(p: dict, i: int, seg: str, cfg) -> dict:
    return {"job_id": redial.job_key(p["pos"], RA, "SC", RHO, i), "corpus": "redial", "pos": p["pos"], "rendering": "A", "form": RA,
            "segment": i, "compressor": "SC", "rho": RHO, "text": seg, "k_text": cfg["redial"]["k_text_offset"] + 10 * p["pos"] + i,
            "task": p["task"]}


def step_render_collect(st, cfg) -> None:
    verify(cfg)
    rows = {}
    for f in sorted(st.p(EXP, "render", "shards").glob("shard_*.jsonl")):
        for r in read_jsonl(f):
            if r["job_id"] in rows:
                raise SystemExit(f"{r['job_id']} rendered twice")
            rows[r["job_id"]] = r
    jobs = read_jsonl(st.p(EXP, "render", "jobs.jsonl"))
    miss = [j["job_id"] for j in jobs if j["job_id"] not in rows]
    if miss or len(rows) != len(jobs):
        raise SystemExit(f"{len(miss)} renderings missing (e.g. {miss[:3]}) or extra rows; re-run the render step (it resumes)")
    write_json(st.p(EXP, "render", "rendered.json"), rows)
    texts, reasons, seg_reasons = {}, {"rendering": 0, "length": 0, "symbol": 0}, {"rendering": 0, "length": 0, "symbol": 0}
    pairs = items(st)
    for p in pairs:
        for i, s in enumerate(redial.problem_segments(p, "S")):
            x = segment_status(s, rows.get(f"redial:{p['pos']}:{i}:{RA}"))
            if x != "ok":
                seg_reasons[x] += 1
        status, segs = pair_status(p, rows)
        if status != "ok":
            reasons[status] += 1
            continue
        texts[p["pos"]] = {"segments": segs, "question": rendered_question(p, segs)}
    write_json(st.p(EXP, "texts.json"), {str(k): v for k, v in texts.items()})
    sc = [sc_job(p, i, seg, cfg) for p in pairs if p["pos"] in texts for i, seg in enumerate(texts[p["pos"]]["segments"])]
    write_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl"), sc)
    info = {"pairs": len(pairs), "usable": len(texts), "unusable_pairs": reasons, "unusable_segments": seg_reasons,
            "segments": len(jobs), "sc_jobs": len(sc)}
    write_json(st.p(EXP, "results", "rendering.json"), info)
    print(f"[redial-rendered] {info}")


# ---------------------------------------------------------------- compression (saved compressor code, unchanged)

def step_compress(st, cfg, task: int = 0, n: int = 1) -> None:
    from dialect_compression.compress import run_jobs

    verify(cfg)
    d = st.p(EXP, "compress", "SC")
    done = {r["job_id"] for g in d.glob("shard_*.jsonl") for r in read_jsonl(g)} if d.exists() else set()
    jobs = [j for j in shard(read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl")), task, n) if j["job_id"] not in done]
    f = d / f"shard_{task:03d}.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    k = 0
    for i in range(0, len(jobs), 100):          # rows are appended in blocks, so a cut-off task resumes
        rows = run_jobs(jobs[i:i + 100], "SC", cfg)
        with f.open("a", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        k += len(rows)
    print(f"[redial-rendered] SC task {task}/{n}: {k} segments compressed, {len(done)} already done")


def compressed_question(p: dict, cond: str, comp: dict, n_seg: int) -> str | None:
    segs = []
    for i in range(n_seg):
        r = comp.get(redial.job_key(p["pos"], RA, cond, RHO, i))
        if not r or r.get("compressed") is None:
            return None
        segs.append(r["compressed"])
    return rendered_question(p, segs)


def step_prompts(st, cfg) -> None:
    verify(cfg)
    f = st.p(EXP, "prompts.jsonl")
    if f.exists():
        raise SystemExit(f"{f} exists; prompts are built once")
    jobs = read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl"))
    sc = {r["job_id"]: r for g in sorted(st.p(EXP, "compress", "SC").glob("shard_*.jsonl")) for r in read_jsonl(g)}
    miss = [j["job_id"] for j in jobs if j["job_id"] not in sc]
    if miss:
        raise SystemExit(f"{len(miss)} SC segment compressions missing, e.g. {miss[:3]}; re-run the compress step (it resumes)")
    write_jsonl(st.p(EXP, "compress", "SC.jsonl"), [sc[j["job_id"]] for j in jobs])
    rj = [{**j, "job_id": j["job_id"].replace(":SC:", ":RSC:"), "compressor": "RSC", "match_key": j["job_id"]} for j in jobs]
    rnd = RB.matched_random(rj, sc, False)
    chk = RB.keep_check(rnd, sc)
    RC.require_equal_counts("RSC, segment by segment", chk)
    write_jsonl(st.p(EXP, "compress", "RSC.jsonl"), rnd)
    comp = {**sc, **{r["job_id"]: r for r in rnd}}
    texts = {int(k): v for k, v in read_json(st.p(EXP, "texts.json")).items()}
    pr, missing = [], 0
    for p in items(st):
        if p["pos"] not in texts:
            continue
        t = texts[p["pos"]]
        for cond in CONDS:
            q = t["question"] if cond == "U" else compressed_question(p, cond, comp, len(t["segments"]))
            if q is None:
                missing += 1
                continue
            pr.append({"pid": f"{EXP}:{p['pos']}:{RA}:{cond}", "pos": p["pos"], "task": p["task"], "rendering": RA,
                       "condition": cond, "prompt": redial.prompt(q, cfg)})
    if missing:
        raise SystemExit(f"{missing} rendered prompts could not be built (a compression is missing)")
    write_jsonl(f, pr)
    write_json(st.p(EXP, "results", "controls.json"), {"RSC": chk})
    print(f"[redial-rendered] {len(pr)} prompts per model ({len(texts)} pairs x {len(CONDS)} conditions); RSC keep check {chk}")


def step_generate(st, cfg, model: str, n: int = 1) -> None:
    from dialect_compression.generate import run

    verify(cfg)
    if model not in MODELS:
        raise SystemExit(f"model {model} is not one of {MODELS}")
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    g = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["redial"]["max_tokens"]}})
    rows = run(shard(read_jsonl(st.p(EXP, "prompts.jsonl")), i, n), model, g, out_path=st.p(EXP, "gen", model, f"shard_{i:03d}.jsonl"))
    print(f"[redial-rendered] {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- reused answers and analysis

def shard_rows(d: Path) -> list[dict]:
    """Every row of every shard_*.jsonl in d (meta rows dropped); stops if there is no shard."""
    files = sorted(d.glob("shard_*.jsonl"))
    if not files:
        raise SystemExit(f"{d}: no answer shards")
    return [r for f in files for r in read_jsonl(f) if not r.get("_meta")]


def answers(st, model: str) -> dict:
    """(pos, form, condition) -> answer row: S and A under U and SC from redial, S and A under RSC from length_matched_controls, RA from this run."""
    out = {}
    for r in shard_rows(st.p("redial", "gen", model)):
        if r["rendering"] in ("S", "A") and r["condition"] in ("U", "SC"):
            out[(r["pos"], r["rendering"], r["condition"])] = r
    for r in shard_rows(st.p("length_matched_controls", "gen", "redial", model)):
        if r["rendering"] in ("S", "A") and r["condition"] == "RSC":
            out[(r["pos"], r["rendering"], r["condition"])] = r
    for r in shard_rows(st.p(EXP, "gen", model)):
        if r["rendering"] == RA:
            out[(r["pos"], RA, r["condition"])] = r
    return out


def require_complete(ans: dict, poss: list[int], model: str) -> None:
    miss = [(p, g, c) for p in poss for g in FORMS for c in CONDS if (p, g, c) not in ans]
    if miss:
        raise SystemExit(f"{model}: {len(miss)} answers missing for the comparison pairs, e.g. {miss[:3]}; "
                         "the analysis runs only when every answer exists")


def flips(sc: dict, pos: int, g: str, c: str) -> float:
    return float(sc[(pos, g, c)]["answer"] != sc[(pos, g, "U")]["answer"])


def measures(sc: dict, poss: list[int]) -> dict:
    """Per pair: flip difference (form minus SAE) under SC and RSC for RA and A, the excess SC - RSC, and RA minus A."""
    v = {}
    for p in poss:
        phi = {(g, c): flips(sc, p, g, c) - flips(sc, p, "S", c) for g in (RA, "A") for c in ("SC", "RSC")}
        row = {f"phi_{g}_{c}": phi[(g, c)] for g, c in phi}
        for g in (RA, "A"):
            row[f"excess_{g}"] = phi[(g, "SC")] - phi[(g, "RSC")]
        row["phi_SC_RA_minus_A"] = phi[(RA, "SC")] - phi[("A", "SC")]
        row["excess_RA_minus_A"] = row[f"excess_{RA}"] - row["excess_A"]
        v[p] = row
    return v


def step_analyze(st, cfg) -> None:
    verify(cfg)
    pairs = {p["pos"]: p for p in items(st)}
    texts = {int(k) for k in read_json(st.p(EXP, "texts.json"))}
    poss = sorted(texts)
    B, seed = RC.bs(cfg)
    res = {"plan": PLAN, "status": "exploratory; added after the main experiments; no confirmatory test",
           "rendering": read_json(st.p(EXP, "results", "rendering.json")), "pairs": len(poss), "models": list(MODELS), "cells": {},
           "accuracy": {}}
    for m in MODELS:
        ans = answers(st, m)
        require_complete(ans, poss, m)
        sc = redial.scored([ans[(p, g, c)] for p in poss for g in FORMS for c in CONDS], pairs, cfg)
        v = measures(sc, poss)
        for key in v[poss[0]]:
            res["cells"][f"{m}|{key}"] = RB.text_cell({p: v[p][key] for p in poss}, B, seed)
        for g in FORMS:
            for c in CONDS:
                res["accuracy"][f"{m}|{g}|{c}"] = float(np.mean([sc[(p, g, c)]["correct"] for p in poss]))
    write_json(st.p(EXP, "results", "redial_rendered.json"), res)
    report(st, res)


def _f(c: dict) -> str:
    if not c or "estimate" not in c:
        return "n/a"
    lo, hi = c["ci95"]
    return f"{100 * c['estimate']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def report(st, res: dict) -> None:
    keys = [("phi_RA_SC", "flip difference, rendered AAVE, SC"), ("phi_A_SC", "flip difference, speaker-written AAVE, SC"),
            ("phi_RA_RSC", "flip difference, rendered AAVE, RSC"), ("phi_A_RSC", "flip difference, speaker-written AAVE, RSC"),
            ("excess_RA", "SC - RSC, rendered AAVE"), ("excess_A", "SC - RSC, speaker-written AAVE"),
            ("phi_SC_RA_minus_A", "SC flip difference, rendered minus speaker-written"),
            ("excess_RA_minus_A", "SC - RSC, rendered minus speaker-written")]
    L = ["# ReDial: rendered versus speaker-written AAVE (exploratory)", "",
         f"Plan: plan_record/{PLAN}. Pairs in the comparison set: {res['pairs']}. Rendering: {res['rendering']}.", "",
         "Percentage points with 95% paired bootstrap intervals over problem pairs (2,000 resamples, seed 86); no test.", "",
         "| Measure | " + " | ".join(res["models"]) + " |", "|---|" + "---|" * len(res["models"])]
    for k, name in keys:
        L.append(f"| {name} | " + " | ".join(_f(res["cells"].get(f"{m}|{k}")) for m in res["models"]) + " |")
    p = st.p(EXP, "report", "redial_rendered_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[redial-rendered] report -> {p}")


STEPS = {"prepare": step_prepare, "render-collect": step_render_collect, "prompts": step_prompts, "analyze": step_analyze}


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    if a == ["state"]:
        print(json.dumps(state(cfg), indent=1, sort_keys=True))
        return
    install_guard(cfg)
    st = Study(cfg)
    if len(a) == 1 and a[0] in STEPS:
        STEPS[a[0]](st, cfg)
    elif a[:1] == ["render"] and len(a) in (2, 3):
        step_render(st, cfg, int(a[2]) if len(a) == 3 else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")), int(a[1]))
    elif a[:1] == ["compress"] and len(a) in (1, 2):
        step_compress(st, cfg, int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")), int(a[1]) if len(a) == 2 else 1)
    elif a[:1] == ["generate"] and len(a) in (2, 3):
        step_generate(st, cfg, a[1], int(a[2]) if len(a) == 3 else 1)
    else:
        raise SystemExit("usage: redial_rendered.py prepare | render <N> [task] | render-collect | compress [n] | prompts | "
                         "generate <M> [n] | analyze | state")


if __name__ == "__main__":
    sys.exit(main())
