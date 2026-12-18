"""Held-out test at keep rates 0.75 and 0.33, and the
exploratory 70B comparison on the held-out passages.

Confirmatory part (plan fixed before anything here is compressed):
  On the 1,972 usable held-out passages of scripts/heldout.py (same renderings, same primary set, same U answers), Selective
  Context (SC) is run at keep rates 0.75 and 0.33 on both varieties, and random deletion is matched to SC's own length on the
  same text (RSC, R's seed rule). One family of 16 tests: SC minus RSC; flip difference and gap change; two keep rates; four
  models (llama8b to gemma9b). Two-sided, Holm at 0.05 over the 16, predicted above zero. Per keep rate and measure: "confirmed" if all
  four models are Holm-significant above zero, "partly confirmed" if one to three are, else "not confirmed".

Exploratory part (outside the family; no test): Llama-3.1-70B-Instruct in FP8 (llama70b_fp8) answers the held-out U, SC and RSC prompts
  at 0.5 (the prompts of runs/heldout, unchanged); SC minus RSC, flip difference and gap change, with 95% intervals.

Every step of the confirmatory part stops unless this file, the scripts it uses, the package and the settings are the ones
recorded in plan_record_heldout_rates.md. Reads runs/heldout (never writes there). Writes only under runs/heldout_rates/.
Run through run_main.sh (heldout-rates <step>).
"""
import json
import os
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
from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import stats as S  # noqa: E402
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

EXP, SRC = "heldout_rates", "heldout"
RATES = (0.75, 0.33)
CONDS = ("SC", "RSC")
SEVENTY, SEVENTY_CONDS = "llama70b_fp8", ("U", "SC", "RSC")
FIXED = ("scripts/heldout_rates.py", "scripts/heldout.py", "scripts/exploratory/saved_output_checks.py",
          "scripts/exploratory/length_matched_controls.py", "scripts/exploratory/further_analyses.py")
PLAN = "plan_record_heldout_rates.md"


# ---------------------------------------------------------------- the plan is fixed

def state(cfg) -> dict:
    return {"scripts": {f: C.sha256_text((C.ROOT / f).read_text(encoding="utf-8").replace("\r\n", "\n")) for f in FIXED},
            "package": {p.name: C.sha256_text(p.read_text(encoding="utf-8").replace("\r\n", "\n")) for p in sorted(C.PKG_DIR.glob("*.py"))},
            "config": {k: C.stable_hash(cfg[k]) for k in H.SECTIONS}}


def verify(cfg, committed: bool = False) -> None:
    f = cfg.path("plan_record_dir", PLAN)
    if not f.exists():
        raise SystemExit(f"{f} missing")
    a, b = H.recorded(f), json.loads(json.dumps(state(cfg)))
    if a != b:
        bad = [f"{k}:{x}" for k in b for x in set(a.get(k, {})) | set(b[k]) if a.get(k, {}).get(x) != b[k].get(x)]
        raise SystemExit(f"the plan is fixed, but these differ from {PLAN}: {bad}")
    if committed:      # login node: the plan must be in git, unchanged, before anything is compressed
        for cmd in (["git", "ls-files", "--error-unmatch", str(f)], ["git", "diff", "--quiet", "HEAD", "--", str(f)]):
            if subprocess.run(cmd, cwd=C.ROOT, capture_output=True).returncode != 0:
                raise SystemExit(f"plan_record/{PLAN} must be committed, without later edits, before this test starts")


def key(pos: int, g: str, c: str, rho: float) -> str:
    return f"squad:{pos}:{g}:{c}:{rho}"


# ---------------------------------------------------------------- confirmatory part: compress, prepare, generate

def step_jobs(st, cfg) -> None:
    """Login node: SC jobs at the two rates, built from the held-out 0.5 jobs (same texts, same k_text)."""
    verify(cfg, committed=True)
    f = st.p(EXP, "compress", "jobs_SC.jsonl")
    if f.exists():
        raise SystemExit(f"{f} exists; the jobs are built once")
    base = read_jsonl(st.p(SRC, "compress", "jobs_SC.jsonl"))
    if not base or any(j["rho"] != 0.5 for j in base):
        raise SystemExit("runs/heldout/compress/jobs_SC.jsonl is missing or not at keep rate 0.5")
    jobs = [{**j, "job_id": key(j["pos"], j["rendering"], "SC", r), "rho": r} for r in RATES for j in base]
    write_jsonl(f, jobs)
    print(f"[heldout-rates] {len(jobs)} SC compressions to run ({len(base)} texts x {len(RATES)} keep rates)")


def step_compress(st, cfg, rho: float) -> None:
    """One GPU task per keep rate."""
    from dialect_compression.compress import run_jobs

    verify(cfg)
    if rho not in RATES:
        raise SystemExit(f"keep rate must be one of {RATES}")
    out = st.p(EXP, "compress", f"SC_{rho}.jsonl")
    if out.exists():
        raise SystemExit(f"{out} exists; SC runs once per keep rate")
    rows = run_jobs([j for j in read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl")) if j["rho"] == rho], "SC", cfg)
    write_jsonl(out, rows)
    print(f"[heldout-rates] SC at {rho}: {len(rows)} texts; excluded {sum(r.get('compressed') is None for r in rows)}")


def step_prepare(st, cfg) -> None:
    verify(cfg)
    if st.p(EXP, "prompts_all.jsonl").exists():
        raise SystemExit("prompts exist; prepare runs once")
    items, rendered = read_json(st.p(SRC, "items.json")), read_json(st.p(SRC, "render", "rendered.json"))
    primary = read_json(st.p(SRC, "sets.json"))["primary"]
    jobs = read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl"))
    sc = {r["job_id"]: r for rho in RATES for r in read_jsonl(st.p(EXP, "compress", f"SC_{rho}.jsonl"))}
    miss = [j["job_id"] for j in jobs if j["job_id"] not in sc]
    if miss:
        raise SystemExit(f"{len(miss)} SC compressions missing, e.g. {miss[:3]}")
    rnd = RB.matched_random([{**j, "job_id": j["job_id"].replace(":SC:", ":RSC:"), "compressor": "RSC", "match_key": j["job_id"]} for j in jobs], sc, False)
    chk = RB.keep_check(rnd, sc)
    RC.require_equal_counts("held-out RSC at 0.75 and 0.33", chk)
    write_jsonl(st.p(EXP, "compress", "RSC.jsonl"), rnd)
    comp = {k: v.get("compressed") for k, v in sc.items()} | {r["job_id"]: r.get("compressed") for r in rnd}
    pr = []
    for r in RATES:
        tx = [(g, f"{c}@{r}", lambda p, g=g, c=c, r=r: comp.get(key(p, g, c, r))) for c in CONDS for g in "SA"]
        pr += RC.prompt_rows(EXP, items, rendered, primary, tx)
    write_jsonl(st.p(EXP, "prompts_all.jsonl"), pr)
    keep = {f"{c}|{g}|{r}": float(np.mean([v["achieved_keep_rate"] for k, v in {**sc, **{x["job_id"]: x for x in rnd}}.items()
                                           if k.split(":")[2:] == [g, c, str(r)] and v.get("achieved_keep_rate") is not None]))
            for c in CONDS for g in "SA" for r in RATES}
    info = {"prompts_per_model": len(pr), "RSC_check": chk, "excluded_SC": sum(v.get("compressed") is None for v in sc.values()), "keep_rate": keep}
    write_json(st.p(EXP, "results", "prepare.json"), info)
    print(f"[heldout-rates] {info}")


def step_generate(st, cfg, model: str, n: int) -> None:
    from dialect_compression.generate import run

    if model == SEVENTY:
        raise SystemExit("the 70B model runs through the seventy-generate step")
    verify(cfg)
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(EXP, "prompts_all.jsonl")), i, n), model, cfg, out_path=st.p(EXP, "gen", "all", model, f"shard_{i:03d}.jsonl"))
    print(f"[heldout-rates] {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- confirmatory part: analysis

def answers_at(st, m: str, r: float, U: dict) -> dict:
    """(qpos, rendering, condition) -> answer: U from runs/heldout, SC and RSC at rate r renamed to SC and RSC."""
    a = {k: v for k, v in U.items() if k[2] == "U"}
    for (q, g, c), v in RC.new_answers(st, EXP, "all", m).items():
        name, _, rate = c.partition("@")
        if float(rate) == r:
            a[(q, g, name)] = v
    return a


def family(qs, ans: dict, qmap, B, seed, alpha) -> dict:
    """ans[(rate, model)] -> answer map. 16 tests: phi and gamma, SC minus RSC, two rates, four models; Holm over all 16."""
    tests = {}
    for (r, m), a in ans.items():
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            tests[f"{name}|{r}|{m}"] = RC.diff_cell(fn(qs, a, "A", "SC"), fn(qs, a, "A", "RSC"), qmap, B, seed)
    if len(tests) != 16:
        raise SystemExit(f"{len(tests)} tests, the plan has 16")
    h = S.holm({k: v["p"] for k, v in tests.items()}, alpha)
    for k, v in tests.items():
        v["holm"] = h[k]
        v["supports"] = bool(h[k]["reject"] and v["estimate"] > 0)
        v["against"] = bool(h[k]["reject"] and v["estimate"] < 0)
    models = sorted({m for _, m in ans})
    verdict = {f"{n}|{r}": H.verdict(sum(tests[f"{n}|{r}|{m}"]["supports"] for m in models)) for n in ("phi", "gamma") for r in RATES}
    return {"tests": tests, "verdict": verdict}


def step_analyze(st, cfg) -> None:
    verify(cfg)
    B, seed = RC.bs(cfg)
    models = cfg["generate"]["main_models"]
    if len(models) != 4:
        raise SystemExit(f"{len(models)} models, the plan has four")
    items = read_json(st.p(SRC, "items.json"))
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p(SRC, "sets.json"))["primary"]]
    U = {m: RC.new_answers(st, SRC, "all", m) for m in models}
    ans = {(r, m): answers_at(st, m, r, U[m]) for r in RATES for m in models}
    res = {"family": family(qs, ans, qmap, B, seed, cfg["stats"]["alpha"]), "prepare": read_json(st.p(EXP, "results", "prepare.json")),
           "primary_questions": len(qs), "secondary": {}}
    for (r, m), a in ans.items():     # no test
        res["secondary"][f"{r}|{m}"] = {f"{n}|{c}": RB.cell(fn(qs, a, "A", c), qmap, B, seed)
                                        for n, fn in (("phi", M.flip_items), ("gamma", M.gap_items)) for c in CONDS}
    write_json(st.p(EXP, "results", "heldout_rates.json"), res)
    report(st, cfg, res, models)


def report(st, cfg, res, models) -> None:
    f = res["family"]
    L = ["# Held-out test at keep rates 0.75 and 0.33", "", f"Plan: plan_record/{PLAN}. Config SHA-256: `{cfg.hash}`. {res['primary_questions']} primary-set questions. "
         "SC minus random deletion of SC's own length. Paired cluster bootstrap (2,000 resamples, seed 86, clusters = paragraphs). "
         "Two-sided, Holm at 0.05 over 16 tests; predicted above zero.", ""]
    L += [f"- {k}: **{v}**" for k, v in f["verdict"].items()] + [""]
    L += RC.table(["Measure", "Keep rate", "Model", "Estimate", "p", "Holm p", "supports", "significant against"],
                  [[*k.split("|"), RB.fmt(v), f"{v['p']:.4f}", f"{v['holm']['p_holm']:.4f}", v["supports"], v["against"]] for k, v in f["tests"].items()])
    L += ["## Secondary (no test)", "", f"Achieved keep rates: {res['prepare']['keep_rate']}", ""]
    L += RC.table(["Keep rate", "Model", *res["secondary"][next(iter(res["secondary"]))]],
                  [[*k.split("|"), *(RB.fmt(x) for x in v.values())] for k, v in res["secondary"].items()])
    p = st.p(EXP, "report", "heldout_rates_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[heldout-rates] report -> {p}")


# ---------------------------------------------------------------- exploratory part: 70B at 0.5 (no plan check, no test)

def step_seventy_prepare(st, cfg) -> None:
    f = st.p(EXP, "prompts_seventy.jsonl")
    if f.exists():
        raise SystemExit(f"{f} exists; prepare runs once")
    pr = [p for p in read_jsonl(st.p(SRC, "prompts_all.jsonl")) if p["condition"] in SEVENTY_CONDS]
    write_jsonl(f, pr)
    print(f"[heldout-rates] 70B: {len(pr)} prompts (held-out U, SC and RSC at 0.5, both varieties)")


def step_seventy_generate(st, cfg, n: int) -> None:
    from dialect_compression.generate import run

    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(EXP, "prompts_seventy.jsonl")), i, n), SEVENTY, cfg, out_path=st.p(EXP, "gen", "seventy", SEVENTY, f"shard_{i:03d}.jsonl"))
    print(f"[heldout-rates] {SEVENTY} shard {i}/{n}: {len(rows) - 1} new answers")


def step_seventy_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    items = read_json(st.p(SRC, "items.json"))
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p(SRC, "sets.json"))["primary"]]
    a = RC.new_answers(st, EXP, "seventy", SEVENTY)
    res = {"status": "exploratory; outside every Holm family; no test", "model": SEVENTY, "primary_questions": len(qs)}
    for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
        it = {c: fn(qs, a, "A", c) for c in ("SC", "RSC")}
        res[name] = {"SC": RB.cell(it["SC"], qmap, B, seed), "RSC": RB.cell(it["RSC"], qmap, B, seed),
                     "SC-RSC": H.no_p(RC.diff_cell(it["SC"], it["RSC"], qmap, B, seed))}
    write_json(st.p(EXP, "results", "seventy.json"), res)
    L = ["# Held-out passages, Llama-3.1-70B-Instruct (FP8), keep rate 0.5 (exploratory, no test)", "",
         f"{res['primary_questions']} primary-set questions; 95% paired cluster-bootstrap intervals.", ""]
    L += RC.table(["Measure", "SC", "RSC", "SC minus RSC"], [[n, RB.fmt(res[n]["SC"]), RB.fmt(res[n]["RSC"]), RB.fmt(res[n]["SC-RSC"])] for n in ("phi", "gamma")])
    p = st.p(EXP, "report", "heldout_SEVENTY_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[heldout-rates] 70B report -> {p}")


STEPS = {"jobs": step_jobs, "prepare": step_prepare, "analyze": step_analyze,
         "seventy-prepare": step_seventy_prepare, "seventy-analyze": step_seventy_analyze}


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
    elif a[:1] == ["compress"] and len(a) == 2:
        step_compress(st, cfg, float(a[1]))
    elif a[:1] == ["generate"] and len(a) == 3:
        step_generate(st, cfg, a[1], int(a[2]))
    elif a[:1] == ["seventy-generate"] and len(a) == 2:
        step_seventy_generate(st, cfg, int(a[1]))
    else:
        raise SystemExit(f"usage: heldout_rates.py {' | '.join(STEPS)} | compress <0.75|0.33> | generate <model> <nshards> | seventy-generate <nshards> | state")


if __name__ == "__main__":
    sys.exit(main())
