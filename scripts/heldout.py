"""The held-out confirmatory test.

Data: 2,000 paragraphs drawn with default_rng(86) from the SQuAD train articles in which no experiment used a paragraph,
with all their questions, rendered and answered exactly as the main study's SQuAD validation data (keep rate 0.5).

  Family A (8 tests): SC minus RSC (random deletion of SC's own length), flip difference and gap change, four models.
  Family B (8 tests): the AAVE text with the words SC chose on SAE (PE) minus the AAVE text with the words SC chose on AAVE
      (WE), both cut to the same number of words per passage and written out by the same word deletion, with the same SAE
      text (WS) on both sides; flip difference and gap change, four models.
  Each family: two-sided, Holm at 0.05. Per family and measure: "confirmed" if all four models are Holm-significant in the
  predicted direction, "partly confirmed" if one to three are, else "not confirmed".

Every step that makes data stops unless this file, the scripts it uses, the package and the settings are the ones recorded
in plan_record_heldout.md. Writes only under runs/heldout/. Run through run_main.sh (heldout <step>).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "exploratory"))
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import config as C  # noqa: E402
from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import stats as S  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.score import exact_match  # noqa: E402
from dialect_compression.study import Study, shard, usable  # noqa: E402

EXP = "heldout"
N_PARAGRAPHS = 2000
EXPECT = {"articles": 181, "paragraphs": 6356, "questions": 30198}
K_PASSAGE, K_QUESTION = 300_000, 400_000        # rendering seeds 86 + offset + position (used by nothing else)
RENDER_TASKS = 64
CONDS = {"U": "SA", "SC": "SA", "RSC": "SA", "WS": "S", "PE": "A", "WE": "A"}
DIRECTION = {"A": +1, "B": -1}                  # predicted sign of both measures
FIXED = ("scripts/heldout.py", "scripts/exploratory/saved_output_checks.py", "scripts/exploratory/length_matched_controls.py", "scripts/exploratory/further_analyses.py")
SECTIONS = ("data", "render", "compress", "generate", "stats", "setup_check")


# ---------------------------------------------------------------- the plan is fixed

def state(cfg) -> dict:
    """What plan_record_heldout.md records: the scripts (line endings normalised), the package and the settings."""
    return {"scripts": {f: C.sha256_text((C.ROOT / f).read_text(encoding="utf-8").replace("\r\n", "\n")) for f in FIXED},
            "package": {p.name: C.sha256_text(p.read_text(encoding="utf-8").replace("\r\n", "\n")) for p in sorted(C.PKG_DIR.glob("*.py"))},
            "config": {k: C.stable_hash(cfg[k]) for k in SECTIONS}}


def recorded(path) -> dict:
    m = re.search(r"```json\n(.*?)\n```", Path(path).read_text(encoding="utf-8").replace("\r\n", "\n"), re.S)
    if not m:
        raise SystemExit(f"{path} has no state block")
    return json.loads(m.group(1))


def verify(cfg, committed: bool = False) -> None:
    f = cfg.path("plan_record_dir", "plan_record_heldout.md")
    if not f.exists():
        raise SystemExit(f"{f} missing")
    a, b = recorded(f), json.loads(json.dumps(state(cfg)))
    if a != b:
        bad = [f"{k}:{x}" for k in b for x in set(a.get(k, {})) | set(b[k]) if a.get(k, {}).get(x) != b[k].get(x)]
        raise SystemExit(f"the held-out plan is fixed, but these differ from plan_record_heldout.md: {bad}")
    if committed:      # login node: the plan must be in git, unchanged, before any passage is rendered
        for cmd in (["git", "ls-files", "--error-unmatch", str(f)], ["git", "diff", "--quiet", "HEAD", "--", str(f)]):
            if subprocess.run(cmd, cwd=C.ROOT, capture_output=True).returncode != 0:
                raise SystemExit("plan_record/plan_record_heldout.md must be committed, without later edits, before the held-out test starts")


# ---------------------------------------------------------------- data and rendering

def pool(train: list[dict], last_used: int) -> list[dict]:
    """Paragraphs of the articles with no paragraph among the first last_used + 1 of the seed-86 shuffle of the paragraphs
    with at least two questions (every train paragraph any experiment used), in split order."""
    eligible = [p for p in train if len(p["questions"]) >= 2]
    used = {eligible[i]["title"] for i in np.random.default_rng(86).permutation(len(eligible))[:last_used + 1]}
    return [p for p in train if p["title"] not in used]


def draw(pl: list[dict], n: int) -> dict:
    """n paragraphs drawn with default_rng(86), in split order, with all their questions, in the format of rendering_audit's items."""
    passages, questions = [], []
    for pos, i in enumerate(sorted(np.random.default_rng(86).choice(len(pl), size=n, replace=False).tolist())):
        p, qpos = pl[i], []
        for q in p["questions"]:
            qpos.append(len(questions))
            questions.append({"pos": len(questions), "ppos": pos, "qid": q["qid"], "question": q["question"], "answers": q["answers"]})
        passages.append({"pos": pos, "pnum": p["pnum"], "title": p["title"], "context": p["context"], "qpos": qpos})
    return {"passages": passages, "questions": questions, "checksum": C.sha256_text(json.dumps([q["qid"] for q in questions]))}


def step_items(st, cfg) -> None:
    from dialect_compression.data import load_squad

    verify(cfg, committed=True)
    f = st.p(EXP, "items.json")
    if f.exists():
        raise SystemExit(f"{f} exists; the draw runs once")
    pl = pool(load_squad(cfg, split="train"), cfg["setup_check"]["train_positions"][1])
    got = {"articles": len({p["title"] for p in pl}), "paragraphs": len(pl), "questions": sum(len(p["questions"]) for p in pl)}
    if got != EXPECT:
        raise SystemExit(f"held-out pool {got}, expected {EXPECT}")
    items = draw(pl, N_PARAGRAPHS)
    write_json(f, items)
    jobs = render_jobs(items, cfg)
    write_jsonl(st.p(EXP, "render", "jobs.jsonl"), jobs)
    print(f"[heldout] {len(items['passages'])} paragraphs from {len({p['title'] for p in items['passages']})} articles, {len(items['questions'])} questions "
          f"(checksum {items['checksum'][:16]}); {len(jobs)} texts to render")


def render_jobs(items: dict, cfg) -> list[dict]:
    cls = cfg["render"]["dialects"]["A"]
    base = {"dialect": "A", "dialect_class": cls}
    ps = [{"job_id": f"passage:{p['pos']}:A", "kind": "passage", "pos": p["pos"], "k": K_PASSAGE + p["pos"], **base, "text": p["context"]} for p in items["passages"]]
    qs = [{"job_id": f"question:{q['pos']}:A", "kind": "question", "pos": q["pos"], "k": K_QUESTION + q["pos"], **base, "text": q["question"]} for q in items["questions"]]
    # passages and questions spread evenly over the tasks (each text has its own seed, so the order does not matter)
    al = ps + qs
    return [al[i] for t in range(RENDER_TASKS) for i in range(t, len(al), RENDER_TASKS)]


def step_render(st, cfg, task: int, n: int) -> None:
    """One block of texts, rendered as render.run_shard does; rows are appended, so a re-submitted task resumes."""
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
                r = {k: j[k] for k in ("job_id", "kind", "pos", "k", "dialect")} | render_job(d, j, cfg["render"])
                bad += not r["ok"]
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
                h.flush()
    print(f"[heldout] render task {task}/{n}: {len(jobs)} texts, {bad} not usable, {len(done)} already done")


def step_render_collect(st, cfg) -> None:
    from dialect_compression.gen import primary_set
    from dialect_compression.summaries import marker_summary, rendering_summary

    verify(cfg)
    rows = {r["job_id"]: r for f in sorted(st.p(EXP, "render", "shards").glob("shard_*.jsonl")) for r in read_jsonl(f)}
    miss = [j["job_id"] for j in read_jsonl(st.p(EXP, "render", "jobs.jsonl")) if j["job_id"] not in rows]
    if miss:
        raise SystemExit(f"{len(miss)} held-out renderings missing, e.g. {miss[:3]}; re-run the render step (it resumes)")
    items = read_json(st.p(EXP, "items.json"))
    write_json(st.p(EXP, "render", "rendered.json"), rows)
    mk = marker_summary(items["passages"], rows, cfg, ("A",))
    if mk["A"]["disabled_fired"]:
        raise SystemExit(f"switched-off features appear in the rule logs: {mk['A']['disabled_fired']}")
    prim = primary_set(items, rows)
    write_json(st.p(EXP, "sets.json"), {"primary": prim})
    write_json(st.p(EXP, "results", "rendering.json"), {"summary": rendering_summary(rows), "markers": mk, "primary_questions": len(prim), "questions": len(items["questions"]),
                                                       "seconds": sum(r.get("seconds") or 0 for r in rows.values())})
    jobs = [{"job_id": f"squad:{p['pos']}:{g}:SC:0.5", "corpus": "squad", "pos": p["pos"], "rendering": g, "compressor": "SC", "rho": 0.5, "text": t, "k_text": K_PASSAGE + p["pos"]}
            for p in items["passages"] for g, t in (("S", p["context"]), ("A", usable(rows, p["pos"]))) if usable(rows, p["pos"]) is not None]
    write_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl"), jobs)
    print(f"[heldout] rendered {len(rows)} texts, not usable {sum(not r['ok'] for r in rows.values())}; primary set {len(prim)} of {len(items['questions'])} questions; {len(jobs)} SC compressions to run")


def step_compress(st, cfg) -> None:
    from dialect_compression.compress import run_jobs

    verify(cfg)
    rows = run_jobs(read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl")), "SC", cfg)
    write_jsonl(st.p(EXP, "compress", "SC.jsonl"), rows)
    print(f"[heldout] SC: {len(rows)} texts; excluded {sum(r.get('compressed') is None for r in rows)}")


# ---------------------------------------------------------------- texts and prompts

def cut(kept: set, n: int, seed: list[int]) -> set:
    """n of the kept words; the surplus is dropped at random (seeded)."""
    k = sorted(kept)
    if len(k) < n:
        raise SystemExit(f"cannot cut {len(k)} kept words to {n}")
    return set(k) if len(k) == n else set(np.random.default_rng(seed).choice(k, size=n, replace=False).tolist())


def family_b_texts(sae: str, dia: str, sc_s: str, sc_a: str, pos: int) -> dict:
    ks, kd = RC.kept_words(sae, sc_s), RC.kept_words(dia, sc_a)
    kp, _ = RC.project(sae, dia, ks)
    n = min(len(kp), len(kd))
    t = {"WS": RC.delete_words(sae, ks), "PE": RC.delete_words(dia, cut(kp, n, [86, 1, pos])), "WE": RC.delete_words(dia, cut(kd, n, [86, 2, pos]))}
    if [len(sv.tokens(t[k])) for k in ("WS", "PE", "WE")] != [len(ks), n, n]:
        raise SystemExit(f"held-out passage {pos}: the texts do not keep the chosen number of words")
    return t | {"words": [len(kp), len(kd), n]}


def step_prepare(st, cfg) -> None:
    verify(cfg)
    if st.p(EXP, "prompts_all.jsonl").exists():
        raise SystemExit("held-out prompts exist; prepare runs once")
    items, rendered = read_json(st.p(EXP, "items.json")), read_json(st.p(EXP, "render", "rendered.json"))
    jobs = read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl"))
    sc = {r["job_id"]: r for r in read_jsonl(st.p(EXP, "compress", "SC.jsonl"))}
    miss = [j["job_id"] for j in jobs if j["job_id"] not in sc]
    if miss:
        raise SystemExit(f"{len(miss)} SC compressions missing, e.g. {miss[:3]}")
    rnd = RB.matched_random([{**j, "job_id": j["job_id"].replace(":SC:", ":RSC:"), "compressor": "RSC", "match_key": j["job_id"]} for j in jobs], sc, False)
    chk = RB.keep_check(rnd, sc)
    RC.require_equal_counts("held-out RSC", chk)
    rsc = {r["job_id"]: r["compressed"] for r in rnd}
    T, words = {}, []
    for p in items["passages"]:
        pos, dia = p["pos"], usable(rendered, p["pos"])
        s, a = (sc.get(f"squad:{pos}:{g}:SC:0.5", {}).get("compressed") for g in "SA")
        if dia is None or s is None or a is None:
            continue
        b = family_b_texts(p["context"], dia, s, a, pos)
        words.append([x / len(sv.tokens(dia)) for x in b.pop("words")])
        T[pos] = {"U|S": p["context"], "U|A": dia, "SC|S": s, "SC|A": a, "RSC|S": rsc[f"squad:{pos}:S:RSC:0.5"], "RSC|A": rsc[f"squad:{pos}:A:RSC:0.5"],
                  "WS|S": b["WS"], "PE|A": b["PE"], "WE|A": b["WE"]}
    write_jsonl(st.p(EXP, "compress", "texts.jsonl"), [{"pos": k, **v} for k, v in T.items()])
    tx = [(g, c, lambda p, k=f"{c}|{g}": (T.get(p) or {}).get(k)) for c, gs in CONDS.items() for g in gs]
    pr = RC.prompt_rows(EXP, items, rendered, read_json(st.p(EXP, "sets.json"))["primary"], tx)
    write_jsonl(st.p(EXP, "prompts_all.jsonl"), pr)
    info = {"passages": len(T), "prompts_per_model": len(pr), "RSC_check": chk,
            "AAVE_words": dict(zip(("chosen on SAE", "chosen on AAVE", "both after the cut"), np.mean(words, axis=0).tolist()))}
    write_json(st.p(EXP, "results", "prepare.json"), info)
    print(f"[heldout] {info}")


def step_generate(st, cfg, model: str, n: int) -> None:
    from dialect_compression.generate import run

    verify(cfg)
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(EXP, "prompts_all.jsonl")), i, n), model, cfg, out_path=st.p(EXP, "gen", "all", model, f"shard_{i:03d}.jsonl"))
    print(f"[heldout] {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- analysis

def verdict(n: int) -> str:
    return "confirmed" if n == 4 else "partly confirmed" if n else "not confirmed"


def families(qs, answers: dict, qmap, B, seed, alpha: float) -> dict:
    out = {}
    for fam in ("A", "B"):
        tests = {}
        for m, a in answers.items():
            for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
                if fam == "A":
                    x, y = fn(qs, a, "A", "SC"), fn(qs, a, "A", "RSC")
                else:
                    x, y = (fn(qs, RC.variant_map(a, "WS", c), "A", "X") for c in ("PE", "WE"))
                tests[f"{name}|{m}"] = RC.diff_cell(x, y, qmap, B, seed)
        h = S.holm({k: v["p"] for k, v in tests.items()}, alpha)
        for k, v in tests.items():
            v["holm"] = h[k]
            v["supports"] = bool(h[k]["reject"] and np.sign(v["estimate"]) == DIRECTION[fam])
        out[fam] = {"tests": tests, "verdict": {n: verdict(sum(tests[f"{n}|{m}"]["supports"] for m in answers)) for n in ("phi", "gamma")},
                    "supporting_models": {n: [m for m in answers if tests[f"{n}|{m}"]["supports"]] for n in ("phi", "gamma")}}
    return out


def no_p(x):
    """Secondary results carry no test."""
    return {k: no_p(v) for k, v in x.items() if k != "p"} if isinstance(x, dict) else x


def step_analyze(st, cfg) -> None:
    verify(cfg)
    B, seed = RC.bs(cfg)
    models = cfg["generate"]["main_models"]
    items, rendered = read_json(st.p(EXP, "items.json")), read_json(st.p(EXP, "render", "rendered.json"))
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p(EXP, "sets.json"))["primary"]]
    answers = {m: RC.new_answers(st, EXP, "all", m) for m in models}
    if len(models) != 4:
        raise SystemExit(f"{len(models)} models, the plan has four")
    res = {"families": families(qs, answers, qmap, B, seed, cfg["stats"]["alpha"]), "prepare": read_json(st.p(EXP, "results", "prepare.json")),
           "rendering": read_json(st.p(EXP, "results", "rendering.json"))["summary"], "primary_questions": len(qs)}
    T = {r["pos"]: r for r in read_jsonl(st.p(EXP, "compress", "texts.jsonl"))}
    cols = [(g, c) for c, gs in CONDS.items() for g in gs]
    lv, raw = RC.level_cells(qs, answers, cols, lambda q, g, c: T[q["ppos"]][f"{c}|{g}"], qmap, B, seed)
    ds = {}
    for pos, t in T.items():
        for c in ("SC", "RSC"):
            v = M.delta_s_text(t["U|S"], t["U|A"], t[f"{c}|S"], t[f"{c}|A"])
            if v is not None:
                ds.setdefault(c, {})[pos] = v
    sec = {"delta_s": {c: RB.text_cell(v, B, seed) for c, v in ds.items()}, "levels": lv, "phi_SC": {}, "right_to_wrong": {}}
    for m, a in answers.items():
        sec["phi_SC"][m] = RB.cell(M.flip_items(qs, a, "A", "SC"), qmap, B, seed)
        it = {c: RC.split_items(qs, a, c, exact_match)["right_to_wrong"] for c in ("SC", "RSC")}
        d = {c: {q: it[c]["A"][q] - it[c]["S"][q] for q in it[c]["S"]} for c in it}
        sec["right_to_wrong"][m] = {"SC": RB.cell(d["SC"], qmap, B, seed), "SC-RSC": RC.diff_cell(d["SC"], d["RSC"], qmap, B, seed)}
    sec["gold_SAE_minus_AAVE"] = {c: RC.diff_cell(raw[("gold", "S", c)], raw[("gold", "A", c)], qmap, B, seed) for c in ("SC", "RSC")}
    sec["gold_PE_minus_WE"] = RC.diff_cell(raw[("gold", "A", "PE")], raw[("gold", "A", "WE")], qmap, B, seed)
    res["secondary"] = no_p(sec)
    ls = {m: RB._rows(st, EXP, "gen", "all", m) for m in models}
    res["length_stops"] = {m: sum(bool(r.get("length_stop")) for r in v) / len(v) for m, v in ls.items()}
    write_json(st.p(EXP, "results", "heldout.json"), res)
    report(st, cfg, res, models)


def report(st, cfg, res, models) -> None:
    W = {"A": "SC minus random deletion of SC's own length (predicted: above zero)", "B": "words chosen on SAE minus words chosen on AAVE, equal length (predicted: below zero)"}
    L = ["# Held-out confirmatory test", "", f"Plan: plan_record/plan_record_heldout.md. Config SHA-256: `{cfg.hash}`. {res['prepare']['passages']} passages, {res['primary_questions']} primary-set questions. "
         "Paired cluster bootstrap (2,000 resamples, seed 86, clusters = paragraphs). Two-sided, Holm at 0.05 within each family of 8.", ""]
    for f, r in res["families"].items():
        L += [f"## Family {f}: {W[f]}", "", *(f"- {n}: **{r['verdict'][n]}** ({len(r['supporting_models'][n])} of 4 models)" for n in ("phi", "gamma")), ""]
        L += RC.table(["Measure", "Model", "Estimate", "p", "Holm p", "supports"], [[*k.split("|"), RB.fmt(v), f"{v['p']:.4f}", f"{v['holm']['p_holm']:.4f}", v["supports"]] for k, v in r["tests"].items()])
    s = res["secondary"]
    lv = s["levels"]
    cols = [(g, c) for c, gs in CONDS.items() for g in gs]
    L += ["## Secondary (no test)", "", "SQuAD train has one gold answer per question, so EM and F1 are lower than on validation.", "",
          "SC marker survival (Delta_s): " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in s["delta_s"].items()), ""]
    L += RC.table(["Model", "raw SC flip difference", "right-to-wrong, SC", "right-to-wrong, SC minus RSC"], [[m, RB.fmt(s["phi_SC"][m]), RB.fmt(s["right_to_wrong"][m]["SC"]), RB.fmt(s["right_to_wrong"][m]["SC-RSC"])] for m in models])
    L += ["Gold-answer survival: " + "; ".join(f"{RC.VN[g]} {c} {RC.f3(lv['gold_survival'][f'{g}|{c}'])}" for g, c in cols), "",
          "SAE minus AAVE: " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in s["gold_SAE_minus_AAVE"].items()) + f"; PE minus WE {RB.fmt(s['gold_PE_minus_WE'])}", "",
          f"EM / F1 / flip rate on {lv['questions']} common questions:", ""]
    L += RC.table(["Model", *(f"{RC.VN[g]} {c}" for g, c in cols)], [[m] + [" / ".join(RC.f3(lv["cells"][f"{m}|{g}|{c}"][k]) for k in ("EM", "F1", "flip")) for g, c in cols] for m in models])
    L += [f"AAVE words kept: {res['prepare']['AAVE_words']}. Answers stopped by the token limit: {res['length_stops']}.", ""]
    p = st.p(EXP, "report", "heldout_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[heldout] report -> {p}")


def step_cost(st, cfg) -> None:
    """CPU time of rendering_audit's saved renderings, scaled to the held-out texts (read-only)."""
    secs, words = 0.0, 0
    items = st.items()
    src = {**{f"passage:{p['pos']}:A": p["context"] for p in items["passages"]}, **{f"question:{q['pos']}:A": q["question"] for q in items["questions"]}}
    for k, r in st.rendered().items():
        secs += r.get("seconds") or 0
        words += len(src.get(k, "").split())
    est = secs / 3600 * (2000 * 4.75 + 2000) / len(src)
    print(f"[heldout] rendering_audit rendering: {secs / 3600:.1f} hours of compute for {len(src)} texts ({words} words; loading and failed attempts not counted); "
          f"the held-out texts (about 11,500) need about {est:.1f} hours of compute, so about {est:.0f} CPU-hours at one CPU per task if rendering_audit's four "
          f"threads gave no speed-up, at most {4 * est:.0f}")


STEPS = {"items": step_items, "render-collect": step_render_collect, "compress": step_compress, "prepare": step_prepare, "analyze": step_analyze, "cost": step_cost}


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
    elif a[:1] == ["render"] and len(a) == 2:
        step_render(st, cfg, int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")), int(a[1]))
    elif a[:1] == ["render"] and len(a) == 3:
        step_render(st, cfg, int(a[2]), int(a[1]))
    elif a[:1] == ["generate"] and len(a) == 3:
        step_generate(st, cfg, a[1], int(a[2]))
    else:
        raise SystemExit(f"usage: heldout.py {' | '.join(STEPS)} | render <ntasks> [task] | generate <model> <nshards> | state")


if __name__ == "__main__":
    sys.exit(main())
