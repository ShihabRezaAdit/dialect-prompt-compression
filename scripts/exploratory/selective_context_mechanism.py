"""Selective Context's mechanism. Outside every Holm
family; no tests; intervals only. SQuAD validation, keep rate 0.5, rendered AAVE (rendering A).

  score_correlations (CPU, saved outputs). Per replaced span (survival.diff_ops, as in scorer_analysis): the AAVE-minus-SAE self-information of
      Selective Context's GPT-2 (scorer_analysis's SC scores) against (i) the span's survival difference under SC (retention at 0.5), and (ii) the
      flip excess of the span's paragraph: per question, [flip(AAVE) - flip(SAE)] under SC minus the same under random deletion
      of SC's own length (RSC, robustness own_length_random), averaged over the paragraph's primary-set questions and the four models.
      Reported: tie-averaged Spearman correlations with 95% intervals from a paragraph-cluster bootstrap (op level for (i),
      paragraph level for (ii), where the paragraph's score difference is the mean over its spans), per model and pooled, and
      the mean flip excess by tertile of the paragraph's score difference.

  neutral_score_oracle (GPU, an oracle because it needs the SAE text). Selective Context with a dialect-neutral score (NSC) on the AAVE passage:
      every phrase unit's self-information is shifted by the mean, over the unit's words, of a word shift that is
      (SAE span score - AAVE span score) / 2 for the words of a replaced span and 0 for every other word; so a unit that is
      exactly a replaced span gets the average of its AAVE and SAE scores (span scores as in scorer_analysis). Nothing else changes (same
      GPT-2, sentence split, phrase units, keep rate 0.5 and threshold rule). The SAE passage keeps its normal SC output.
      RNSC: random deletion keeping as many words as NSC on the AAVE passage (R's seed rule); its SAE side is own_length_random's RSC.
      Answers: llama8b to gemma9b, passage_only's prompt, primary set; U, SC and RSC answers are the saved ones. Reported, flip difference and gap
      change: NSC, RNSC, NSC minus SC, NSC minus RNSC, and (NSC minus RNSC) minus (SC minus RSC), the change of the excess.

Steps (run from the repository root, through run_main.sh sc-mech <step>):
  cpu                  (env-stats)  score_correlations
  neutral-check        (env-sc, GPU) on 50 AAVE passages: with no shift the hooked SC must reproduce retention's saved SC output
                                     exactly and the hook must run; stops otherwise. Also reports how many outputs the shift changes.
  neutral-compress     (env-sc, GPU) NSC on every usable AAVE passage
  neutral-prepare      (env-stats)  RNSC and the prompts (runs once)
  generate <M> <n>     (env-gen, GPU) answers
  neutral-analyze      (env-stats)
Reads runs/rendering_audit, runs/retention, runs/passage_only, runs/mechanism/scores/SC, runs/length_matched_controls. Writes only under runs/selective_context_mechanism/.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import mechanism as MECH  # noqa: E402
from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

OUT = "selective_context_mechanism"
RHO = 0.5
CHECK_N = 50


# ---------------------------------------------------------------- statistics (no tests)

def avg_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties given their mean rank."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    a, b = avg_ranks(x), avg_ranks(y)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def cluster_spearman(points: list[tuple[int, float, float]], B: int, seed: int) -> dict:
    """points: (cluster, x, y). Spearman over all points, 95% interval from resampling clusters."""
    by: dict[int, list[tuple[float, float]]] = {}
    for c, x, y in points:
        by.setdefault(c, []).append((x, y))
    keys = sorted(by)
    est = spearman([p[1] for p in points], [p[2] for p in points])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        pts = [xy for k in rng.choice(len(keys), size=len(keys), replace=True) for xy in by[keys[k]]]
        v = spearman([p[0] for p in pts], [p[1] for p in pts])
        if v is not None:
            draws.append(v)
    ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if draws else None
    return {"estimate": est, "ci95": ci, "points": len(points), "clusters": len(keys)}


# ---------------------------------------------------------------- score_correlations

def flip_excess(qs, answers: dict) -> dict:
    """model -> {qpos: [flip(A)-flip(S)] under SC minus the same under RSC}."""
    out = {}
    for m, a in answers.items():
        sc, rsc = M.flip_items(qs, a, "A", "SC"), M.flip_items(qs, a, "A", "RSC")
        out[m] = {q: sc[q] - rsc[q] for q in sorted(set(sc) & set(rsc))}
    return out


def paragraph_means(values: dict, qmap: dict) -> dict:
    by: dict[int, list[float]] = {}
    for q, v in values.items():
        by.setdefault(qmap[q], []).append(v)
    return {p: float(np.mean(v)) for p, v in by.items()}


def tertiles(x: dict, y: dict) -> list[dict]:
    keys = sorted(set(x) & set(y))
    xs = np.array([x[k] for k in keys])
    cuts = np.quantile(xs, [1 / 3, 2 / 3])
    out = []
    for t, (lo, hi) in enumerate(((-np.inf, cuts[0]), (cuts[0], cuts[1]), (cuts[1], np.inf))):
        ks = [k for k in keys if (lo < x[k] <= hi) or (t == 0 and x[k] == lo)]
        out.append({"tertile": t + 1, "paragraphs": len(ks), "score_diff_mean": float(np.mean([x[k] for k in ks])) if ks else None,
                    "flip_excess_mean": float(np.mean([y[k] for k in ks])) if ks else None})
    return out


def step_cpu(st, cfg) -> None:
    from dialect_compression.study import pair_texts

    B, seed = RC.bs(cfg)
    models = cfg["generate"]["main_models"]
    items, rendered = st.items(), st.rendered()
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    scores = {"SC": MECH.load_scores(st, "SC")}
    if not scores["SC"]:
        raise SystemExit("runs/mechanism/scores/SC is empty")
    comp = RC.load_retention(st, ("SC",), (RHO,))
    rows = MECH.op_table(list(pair_texts(items, rendered, "squad")), scores, comp, None, RHO, "squad")
    rows = [r for r in rows if r.get("score_SC") is not None]
    res = {"status": "exploratory, added on 12 December 2026; no tests", "spans": len(rows)}
    res["score_vs_survival"] = cluster_spearman([(r["cluster"], r["score_SC"], r["surv_SC"]) for r in rows if r.get("surv_SC") is not None], B, seed)
    para_score = {}
    for r in rows:
        para_score.setdefault(r["cluster"], []).append(r["score_SC"])
    para_score = {p: float(np.mean(v)) for p, v in para_score.items()}
    exc = flip_excess(qs, RC.saved_answers(st, models))
    per_model = {m: paragraph_means(v, qmap) for m, v in exc.items()}
    pooled = {}
    for m, v in per_model.items():
        for p, x in v.items():
            pooled.setdefault(p, []).append(x)
    pooled = {p: float(np.mean(v)) for p, v in pooled.items() if len(v) == len(models)}
    res["score_vs_flip_excess"] = {m: cluster_spearman([(p, para_score[p], v[p]) for p in sorted(set(v) & set(para_score))], B, seed) for m, v in per_model.items()}
    res["score_vs_flip_excess"]["pooled"] = cluster_spearman([(p, para_score[p], pooled[p]) for p in sorted(set(pooled) & set(para_score))], B, seed)
    res["flip_excess_by_score_tertile"] = tertiles(para_score, pooled)
    write_json(st.p(OUT, "results", "score_correlations.json"), res)
    L = ["# Selective Context: self-information, survival and flip excess (exploratory, no tests)", "",
         f"{res['spans']} replaced spans with an SC score difference; tie-averaged Spearman correlations, 95% paragraph-cluster bootstrap intervals.", "",
         f"- span score difference vs span survival difference: {fmt_r(res['score_vs_survival'])}"]
    L += [f"- paragraph score difference vs flip excess, {m}: {fmt_r(v)}" for m, v in res["score_vs_flip_excess"].items()]
    L += ["", "Flip excess by tertile of the paragraph score difference:", ""]
    L += RC.table(["Tertile", "Paragraphs", "Score difference", "Flip excess"],
                  [[t["tertile"], t["paragraphs"], f"{t['score_diff_mean']:.3f}", f"{t['flip_excess_mean']:+.4f}"] for t in res["flip_excess_by_score_tertile"]])
    save(st, "selective_context_mechanism_score_correlations.md", L)


def fmt_r(v: dict) -> str:
    if v["estimate"] is None:
        return "not defined"
    ci = "" if v["ci95"] is None else f" [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
    return f"{v['estimate']:+.3f}{ci} ({v['points']} points, {v['clusters']} paragraphs)"


def save(st, name: str, lines: list) -> None:
    p = st.p(OUT, "report", name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[sc-mech] report -> {p}")


# ---------------------------------------------------------------- neutral_score_oracle: the hooked compressor

def unit_words(text: str, context: str, units: list[str]) -> list[list[int]]:
    """Word positions of `text` each phrase unit covers; the matching of mechanism.unit_word_scores (scorer_analysis)."""
    if [w.norm for w in sv.tokens(context)] != [w.norm for w in sv.tokens(text)]:
        raise ValueError("Selective Context's cleaned text has different words from the original")
    words = sv.tokens(context)
    out, pos = [], 0
    for u in units:
        s_ = u.strip()
        if not s_ or not s_.strip(MECH.REPL):
            out.append([])
            continue
        if MECH.REPL in s_:
            pat = "".join(MECH.NONASCII if part.startswith(MECH.REPL) else re.escape(part) for part in re.split(f"({MECH.REPL}+)", s_) if part)
            m = re.compile(pat).search(context, pos)
            if m is None:
                raise ValueError(f"unit {s_!r} not found in the cleaned text")
            i, j = m.start(), m.end()
        else:
            i = context.find(s_, pos)
            if i < 0:
                raise ValueError(f"unit {s_!r} not found in the cleaned text")
            j = i + len(s_)
        out.append([k for k, w in enumerate(words) if i < w.end and w.start < j])
        pos = j
    return out


def word_shift(sae: str, dia: str, s_scores: list, d_scores: list) -> dict[int, float]:
    """AAVE word position -> (SAE span score - AAVE span score) / 2, for the words of replaced spans with both scores."""
    out = {}
    for o in sv.diff_ops(sv.tokens(sae), sv.tokens(dia)):
        if o.tag != "replace":
            continue
        a, s = MECH._span_mean(d_scores, o.j1, o.j2), MECH._span_mean(s_scores, o.i1, o.i2)
        if a is None or s is None:
            continue
        for j in range(o.j1, o.j2):
            out[j] = (s - a) / 2
    return out


def shifted_info(words_per_unit: list[list[int]], info: list[float], shift: dict[int, float]) -> list[float]:
    """Each unit's self-information plus the mean shift over its words (0 for words outside replaced spans)."""
    return [v + (float(np.mean([shift.get(w, 0.0) for w in ws])) if ws else 0.0) for ws, v in zip(words_per_unit, info)]


class Hooked:
    """Selective Context (compress.make_selective_context) with its phrase self-information passed through a shift."""

    def __init__(self, path_gpt2: str):
        from dialect_compression.compress import make_selective_context

        self.sc = make_selective_context(path_gpt2)
        self.calls, self.shift, self.text = 0, None, None
        orig = self.sc._lexical_unit

        def hooked(sents):
            s, p, t = orig(sents)
            self.calls += 1
            if self.shift:
                ctx = self.sc.beautify_context(self.text)
                p.self_info = shifted_info(unit_words(self.text, ctx, list(p.text)), [float(x) for x in p.self_info], self.shift)
            return s, p, t

        self.sc._lexical_unit = hooked

    def __call__(self, text: str, shift: dict | None, cfg) -> dict:
        from dialect_compression.compress import sc_compress

        self.text, self.shift = text, shift
        before = self.calls
        res = sc_compress(self.sc, text, RHO, cfg["compress"]["sc_reduce_level"], cfg["compress"]["sc_max_gpt2_tokens"])
        if res.get("compressed_prompt") is not None and self.calls == before:
            raise SystemExit("the hook did not run: Selective Context no longer calls _lexical_unit")
        return res


def neutral_units(st, cfg) -> list[dict]:
    """Usable AAVE passages with their SAE twin, scorer_analysis scores and k_text."""
    from dialect_compression.study import text_units

    sc_scores = MECH.load_scores(st, "SC")
    units = {(u["pos"], u["rendering"]): u for u in text_units(st.items(), st.rendered(), cfg) if u["corpus"] == "squad"}
    out = []
    for (pos, g), u in sorted(units.items()):
        if g != "A" or (pos, "S") not in units:
            continue
        s_sc, a_sc = sc_scores.get(f"squad:{pos}:S"), sc_scores.get(f"squad:{pos}:A")
        if s_sc is None or a_sc is None:
            continue
        out.append({**u, "sae": units[(pos, "S")]["text"], "shift": word_shift(units[(pos, "S")]["text"], u["text"], s_sc, a_sc)})
    return out


def step_neutral_check(st, cfg) -> None:
    from dialect_compression.compress import _path, record

    saved = RC.load_retention(st, ("SC",), (RHO,))
    hk = Hooked(_path(cfg, "gpt2"))
    same, changed, n = 0, 0, 0
    for u in neutral_units(st, cfg)[:CHECK_N]:
        ref = saved.get(f"squad:{u['pos']}:A:SC:{RHO}", {}).get("compressed")
        plain = record({**u, "job_id": "check"}, hk(u["text"], None, cfg), 0.0).get("compressed")
        if ref is None or plain is None:
            continue
        n += 1
        same += plain == ref
        neutral = record({**u, "job_id": "check"}, hk(u["text"], u["shift"], cfg), 0.0).get("compressed")
        changed += neutral != plain
    if n == 0 or same != n:
        raise SystemExit(f"hooked SC without a shift reproduced {same} of {n} saved outputs; it must reproduce all")
    write_json(st.p(OUT, "results", "neutral_check.json"), {"passages": n, "reproduced": same, "changed_by_shift": changed, "hook_calls": hk.calls})
    print(f"[sc-mech] check: {same} of {n} saved SC outputs reproduced exactly; the shift changes {changed} of {n}")


def step_neutral_compress(st, cfg) -> None:
    import time

    from dialect_compression.compress import _path, record

    if not st.p(OUT, "results", "neutral_check.json").exists():
        raise SystemExit("run neutral-check first")
    f = st.p(OUT, "compress", "NSC.jsonl")
    if f.exists():
        raise SystemExit(f"{f} exists; NSC runs once")
    hk = Hooked(_path(cfg, "gpt2"))
    rows = []
    for u in neutral_units(st, cfg):
        t0 = time.perf_counter()
        job = {k: v for k, v in u.items() if k not in ("sae", "shift")} | {"job_id": f"squad:{u['pos']}:A:NSC:{RHO}", "compressor": "NSC", "rho": RHO}
        rows.append({**record(job, hk(u["text"], u["shift"], cfg), time.perf_counter() - t0), "shifted_words": len(u["shift"])})
    write_jsonl(f, rows)
    print(f"[sc-mech] NSC: {len(rows)} AAVE passages; excluded {sum(r.get('compressed') is None for r in rows)}")


def step_neutral_prepare(st, cfg) -> None:
    from dialect_compression.study import text_units

    if st.p(OUT, "prompts_neutral.jsonl").exists():
        raise SystemExit("prompts exist; prepare runs once")
    nsc = {r["job_id"]: r for r in read_jsonl(st.p(OUT, "compress", "NSC.jsonl"))}
    units = [u for u in text_units(st.items(), st.rendered(), cfg) if u["corpus"] == "squad" and u["rendering"] == "A"]
    jobs = [{**u, "job_id": f"squad:{u['pos']}:A:RNSC:{RHO}", "compressor": "RNSC", "rho": RHO, "match_key": f"squad:{u['pos']}:A:NSC:{RHO}"}
            for u in units if f"squad:{u['pos']}:A:NSC:{RHO}" in nsc]
    rnd = RB.matched_random(jobs, nsc, False)
    chk = RB.keep_check(rnd, nsc)
    RC.require_equal_counts("RNSC", chk)
    write_jsonl(st.p(OUT, "compress", "RNSC.jsonl"), rnd)
    comp = {k: v.get("compressed") for k, v in nsc.items()} | {r["job_id"]: r.get("compressed") for r in rnd}
    tx = [("A", c, lambda p, c=c: comp.get(f"squad:{p}:A:{c}:{RHO}")) for c in ("NSC", "RNSC")]
    pr = RC.prompt_rows(OUT, st.items(), st.rendered(), read_json(st.p("passage_only", "sets.json"))["primary"], tx)
    write_jsonl(st.p(OUT, "prompts_neutral.jsonl"), pr)
    info = {"prompts_per_model": len(pr), "RNSC_check": chk,
            "keep_rate_NSC": float(np.mean([v["achieved_keep_rate"] for v in nsc.values() if v.get("achieved_keep_rate") is not None]))}
    write_json(st.p(OUT, "results", "prepare_neutral.json"), info)
    print(f"[sc-mech] {info}")


def step_generate(st, cfg, model: str, n: int) -> None:
    from dialect_compression.generate import run

    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(OUT, "prompts_neutral.jsonl")), i, n), model, cfg, out_path=st.p(OUT, "gen", "neutral", model, f"shard_{i:03d}.jsonl"))
    print(f"[sc-mech] {model} shard {i}/{n}: {len(rows) - 1} new answers")


def step_neutral_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    models = cfg["generate"]["main_models"]
    items = st.items()
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    base = RC.saved_answers(st, models)
    res = {"status": "exploratory, oracle (needs the SAE text); no tests", "prepare": read_json(st.p(OUT, "results", "prepare_neutral.json")), "cells": {}}
    for m in models:
        a = dict(base[m])
        a.update(RC.new_answers(st, OUT, "neutral", m))
        for q in qs:   # the SAE side of NSC is SC's normal output, and of RNSC it is own_length_random's RSC
            for c, sc in (("NSC", "SC"), ("RNSC", "RSC")):
                if (q["pos"], "S", sc) in a:
                    a[(q["pos"], "S", c)] = a[(q["pos"], "S", sc)]
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, "A", c) for c in ("SC", "RSC", "NSC", "RNSC")}
            cells = {c: RB.cell(it[c], qmap, B, seed) for c in it}
            cells["NSC-SC"] = RC.diff_cell(it["NSC"], it["SC"], qmap, B, seed)
            cells["NSC-RNSC"] = RC.diff_cell(it["NSC"], it["RNSC"], qmap, B, seed)
            cells["SC-RSC"] = RC.diff_cell(it["SC"], it["RSC"], qmap, B, seed)
            ex = {q: (it["NSC"][q] - it["RNSC"][q]) - (it["SC"][q] - it["RSC"][q]) for q in set(it["NSC"]) & set(it["RNSC"]) & set(it["SC"]) & set(it["RSC"])}
            cells["excess change"] = RB.cell(ex, qmap, B, seed)
            res["cells"][f"{name}|{m}"] = {k: {x: y for x, y in v.items() if x != "p"} for k, v in cells.items()}
    write_json(st.p(OUT, "results", "neutral.json"), res)
    cols = ("SC", "NSC", "RNSC", "NSC-SC", "NSC-RNSC", "SC-RSC", "excess change")
    L = ["# Selective Context with a dialect-neutral score (exploratory oracle, no tests)", "",
         f"Prepare: {res['prepare']}. 95% paired cluster-bootstrap intervals; flip difference (phi) and gap change (gamma).", ""]
    L += RC.table(["Measure", "Model", *cols], [[*k.split("|"), *(RB.fmt(v[c]) for c in cols)] for k, v in res["cells"].items()])
    save(st, "selective_context_mechanism_neutral.md", L)


STEPS = {"cpu": step_cpu, "neutral-check": step_neutral_check, "neutral-compress": step_neutral_compress,
         "neutral-prepare": step_neutral_prepare, "neutral-analyze": step_neutral_analyze}


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if len(a) == 1 and a[0] in STEPS:
        STEPS[a[0]](st, cfg)
    elif a[:1] == ["generate"] and len(a) == 3:
        step_generate(st, cfg, a[1], int(a[2]))
    else:
        raise SystemExit(f"usage: selective_context_mechanism.py {' | '.join(STEPS)} | generate <model> <nshards>")


if __name__ == "__main__":
    sys.exit(main())
