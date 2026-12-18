"""indian_english (exploratory, nice-to-have 9): Indian English retention at full scale.

Scope: the rendering_audit and retention cells for rendering C. Every SQuAD validation passage is rendered into Indian
English (Multi-VALUE IndianDialect with its meaning-preserving feature subset,
render.disabled_features) exactly like an rendering_audit passage: set_seed(86 + k) with k = paragraph number,
quotation protection, the 1.3 length check, sentence fallback and the no-coreference fallback.
Questions are not rendered (they matter only for accuracy, which indian_english does not run).

The usable Indian English passages are compressed with L1, L2 and SC at the three retention keep rates, and R is
matched to L2 on the same text (seeded by the passage's k_text and rendering C). The SAE twins are the
retention compressions of the same SAE passages (same compressor, rate and code), read from runs/retention.
Delta_s (Indian English minus SAE twin) and r are computed as in retention, clustered by passage, with 95%
intervals, outside every Holm family; also the partial-word sensitivity, the analyses without
no-coreference passages and without any fallback passages, achieved keep rates, rendering methods,
marker counts and survival by feature type.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, write_json, write_jsonl

EXP = "indian_english"
ALL_C = ("L1", "L2", "SC", "R")


def _dialect(cfg) -> tuple[str, str]:
    return cfg["indian_english"]["dialect"], cfg["indian_english"]["dialect_class"]


# ---------------------------------------------------------------- rendering (CPU array)

def build_render_jobs(items: dict, cfg) -> list[dict]:
    d, cls = _dialect(cfg)
    off = cfg["render"]["k_offsets"]["squad_passage"]
    return [{"job_id": f"passage:{p['pos']}:{d}", "kind": "passage", "pos": p["pos"], "k": off + p["pos"],
             "dialect": d, "dialect_class": cls, "text": p["context"]} for p in items["passages"]]


def step_render_jobs(st) -> None:
    jobs = build_render_jobs(st.items(), st.cfg)
    write_jsonl(st.p(EXP, "render", "jobs.jsonl"), jobs)
    print(f"indian_english render jobs: {len(jobs)} SQuAD validation passages into {_dialect(st.cfg)[1]} (planned 2,067)")


def rendered(st, exclude_methods: tuple = ()) -> dict:
    r = read_json(st.p(EXP, "render", "rendered.json"))
    if exclude_methods:
        r = {k: ({**v, "ok": False} if v.get("method") in exclude_methods else v) for k, v in r.items()}
    return r


def usable(rend: dict, pos: int, d: str) -> str | None:
    r = rend.get(f"passage:{pos}:{d}")
    return r["text"] if r and r.get("ok") else None


def step_render_collect(st) -> None:
    from .summaries import marker_summary, rendering_summary

    rows = {}
    for f in sorted(st.p(EXP, "render", "shards").glob("shard_*.jsonl")):
        for r in read_jsonl(f):
            rows[r["job_id"]] = r
    jobs = read_jsonl(st.p(EXP, "render", "jobs.jsonl"))
    missing = [j["job_id"] for j in jobs if j["job_id"] not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} indian_english render jobs missing, e.g. {missing[:3]}")
    write_json(st.p(EXP, "render", "rendered.json"), rows)
    d, cls = _dialect(st.cfg)
    summ = rendering_summary(rows)
    mk = marker_summary(st.items()["passages"], rows, {"render": {**st.cfg["render"], "dialects": {d: cls}}}, (d,))
    write_json(st.p(EXP, "render", "summary.json"), summ)
    write_json(st.p(EXP, "render", "markers.json"), mk)
    v = summ[f"passage_{d}"]
    print(f"indian_english rendered {len(rows)} passages; whole {v['whole']}, sentence fallback {v['sentence_fallback']}, "
          f"no-coref {v['no_coref']} ({v['no_coref_sentences']} sentences), too long {v['too_long']}, failed {v['failed']}; "
          f"quote-protected {v['quote_protected']}")
    m = mk[d]
    print(f"  markers {d} ({cls}): {m['passages']} usable passages, mean {m['mean']:.1f}, median {m['median']:.0f}; "
          f">= 3: {m['share_ge3']:.2f}; {len(m['types'])} feature types fired")
    if m["disabled_fired"]:
        raise SystemExit(f"switched-off features appear in the indian_english rule logs: {m['disabled_fired']}")


# ---------------------------------------------------------------- compression (GPU arrays)

def build_compress_jobs(st) -> dict[str, list[dict]]:
    d, _ = _dialect(st.cfg)
    off = st.cfg["render"]["k_offsets"]["squad_passage"]
    rend = rendered(st)
    units = [{"corpus": "squad", "pos": p["pos"], "rendering": d, "text": txt, "k_text": off + p["pos"]}
             for p in st.items()["passages"] for txt in [usable(rend, p["pos"], d)] if txt is not None]
    jobs = {c: [] for c in st.cfg["compress"]["compressors"]}
    for c in jobs:
        for rho in st.cfg["compress"]["rates"]:
            for u in units:
                jobs[c].append({**u, "job_id": f"squad:{u['pos']}:{d}:{c}:{rho}", "compressor": c, "rho": rho})
    return jobs


def step_compress_jobs(st) -> None:
    for c, js in build_compress_jobs(st).items():
        write_jsonl(st.p(EXP, "compress", f"jobs_{c}.jsonl"), js)
        print(f"indian_english {c}: {len(js)} jobs ({len(st.cfg['compress']['rates'])} keep rates)")


def step_compress_collect(st) -> None:
    from .compress import random_control
    from .gen import _merge_shards

    rows = {c: _merge_shards(st, EXP, c) for c in st.cfg["compress"]["compressors"]}
    l2 = {r["job_id"]: r for r in rows["L2"]}
    jobs = [{**j, "job_id": j["job_id"].replace(":L2:", ":R:"), "compressor": "R", "match_key": j["job_id"]}
            for j in read_jsonl(st.p(EXP, "compress", "jobs_L2.jsonl"))]
    write_jsonl(st.p(EXP, "compress", "R.jsonl"), random_control(jobs, l2))
    failed = {c: sum(r.get("compressed") is None for r in rs) for c, rs in rows.items()}
    print(f"indian_english: {sum(len(v) for v in rows.values())} compressions (failed: {failed}), {len(jobs)} R")


def load_comp(st) -> dict:
    """SAE twins from retention (squad, rendering S) and the Indian English compressions from indian_english."""
    out = {}
    for c in ALL_C:
        for r in read_jsonl(st.p("retention", "compress", f"{c}.jsonl")):
            if r.get("corpus") == "squad" and r.get("rendering") == "S":
                out[r["job_id"]] = r
        for r in read_jsonl(st.p(EXP, "compress", f"{c}.jsonl")):
            out[r["job_id"]] = r
    return out


# ---------------------------------------------------------------- analysis

def _comp(comp, pos, g, c, rho):
    r = comp.get(f"squad:{pos}:{g}:{c}:{rho}")
    return r.get("compressed") if r else None


def pairs(items, rend, d):
    for p in items["passages"]:
        dia = usable(rend, p["pos"], d)
        if dia is not None:
            yield p["pos"], p["context"], dia


def retention(items, rend, comp, d, c, rho, partial_as_kept=False) -> dict[int, float]:
    vals = {}
    for pos, sae, dia in pairs(items, rend, d):
        cs, cd = _comp(comp, pos, "S", c, rho), _comp(comp, pos, d, c, rho)
        if cs is None or cd is None:
            continue
        v = M.delta_s_text(sae, dia, cs, cd, partial_as_kept)
        if v is not None:
            vals[pos] = v
    return vals


def _cell(vals: dict, B: int, seed: int) -> dict:
    if len(vals) < 2:
        return {"estimate": None, "n": len(vals)}
    v = np.array([vals[k] for k in sorted(vals)], dtype=float)
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(v),
            "share_positive": float((v > 0).mean()), "share_negative": float((v < 0).mean())}


def ratio(items, rend, comp, d, c, rho, B, seed) -> dict:
    ps = list(pairs(items, rend, d))
    fs = sv.FreqStrata([s for _, s, _ in ps])
    cnts = [M.ratio_counts_text(sae, dia, cd, fs) for pos, sae, dia in ps
            for cd in [_comp(comp, pos, d, c, rho)] if cd is not None]
    if not cnts:
        return {"r": None}
    est, draws = S.bootstrap(M.ratio_stat(np.array(cnts)), len(cnts), B, seed)
    return {"r": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(cnts)}


def by_feature_type(items, rend, comp, d, rho, top: int = 15) -> dict:
    acc: dict = {}
    for pos, sae, dia in pairs(items, rend, d):
        rr = rend.get(f"passage:{pos}:{d}")
        st_, dt_ = sv.tokens(sae), sv.tokens(dia)
        ops = [o for o in sv.diff_ops(st_, dt_) if o.tag == "replace"]
        types = [sv.type_op(o, st_, len(sae), rr.get("rules", [])) for o in ops]
        for c in ALL_C:
            cs, cd = _comp(comp, pos, "S", c, rho), _comp(comp, pos, d, c, rho)
            if cs is None or cd is None:
                continue
            ks = sv.survived(sv.word_survival(st_, sv.tokens(cs)))
            kd = sv.survived(sv.word_survival(dt_, sv.tokens(cd)))
            for o, t in zip(ops, types):
                acc.setdefault(t, {}).setdefault(c, []).append(kd[o.j1:o.j2].mean() - ks[o.i1:o.i2].mean())
    ranked = sorted(acc, key=lambda t: -len(acc[t].get("L1", [])))[:top]
    return {t: {c: {"mean": float(np.mean(v)), "ops": len(v)} for c, v in acc[t].items()} for t in ranked}


def keep_rates(comp, d, usable_pos: set) -> dict:
    """Mean achieved keep rate per rendering, compressor and rate, over the passages usable in d."""
    acc: dict = {}
    for r in comp.values():
        kr = r.get("achieved_keep_rate")
        if r.get("rendering") not in ("S", d) or r.get("pos") not in usable_pos or kr is None or not r.get("n_words") or kr != kr:
            continue
        acc.setdefault(f"{r['rendering']}|{r['compressor']}|{r['rho']}", []).append(kr)
    return {k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in sorted(acc.items())}


def measure(st, items, comp, exclude_methods: tuple = ()) -> dict:
    cfg = st.cfg
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    d, _ = _dialect(cfg)
    rend = rendered(st, exclude_methods)
    rho0 = cfg["compress"]["confirmatory_rate"]
    res = {"cells": {}, "partial_kept": {}, "ratio": {}, "excluded_methods": list(exclude_methods)}
    for rho in cfg["compress"]["rates"]:
        for c in ALL_C:
            res["cells"][f"{c}|{rho}"] = _cell(retention(items, rend, comp, d, c, rho), B, seed)
            if rho == rho0 and not exclude_methods:
                res["partial_kept"][f"{c}|{rho}"] = _cell(retention(items, rend, comp, d, c, rho, True), B, seed)
                res["ratio"][f"{c}|{rho}"] = ratio(items, rend, comp, d, c, rho, B, seed)
    if not exclude_methods:
        res["by_feature_type"] = by_feature_type(items, rend, comp, d, rho0)
        res["keep_rates"] = keep_rates(comp, d, {pos for pos, _, _ in pairs(items, rend, d)})
    return res


def analyze(st) -> dict:
    items, comp = st.items(), load_comp(st)
    res = {"main": measure(st, items, comp),
           "no_coref": measure(st, items, comp, ("no_coref",)),
           "no_fallback": measure(st, items, comp, ("sentence_fallback", "no_coref")),
           "rendering": read_json(st.p(EXP, "render", "summary.json")),
           "markers": read_json(st.p(EXP, "render", "markers.json"))}
    write_json(st.p(EXP, "results", "indian_english.json"), res)
    write_report(st, res)
    return res


def _ci(v: dict | None, digits: int = 4) -> str:
    if not v or v.get("estimate") is None:
        return "n/a"
    lo, hi = v["ci95"]
    return f"{v['estimate']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def write_report(st, res: dict) -> None:
    cfg = st.cfg
    d, cls = _dialect(cfg)
    rho0 = cfg["compress"]["confirmatory_rate"]
    main = res["main"]
    rv = res["rendering"].get(f"passage_{d}", {})
    mk = res["markers"].get(d, {})
    L = ["# indian_english Indian English retention (exploratory; outside every Holm family)", "",
         f"Config SHA-256: `{cfg.hash}`. Rendering {d} = `{cls}` with {mk.get('features_off')} features off. "
         "No human audit in the main study. "
         "SAE twins are the retention compressions of the same passages. 95% intervals clustered by passage.", "",
         "## Rendering", "",
         f"Passages {rv.get('n')}: whole {rv.get('whole')}, sentence fallback {rv.get('sentence_fallback')}, "
         f"no-coreference {rv.get('no_coref')} ({rv.get('no_coref_sentences')} sentences), too long {rv.get('too_long')}, "
         f"failed {rv.get('failed')}; quote-protected {rv.get('quote_protected')}. Usable passages with markers: "
         f"{mk.get('passages')}; markers per passage mean {mk.get('mean', 0):.1f}, median {mk.get('median', 0):.0f}, "
         f"share with at least 3 {mk.get('share_ge3', 0):.2f}; {len(mk.get('types', {}))} feature types fired.", "",
         "## Delta_s, Indian English minus SAE twin", "",
         "| Compressor | Rate | Delta_s [95% interval] | n | share > 0 / < 0 | without no-coref | without any fallback |",
         "|---|---|---|---|---|---|---|"]
    for k, v in main["cells"].items():
        c, rho = k.split("|")
        sh = "n/a" if v.get("estimate") is None else f"{v['share_positive']:.2f} / {v['share_negative']:.2f}"
        L.append(f"| {c} | {rho} | {_ci(v)} | {v.get('n')} | {sh} | {_ci(res['no_coref']['cells'].get(k))} | "
                 f"{_ci(res['no_fallback']['cells'].get(k))} |")
    L += ["", f"## At keep rate {rho0}: partial words counted as kept, and the retention ratio r", "",
          "| Compressor | Delta_s, partial kept | r [95% interval] | n |", "|---|---|---|---|"]
    for c in ALL_C:
        k = f"{c}|{rho0}"
        r = main["ratio"].get(k, {})
        rr = "n/a" if r.get("r") is None else f"{r['r']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
        L.append(f"| {c} | {_ci(main['partial_kept'].get(k))} | {rr} | {r.get('n')} |")
    L += ["", "## Achieved keep rates over the usable Indian English passages (S: their SAE twins, from retention)", "", "| Rendering, compressor, rate | Mean | n |", "|---|---|---|"]
    for k, v in main["keep_rates"].items():
        L.append(f"| {k} | {v['mean']:.3f} | {v['n']} |")
    L += ["", f"## Survival difference by feature type at {rho0} (top 15 by L1 ops)", "",
          "| Feature type | " + " | ".join(ALL_C) + " |", "|---|" + "---|" * len(ALL_C)]
    for t, byc in main["by_feature_type"].items():
        L.append(f"| {t} | " + " | ".join(f"{byc[c]['mean']:+.3f} ({byc[c]['ops']})" if c in byc else "n/a" for c in ALL_C) + " |")
    L += ["", "## Marker types fired (rule-log entries)", "", "| Feature | Entries |", "|---|---|"]
    for t, n in mk.get("types", {}).items():
        L.append(f"| {t} | {n} |")
    p = st.p(EXP, "report", "indian_english_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
