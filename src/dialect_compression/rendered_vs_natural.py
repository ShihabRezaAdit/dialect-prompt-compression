"""rendered_vs_natural (exploratory): rendered versus natural AAE on the same tweets, and the matched-feature check.

Why: on SQuAD (AAVE rendered by Multi-VALUE) L1 and L2 lean one way, on REAL-AAE tweets (natural AAE)
the other way. Two things differ between the corpora: how the dialect was produced (rules versus
speakers) and the domain (encyclopedic passages versus tweets). rendered_vs_natural separates them by rendering the
SAE side of every REAL-AAE study pair into AAVE with the same cleaned Multi-VALUE subset as rendering_audit, and
compressing the rendered tweets with L1, L2, SC and R at the three keep rates. For each tweet there
are then three versions: SAE, rendered AAVE and natural AAE. Delta_s (dialect minus SAE twin, the
primary measure) is computed for rendered and for natural AAE on the same tweets and compared paired
by tweet. If rendered tweets lean like SQuAD, the difference comes from how the dialect was produced;
if they lean like natural tweets, from the domain. No human audit.

Matched-feature check: SQuAD, natural tweets and rendered tweets are compared only on marker types
present in all of them. A replace op is typed by the same word rules on every corpus (matched_type),
never by rule logs, so the typing is symmetric; a type needs a minimum number of ops in each corpus to
be compared (rendered_vs_natural.matched_min_ops). Zero copula is a deletion (no dialect word survives to be measured), so Delta_s cannot
cover it; its op counts are reported.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, write_json, write_jsonl

EXP = "rendered_vs_natural"
RENDERING = "RAAE"          # rendered AAVE version of a tweet's SAE side
COMP = ("L1", "L2", "SC", "R")

COPULA = {"is", "are", "am", "was", "were", "be", "being", "been", "s", "re", "m"}


def _norms(toks):
    """Case-folded words with straight and curly apostrophes joined: ["ain", "t"] -> ["ain't"]."""
    out, i = [], 0
    while i < len(toks):
        w = toks[i].norm.replace("’", "'")
        if i + 1 < len(toks) and toks[i + 1].norm == "t" and w in ("ain", "don", "doesn", "can", "won", "isn", "aren", "wasn"):
            out.append(w + "'t")
            i += 2
            continue
        out.append(w)
        i += 1
    return out


def matched_type(sae_span, dia_span) -> str | None:
    """Type of a replace op from its SAE and dialect words (same rule on every corpus), or None."""
    s, d = _norms(sae_span), _norms(dia_span)
    if any(w in ("ain't", "aint") for w in d):
        return "aint"
    if "be" in d and "be" not in s and any(w in COPULA for w in s):
        return "invariant_be"
    if "done" in d and not any(w in ("done", "do", "does", "did") for w in s):
        return "completive_done"
    if "was" in d and "were" in s:
        return "was_for_were"
    if any(w in ("don't", "dont") for w in d) and "doesn't" in s:
        return "dont_for_doesnt"
    if len(s) == 1 and len(d) == 1 and s[0] != d[0] and s[0] in (d[0] + "s", d[0] + "es"):
        return "verb_s_absence"
    return None


def zero_copula_ops(sae_toks, dia_toks) -> int:
    return sum(1 for o in sv.diff_ops(sae_toks, dia_toks)
               if o.tag == "delete" and all(t.norm in COPULA for t in sae_toks[o.i1:o.i2]))


# ---------------------------------------------------------------- rendering (CPU array)

def build_render_jobs(items: dict, cfg) -> list[dict]:
    """The SAE side of every REAL-AAE study pair, rendered like an rendering_audit passage (sentence fallback,
    quotation protection, length check), seed rendered_vs_natural.k_offset + REAL-AAE row."""
    off = cfg["rendered_vs_natural"]["k_offset"]
    d, cls = next(iter(cfg["render"]["dialects"].items()))
    return [{"job_id": f"tweet:{t['pos']}:{d}", "kind": "tweet", "pos": t["pos"], "k": off + t["row"],
             "dialect": d, "dialect_class": cls, "text": t["sae"]} for t in items["tweets"]]


def step_render_jobs(st) -> None:
    jobs = build_render_jobs(st.items(), st.cfg)
    write_jsonl(st.p(EXP, "render", "jobs.jsonl"), jobs)
    print(f"rendered_vs_natural render jobs: {len(jobs)} (planned 17,279 SAE tweets into AAVE)")


def rendered_tweets(st) -> dict[int, str]:
    """pos -> rendered AAVE text, for tweets rendered without failure (method recorded)."""
    r = read_json(st.p(EXP, "render", "rendered.json"))
    return {v["pos"]: v["text"] for v in r.values() if v.get("ok") and v.get("text")}


def step_render_collect(st) -> None:
    rendered = {}
    for f in sorted(st.p(EXP, "render", "shards").glob("shard_*.jsonl")):
        for r in read_jsonl(f):
            rendered[r["job_id"]] = r
    jobs = read_jsonl(st.p(EXP, "render", "jobs.jsonl"))
    missing = [j["job_id"] for j in jobs if j["job_id"] not in rendered]
    if missing:
        raise SystemExit(f"{len(missing)} rendered_vs_natural render jobs missing, e.g. {missing[:3]}")
    write_json(st.p(EXP, "render", "rendered.json"), rendered)
    items = {t["pos"]: t for t in st.items()["tweets"]}
    methods: dict = {}
    changed = 0
    for r in rendered.values():
        m = r.get("method") or "failed"
        methods[m if r.get("ok") or m == "too_long" else "failed"] = methods.get(m if r.get("ok") or m == "too_long" else "failed", 0) + 1
        if r.get("ok") and any(o.tag == "replace" for o in sv.diff_ops(sv.tokens(items[r["pos"]]["sae"]), sv.tokens(r["text"]))):
            changed += 1
    summ = {"tweets": len(rendered), "by_method": methods, "with_replace_op": changed}
    write_json(st.p(EXP, "render", "summary.json"), summ)
    print(f"rendered_vs_natural rendered {len(rendered)} tweets; by method {methods}; usable with at least one replaced word {changed}")


# ---------------------------------------------------------------- compression (GPU arrays)

def build_compress_jobs(st) -> dict[str, list[dict]]:
    items = {t["pos"]: t for t in st.items()["tweets"]}
    off = st.cfg["render"]["k_offsets"]["tweet_row"]
    units = [{"corpus": "tweets", "pos": p, "rendering": RENDERING, "text": txt, "k_text": off + items[p]["row"]}
             for p, txt in sorted(rendered_tweets(st).items())]
    jobs = {c: [] for c in st.cfg["compress"]["compressors"]}
    for c in jobs:
        for rho in st.cfg["compress"]["rates"]:
            for u in units:
                jobs[c].append({**u, "job_id": f"tweets:{u['pos']}:{RENDERING}:{c}:{rho}", "compressor": c, "rho": rho})
    return jobs


def step_compress_jobs(st) -> None:
    for c, js in build_compress_jobs(st).items():
        write_jsonl(st.p(EXP, "compress", f"jobs_{c}.jsonl"), js)
        print(f"rendered_vs_natural {c}: {len(js)} jobs ({len(st.cfg['compress']['rates'])} keep rates)")


def step_compress_collect(st) -> None:
    for c in st.cfg["compress"]["compressors"]:
        jobs = read_jsonl(st.p(EXP, "compress", f"jobs_{c}.jsonl"))
        rows = {r["job_id"]: r for f in sorted(st.p(EXP, "compress", c).glob("shard_*.jsonl")) for r in read_jsonl(f)}
        missing = [j["job_id"] for j in jobs if j["job_id"] not in rows]
        if missing:
            raise SystemExit(f"rendered_vs_natural {c}: {len(missing)} compressions missing, e.g. {missing[:3]}; re-run that shard")
        write_jsonl(st.p(EXP, "compress", f"{c}.jsonl"), [rows[j["job_id"]] for j in jobs])
        print(f"rendered_vs_natural {c}: {len(rows)} compressions collected")
    from .compress import random_control
    l2 = {r["job_id"]: r for r in read_jsonl(st.p(EXP, "compress", "L2.jsonl"))}
    jobs = [{**j, "job_id": j["job_id"].replace(":L2:", ":R:"), "compressor": "R", "match_key": j["job_id"]}
            for j in read_jsonl(st.p(EXP, "compress", "jobs_L2.jsonl"))]
    write_jsonl(st.p(EXP, "compress", "R.jsonl"), random_control(jobs, l2))
    print(f"rendered_vs_natural R: {len(jobs)} texts, matched to L2")


# ---------------------------------------------------------------- analysis

def _paired(a: dict, b: dict, B: int, seed: int) -> dict:
    """Mean of b, mean of a and mean of (b - a) over keys present in both, with 95% intervals."""
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return {"n": len(keys)}
    va, vb = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    out = {"n": len(keys)}
    for name, v in (("natural", va), ("rendered", vb), ("rendered_minus_natural", vb - va)):
        est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
        out[name] = {"estimate": est, "ci95": S.percentile_ci(draws, 0.95)}
    return out


def matched_table(groups: dict[str, list[tuple]], comp_of, rho: float, B: int, seed: int, min_ops: int) -> dict:
    """groups: corpus label -> [(cluster, sae, dia, gS, gD, corpus key)]. Per matched type, corpus and
    compressor: span-level s_D - s_S averaged per cluster, with a 95% cluster-bootstrap interval."""
    acc: dict = {}
    zero_cop: dict = {}
    for label, pairs in groups.items():
        zc = 0
        for cl, sae, dia, gS, gD, ck in pairs:
            st_, dt_ = sv.tokens(sae), sv.tokens(dia)
            ops = [o for o in sv.diff_ops(st_, dt_) if o.tag == "replace"]
            zc += zero_copula_ops(st_, dt_)
            typed = [(o, matched_type(st_[o.i1:o.i2], dt_[o.j1:o.j2])) for o in ops]
            typed = [(o, t) for o, t in typed if t]
            if not typed:
                continue
            for c in COMP:
                cs, cd = comp_of(ck, cl, gS, c, rho), comp_of(ck, cl, gD, c, rho)
                if cs is None or cd is None:
                    continue
                ks = sv.survived(sv.word_survival(st_, sv.tokens(cs)))
                kd = sv.survived(sv.word_survival(dt_, sv.tokens(cd)))
                for o, t in typed:
                    acc.setdefault(t, {}).setdefault(label, {}).setdefault(c, {}).setdefault(cl, []).append(
                        float(kd[o.j1:o.j2].mean() - ks[o.i1:o.i2].mean()))
        zero_cop[label] = zc
    res = {"min_ops": min_ops, "zero_copula_deletions": zero_cop, "types": {}}
    for t, by in acc.items():
        row = {}
        for label, byc in by.items():
            row[label] = {}
            for c, clusters in byc.items():
                v = np.array([np.mean(x) for _, x in sorted(clusters.items())])
                n_ops = sum(len(x) for x in clusters.values())
                cell = {"ops": n_ops, "clusters": len(v)}
                if len(v) >= 2:
                    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
                    cell.update(estimate=est, ci95=S.percentile_ci(draws, 0.95))
                row[label][c] = cell
        comparable = all(row.get(lb, {}).get("L1", {}).get("ops", 0) >= min_ops for lb in groups)
        res["types"][t] = {"comparable": comparable, "by_corpus": row}
    return res


def analyze(st) -> dict:
    from .study import load_compressed, pair_texts

    cfg, sc = st.cfg, st.cfg["stats"]
    B, seed = sc["bootstrap_resamples"], sc["bootstrap_seed"]
    items, rendered = st.items(), st.rendered()
    retention = load_compressed(st)
    rendered_vs_natural = {r["job_id"]: r for c in COMP for r in read_jsonl(st.p(EXP, "compress", f"{c}.jsonl"))}
    rt = rendered_tweets(st)
    tw = {t["pos"]: t for t in items["tweets"]}

    def get(ck, pos, g, c, rho):
        src = rendered_vs_natural if g == RENDERING else retention
        r = src.get(f"{ck}:{pos}:{g}:{c}:{rho}")
        return r.get("compressed") if r else None

    res = {"cells": {}, "n_rendered": len(rt)}
    for rho in cfg["compress"]["rates"]:
        for c in COMP:
            nat, ren = {}, {}
            for p, rtext in rt.items():
                t = tw[p]
                cs, cn, cr = get("tweets", p, "SAE", c, rho), get("tweets", p, "AAE", c, rho), get("tweets", p, RENDERING, c, rho)
                if cs is None:
                    continue
                if cn is not None:
                    v = M.delta_s_text(t["sae"], t["aae"], cs, cn)
                    if v is not None:
                        nat[p] = v
                if cr is not None:
                    v = M.delta_s_text(t["sae"], rtext, cs, cr)
                    if v is not None:
                        ren[p] = v
            res["cells"][f"{c}|{rho}"] = _paired(nat, ren, B, seed)
    rho0 = cfg["compress"]["confirmatory_rate"]
    groups = {
        "squad_rendered": [(pos, s, d, "S", "A", "squad") for pos, s, d in pair_texts(items, rendered, "squad")],
        "tweets_natural": [(p, tw[p]["sae"], tw[p]["aae"], "SAE", "AAE", "tweets") for p in rt],
        "tweets_rendered": [(p, tw[p]["sae"], rt[p], "SAE", RENDERING, "tweets") for p in rt],
    }
    res["matched_features"] = matched_table(groups, get, rho0, B, seed, cfg["rendered_vs_natural"]["matched_min_ops"])
    write_json(st.p(EXP, "results", "rendered_vs_natural.json"), res)
    write_report(st, res)
    return res


def write_report(st, res: dict) -> None:
    L = ["# rendered_vs_natural: rendered versus natural AAE on the same tweets (exploratory)", "",
         f"Config SHA-256: `{st.cfg.hash}`. Tweets with a usable rendering: {res['n_rendered']}.", "",
         "Delta_s = survival of the dialect span minus its SAE twin, averaged per tweet; positive means dialect "
         "words are kept more often. Natural and rendered AAE are compared on the same tweets (paired); 95% "
         "cluster-bootstrap intervals.", "",
         "| Compressor | Rate | Tweets | Natural AAE | Rendered AAVE | Rendered minus natural |", "|---|---|---|---|---|---|"]
    f = lambda d: f"{d['estimate']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"  # noqa: E731
    for k, v in res["cells"].items():
        c, rho = k.split("|")
        if "natural" in v:
            L.append(f"| {c} | {rho} | {v['n']} | {f(v['natural'])} | {f(v['rendered'])} | {f(v['rendered_minus_natural'])} |")
    mf = res["matched_features"]
    L += ["", f"## Matched-feature check at the confirmatory keep rate (types with at least {mf['min_ops']} ops in every corpus are comparable)", "",
          "| Type | Comparable | Corpus | Compressor | Ops | Delta_s | 95% interval |", "|---|---|---|---|---|---|---|"]
    for t, v in sorted(mf["types"].items()):
        for lb, byc in v["by_corpus"].items():
            for c, cell in byc.items():
                est = f"{cell['estimate']:+.4f}" if "estimate" in cell else ""
                ci = f"[{cell['ci95'][0]:+.4f}, {cell['ci95'][1]:+.4f}]" if "ci95" in cell else ""
                L.append(f"| {t} | {v['comparable']} | {lb} | {c} | {cell['ops']} | {est} | {ci} |")
    L += ["", f"Zero-copula deletions (not measurable by Delta_s): {mf['zero_copula_deletions']}"]
    p = st.p(EXP, "report", "rendered_vs_natural_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
