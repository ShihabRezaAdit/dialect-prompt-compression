"""Exploratory: the scorer_analysis scorer analysis on the rendered_vs_natural rendered tweets, and the
tie-averaged Spearman correlation for the original scorer_analysis results (correction of the tie handling).

scorer_analysis related, for every replaced span, the dialect-minus-twin difference of each compressor's own word score
to the survival difference of the matching compressor at keep rate 0.5, on rendered SQuAD and natural
tweets. Here the same analysis runs on the rendered_vs_natural rendered tweets and on the natural AAE of the same tweets
(the 14,980 tweets present in every rendered_vs_natural cell), side by side. scorer_analysis's code is imported, not copied
(mechanism.L1Scorer, L2Scorer, SCScorer, score_texts, op_table, analyze); no fixed module or setting
changes. SAE tweets keep their scorer_analysis scores; shard 0 of each scorer re-scores 200 of them as a check.

Spearman: scorer_analysis ranks with argsort(argsort(x)), which orders tied values arbitrarily (many survival
differences are exactly 0). Every table gives that value ("scorer_analysis method") next to the tie-averaged Spearman
(average ranks, Pearson correlation of the ranks). The tie-averaged values are also computed, read-only,
for the original scorer_analysis results; runs/mechanism/ is not changed.

Steps (from the repository root; run_main.sh rendered_vs_natural_m and rendered_vs_natural_m-analyze submit them):
  score   --scorer L1|L2|SC [--shard i --nshards n]   GPU, env-compress (L1, L2) or env-sc (SC)
  analyze                                             CPU, env-stats

Reads:  configs/main.yaml; runs/rendering_audit/items.json, runs/rendering_audit/render/rendered.json; runs/retention/compress/*.jsonl;
        runs/rendered_vs_natural/render/rendered.json, runs/rendered_vs_natural/compress/{L1,L2,SC,R}.jsonl, runs/rendered_vs_natural/results/rendered_vs_natural.json;
        runs/mechanism/scores/*/shard_*.jsonl, runs/mechanism/meetingbank_counts.json, runs/mechanism/results/mechanism.json
Writes: runs/rendered_vs_natural_scorer_analysis/scores/<S>/shard_*.jsonl and check_sae.jsonl (score);
        runs/rendered_vs_natural_scorer_analysis/results/rendered_vs_natural_scorer_analysis.json, runs/rendered_vs_natural_scorer_analysis/results/scorer_analysis_spearman_ties.json,
        runs/rendered_vs_natural_scorer_analysis/report/rendered_vs_natural_scorer_analysis_report.md (analyze)
"""
import argparse
import os
import sys

import numpy as np

from dialect_compression import mechanism as MECHANISM
from dialect_compression import metrics as M
from dialect_compression import survival as sv
from dialect_compression import rendered_vs_natural as RENDERED_VS_NATURAL
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl
from dialect_compression.plan_record import fixed_check, fixed_summary
from dialect_compression.study import Study, load_compressed, pair_texts, shard

OUT = "rendered_vs_natural_scorer_analysis"
SHARDS = {"L1": 4, "L2": 1, "SC": 4}   # scorer_analysis used 8, 2, 8 for 38,667 texts; here 17,165 short tweets
N_CHECK = 200                          # SAE tweets re-scored in shard 0 as a determinism check
N_COMMON = 14980                       # tweets in every rendered_vs_natural cell (rendered_vs_natural report); the analysis stops otherwise
TOL = 1e-12


# ---------------------------------------------------------------- Spearman

def avg_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 0..n-1 with tied values given the mean of their ranks."""
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return ((end - cnt + end - 1) / 2.0)[inv]


def spearman_pair(rows: list[dict], feature: str, surv_key: str, q: int = 5) -> dict:
    """The (feature, survival) points of mechanism.summarize, with scorer_analysis's Spearman and the tie-averaged one."""
    pts = [(r[feature], r[surv_key]) for r in rows if r.get(feature) is not None and r.get(surv_key) is not None]
    if len(pts) < max(q, 3):
        return {"ops": len(pts)}
    f = np.array([p[0] for p in pts])
    s = np.array([p[1] for p in pts])
    fr, sr = np.argsort(np.argsort(f)), np.argsort(np.argsort(s))
    fa, sa = avg_ranks(f), avg_ranks(s)
    tied = None if fa.std() == 0 or sa.std() == 0 else float(np.corrcoef(fa, sa)[0, 1])
    return {"ops": len(pts), "spearman_scorer_analysis_method": float(np.corrcoef(fr, sr)[0, 1]), "spearman_tie_averaged": tied,
            "share_survival_diff_zero": float(np.mean(s == 0)), "distinct_feature_values": int(len(np.unique(f))),
            "distinct_survival_values": int(len(np.unique(s)))}


PAIRS = [(f"score_{s}", f"surv_{c}") for s, c in MECHANISM.SCORER_COMPRESSOR.items()] + \
        [("mb_log_freq", "surv_L2"), ("mb_keep_share", "surv_L2")]


# ---------------------------------------------------------------- score (GPU)

def model_for(st, scorer: str):
    from dialect_compression.compress import _path
    return {"L1": lambda: MECHANISM.L1Scorer(_path(st.cfg, "llama2")), "L2": lambda: MECHANISM.L2Scorer(_path(st.cfg, "xlmr")),
            "SC": lambda: MECHANISM.SCScorer(_path(st.cfg, "gpt2"))}[scorer]()


def check_positions(st) -> list[int]:
    pos = sorted(RENDERED_VS_NATURAL.rendered_tweets(st))
    return sorted(int(p) for p in np.random.default_rng(86).choice(pos, N_CHECK, replace=False))


def cmd_score(st, scorer: str, i: int, n: int) -> None:
    rt = RENDERED_VS_NATURAL.rendered_tweets(st)
    units = [{"corpus": "tweets", "pos": p, "rendering": RENDERED_VS_NATURAL.RENDERING, "text": t} for p, t in sorted(rt.items())]
    part = shard(units, i, n)
    model = model_for(st, scorer)
    rows = MECHANISM.score_texts(model, part)
    write_jsonl(st.p(OUT, "scores", scorer, f"shard_{i:03d}.jsonl"), rows)
    print(f"[rendered_vs_natural-scorer_analysis score] {scorer} shard {i}/{n}: {len(rows)} rendered tweets, {sum(r['scores'] is None for r in rows)} failed")
    if i == 0:
        tw = {t["pos"]: t for t in st.items()["tweets"]}
        chk = [{"corpus": "tweets", "pos": p, "rendering": "SAE", "text": tw[p]["sae"]} for p in check_positions(st)]
        crow = MECHANISM.score_texts(model, chk)
        write_jsonl(st.p(OUT, "scores", scorer, "check_sae.jsonl"), crow)
        print(f"[rendered_vs_natural-scorer_analysis score] {scorer}: {len(crow)} SAE tweets re-scored for the determinism check")


# ---------------------------------------------------------------- analyze (CPU)

def load_rendered_scores(st, scorer: str) -> dict:
    out = {}
    for f in sorted(st.p(OUT, "scores", scorer).glob("shard_*.jsonl")):
        for r in read_jsonl(f):
            out[r["uid"]] = r["scores"]
    return out


def determinism(st, mechanism: dict) -> dict:
    res = {}
    for s in MECHANISM.SCORER_COMPRESSOR:
        f = st.p(OUT, "scores", s, "check_sae.jsonl")
        if not f.exists():
            res[s] = {"checked": 0}
            continue
        mx, words, differ, missing = 0.0, 0, 0, 0
        for r in read_jsonl(f):
            a, b = r["scores"], mechanism[s].get(r["uid"])
            if a is None or b is None or len(a) != len(b):
                missing += 1
                continue
            for x, y in zip(a, b):
                if x is None or y is None:
                    differ += int((x is None) != (y is None))
                    continue
                words += 1
                d = abs(x - y)
                mx = max(mx, d)
                differ += int(d > 0)
        res[s] = {"checked": N_CHECK, "texts_not_comparable": missing, "words": words, "words_differing": differ,
                  "max_abs_difference": mx}
    return res


def common_set(st, items, retention, rendered_vs_natural_c, rt) -> tuple[set, dict]:
    """Tweets with natural and rendered Delta_s in every rendered_vs_natural cell (as rendered_vs_natural.analyze builds the cells)."""
    tw = {t["pos"]: t for t in items["tweets"]}
    get = lambda src, k: (src.get(k) or {}).get("compressed")  # noqa: E731
    common, ns = None, {}
    for rho in st.cfg["compress"]["rates"]:
        for c in RENDERED_VS_NATURAL.COMP:
            both = set()
            nat_n = ren_n = 0
            for p, rtext in rt.items():
                t = tw[p]
                cs = get(retention, f"tweets:{p}:SAE:{c}:{rho}")
                if cs is None:
                    continue
                cn, cr = get(retention, f"tweets:{p}:AAE:{c}:{rho}"), get(rendered_vs_natural_c, f"tweets:{p}:{RENDERED_VS_NATURAL.RENDERING}:{c}:{rho}")
                vn = M.delta_s_text(t["sae"], t["aae"], cs, cn) if cn is not None else None
                vr = M.delta_s_text(t["sae"], rtext, cs, cr) if cr is not None else None
                if vn is not None and vr is not None:
                    both.add(p)
            ns[f"{c}|{rho}"] = len(both)
            common = both if common is None else common & both
    return common or set(), ns


def cmd_analyze(st) -> None:
    out_dir = st.p(OUT, "results")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; results are never overwritten")
    cfg, mc, sc = st.cfg, st.cfg["mechanism"], st.cfg["stats"]
    rho, B, seed, q = mc["rate"], sc["bootstrap_resamples"], sc["bootstrap_seed"], mc["quantiles"]
    print(fixed_summary(fixed_check(cfg)))
    items, rendered = st.items(), st.rendered()
    retention = load_compressed(st)
    mechanism = {s: MECHANISM.load_scores(st, s) for s in MECHANISM.SCORER_COMPRESSOR}
    mbf = st.p("mechanism", "meetingbank_counts.json")
    mb = read_json(mbf) if mbf.exists() else None
    mechanism_res = read_json(st.p("mechanism", "results", "mechanism.json"))

    # 1. Original scorer_analysis, read-only: rebuild the op tables exactly as mech-analyze, check scorer_analysis's Spearman, add tie-averaged
    rows = {c: MECHANISM.op_table(list(pair_texts(items, rendered, c)), mechanism, retention, mb, rho, c) for c in ("squad", "tweets")}
    nw = {t["pos"]: len(sv.tokens(t["aae"])) for t in items["tweets"]}
    med = float(np.median(list(nw.values())))
    if med != mechanism_res.get("median_aae_words"):
        raise SystemExit(f"median AAE words {med} != scorer_analysis's {mechanism_res.get('median_aae_words')}")
    rows["tweets_short"] = [r for r in rows["tweets"] if nw[r["cluster"]] <= med]
    rows["tweets_long"] = [r for r in rows["tweets"] if nw[r["cluster"]] > med]
    ties = {}
    for corpus, rs in rows.items():
        ties[corpus] = {}
        for feat, surv in PAIRS:
            v = spearman_pair(rs, feat, surv, q)
            rep = mechanism_res["results"].get(corpus, {}).get(feat, {})
            if "spearman_scorer_analysis_method" in v:
                if rep.get("n_ops") is not None and rep["n_ops"] < v["ops"]:
                    raise SystemExit(f"scorer_analysis {corpus} {feat}: more points ({v['ops']}) than scorer_analysis's spans ({rep['n_ops']})")
                if abs(v["spearman_scorer_analysis_method"] - rep.get("spearman_op_level", float("nan"))) > TOL:
                    raise SystemExit(f"scorer_analysis {corpus} {feat}: recomputed Spearman {v['spearman_scorer_analysis_method']} != "
                                     f"mechanism.json {rep.get('spearman_op_level')}")
            ties[corpus][feat] = {**v, "survival": surv}
    write_json(st.p(OUT, "results", "scorer_analysis_spearman_ties.json"),
               {"config_sha256": cfg.hash, "rate": rho, "note": "read-only; runs/mechanism unchanged", "results": ties})
    print("[rendered_vs_natural-scorer_analysis] scorer_analysis Spearman reproduced for every corpus and feature; tie-averaged values written")

    # 2. rendered_vs_natural rendered versus natural on the common tweets
    rt = RENDERED_VS_NATURAL.rendered_tweets(st)
    rendered_vs_natural_c = {r["job_id"]: r for c in RENDERED_VS_NATURAL.COMP for r in read_jsonl(st.p("rendered_vs_natural", "compress", f"{c}.jsonl"))}
    common, ns = common_set(st, items, retention, rendered_vs_natural_c, rt)
    rendered_vs_natural_rep = read_json(st.p("rendered_vs_natural", "results", "rendered_vs_natural.json"))
    bad = {k: (n, rendered_vs_natural_rep["cells"][k]["n"]) for k, n in ns.items() if n != rendered_vs_natural_rep["cells"][k]["n"]}
    if bad:
        raise SystemExit(f"recomputed rendered_vs_natural cell sizes differ from rendered_vs_natural.json: {bad}")
    if len(common) != N_COMMON:
        raise SystemExit(f"tweets in every rendered_vs_natural cell: {len(common)}, expected {N_COMMON}")
    tw = {t["pos"]: t for t in items["tweets"]}
    ren = {s: load_rendered_scores(st, s) for s in MECHANISM.SCORER_COMPRESSOR}
    coverage = {s: {"texts": len(v), "expected": len(rt), "failed": sum(x is None for x in v.values())} for s, v in ren.items()}
    for s, v in coverage.items():
        if v["texts"] != v["expected"]:
            raise SystemExit(f"{s}: {v['texts']} rendered tweets scored, expected {v['expected']}; re-run the missing shard")
    nat_pairs = [(p, tw[p]["sae"], tw[p]["aae"]) for p in sorted(common)]
    rows_n = MECHANISM.op_table(nat_pairs, mechanism, retention, None, rho, "tweets")
    # rendered: re-key so that op_table's tweet groups (SAE, AAE) read the SAE twin and the rendered text
    K = "tweets_rendered"
    sc_r = {s: {**{f"{K}:{p}:SAE": mechanism[s].get(f"tweets:{p}:SAE") for p in common},
                **{f"{K}:{p}:AAE": ren[s].get(f"tweets:{p}:{RENDERED_VS_NATURAL.RENDERING}") for p in common}} for s in MECHANISM.SCORER_COMPRESSOR}
    comp_r = {}
    for p in common:
        for c in MECHANISM.SCORER_COMPRESSOR.values():
            comp_r[f"{K}:{p}:SAE:{c}:{rho}"] = retention.get(f"tweets:{p}:SAE:{c}:{rho}")
            comp_r[f"{K}:{p}:AAE:{c}:{rho}"] = rendered_vs_natural_c.get(f"tweets:{p}:{RENDERED_VS_NATURAL.RENDERING}:{c}:{rho}")
    rows_r = MECHANISM.op_table([(p, tw[p]["sae"], rt[p]) for p in sorted(common)], sc_r, comp_r, None, rho, K)
    by = {"tweets_natural": rows_n, "tweets_rendered": rows_r}
    res = MECHANISM.analyze(by, B, seed, q)
    for corpus, rs in by.items():
        for feat, surv in PAIRS[:3]:
            v = spearman_pair(rs, feat, surv, q)
            r = res[corpus][feat]
            if r.get("spearman_op_level") is not None and abs(r["spearman_op_level"] - v["spearman_scorer_analysis_method"]) > TOL:
                raise SystemExit(f"{corpus} {feat}: Spearman mismatch")
            r["spearman_tie_averaged"] = v.get("spearman_tie_averaged")
            r["share_survival_diff_zero"] = v.get("share_survival_diff_zero")
    out = {"config_sha256": cfg.hash, "rate": rho, "tweets": len(common), "rendered_vs_natural_cell_sizes": ns,
           "coverage_rendered": coverage, "determinism_check_sae": determinism(st, mechanism), "results": res}
    write_json(st.p(OUT, "results", "rendered_vs_natural_scorer_analysis.json"), out)
    write_report(st, out, ties)
    print(f"[rendered_vs_natural-scorer_analysis] report -> {st.p(OUT, 'report', 'rendered_vs_natural_scorer_analysis_report.md')}")


def write_report(st, out: dict, ties: dict) -> None:
    f4 = lambda x: "" if x is None else f"{x:.4f}"  # noqa: E731
    f3 = lambda x: "" if x is None else f"{x:.3f}"  # noqa: E731
    L = ["# scorer_analysis scorer analysis on the rendered_vs_natural rendered tweets (exploratory)", "",
         f"Config SHA-256: `{out['config_sha256']}`. Keep rate {out['rate']}. Tweets in every rendered_vs_natural cell: {out['tweets']}.", "",
         "Each value is the dialect-minus-SAE-twin difference for a replaced span, averaged per tweet, with a 95% "
         "cluster-bootstrap interval; survival differences are for the matching compressor. Natural and rendered AAE "
         "are on the same tweets; their replaced spans differ. Spearman (scorer_analysis method) ranks ties arbitrarily; "
         "tie-averaged gives tied values their mean rank.", "",
         "## Coverage (rendered tweets)", "", "| Scorer | Scored | Expected | Failed |", "|---|---|---|---|"]
    for s, v in out["coverage_rendered"].items():
        L.append(f"| {s} | {v['texts']} | {v['expected']} | {v['failed']} |")
    L += ["", "Determinism check (200 SAE tweets re-scored against their scorer_analysis scores):", "",
          "| Scorer | Words compared | Words differing | Max absolute difference | Texts not comparable |", "|---|---|---|---|---|"]
    for s, v in out["determinism_check_sae"].items():
        L.append(f"| {s} | {v.get('words', '')} | {v.get('words_differing', '')} | {v.get('max_abs_difference', '')} | {v.get('texts_not_comparable', '')} |")
    for corpus, r in out["results"].items():
        L += ["", f"## {corpus}", "", "| Feature | Mean difference | 95% interval | Tweets | Spans | Spearman (scorer_analysis method) | "
              "Spearman (tie-averaged) | Survival difference 0 |", "|---|---|---|---|---|---|---|---|"]
        for k, v in r.items():
            if v.get("n_clusters"):
                L.append(f"| {k} | {v['estimate']:.4f} | [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] | {v['n_clusters']} | {v['n_ops']} | "
                         f"{f3(v.get('spearman_op_level'))} | {f3(v.get('spearman_tie_averaged'))} | {f3(v.get('share_survival_diff_zero'))} |")
        for k, v in r.items():
            if v.get("survival_by_quantile"):
                L += ["", f"Survival difference by quintile of {k}:", "", "| Quintile | Feature mean | Survival difference | Spans |", "|---|---|---|---|"]
                for qq in v["survival_by_quantile"]:
                    L.append(f"| {qq['quantile']} | {qq['feature_mean']:.4f} | {qq['survival_diff_mean']:.4f} | {qq['ops']} |")
    L += ["", "## Tie-averaged Spearman for the original scorer_analysis results (read-only; runs/mechanism unchanged)", "",
          "| Corpus | Feature | Survival of | Points | Spearman (scorer_analysis method, as reported) | Spearman (tie-averaged) | Survival difference 0 |",
          "|---|---|---|---|---|---|---|"]
    for corpus, r in ties.items():
        for feat, v in r.items():
            if "spearman_scorer_analysis_method" in v:
                L.append(f"| {corpus} | {feat} | {v['survival']} | {v['ops']} | {f3(v['spearman_scorer_analysis_method'])} | "
                         f"{f3(v['spearman_tie_averaged'])} | {f3(v['share_survival_diff_zero'])} |")
    p = st.p(OUT, "report", "rendered_vs_natural_scorer_analysis_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["score", "analyze"])
    ap.add_argument("--scorer", choices=list(SHARDS))
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int)
    a = ap.parse_args()
    st = Study(load(os.environ.get("DIALECT_COMPRESSION_CONFIG", "configs/main.yaml")))
    if a.step == "score":
        if not a.scorer:
            ap.error("score: --scorer is required")
        i = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
        n = a.nshards or SHARDS[a.scorer]
        if not 0 <= i < n:
            ap.error(f"shard index {i} not in 0..{n - 1}")
        cmd_score(st, a.scorer, i, n)
    else:
        cmd_analyze(st)


if __name__ == "__main__":
    sys.exit(main())
