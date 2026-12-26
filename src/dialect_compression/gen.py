"""Second plan record: answer generation and its analyses. Nothing here runs before plan_record/plan_record_gen.md is committed, except the setup check,
whose result that plan record records.

  SETUP  mistral7b, gemma9b and the scale_precision FP8 models answer 200 non-study prompts twice in different batches:
         first with its SAE passage uncompressed, the second with it compressed by L1 at 0.5). Pass:
         at least 196 of 200 identical normalized answers. Noise floor: the share of the 100
         uncompressed prompts whose answer differs between the two runs. Fallback:
         a model that still fails after a fix is used for accuracy; its flips are reported next to
         the noise floor and, if the floor exceeds 5%, excluded from every family.
  passage_only     llama8b to gemma9b answer 10 Arm A prompts per question ({S, A} x {U, L1, L2, SC, R} at 0.5); F3:
         Delta_gamma and Delta_phi for {L1, L2, SC} x {llama8b..gemma9b} on AAVE, 24 tests, Holm, primary set
         (questions answer-preserved in AAVE); all questions secondary. H3/H3'/H4 rules as planned.
  marker_loss    H5: OLS of the compression-induced F1 change (dialect minus SAE) on the share of the
         passage's marker words deleted, with model, log passage length and achieved keep rate as
         covariates, paragraph-clustered standard errors; L1, L2, SC; Holm family of three.
  question_aware     LongLLMLingua (LL) compresses the SAE passage conditioned on the question in S and in A at
         0.5, R matched to each LL output; F2: Delta_a for LL (one test) with an exact McNemar check;
         llama8b to gemma9b answer {S, A} x {U, LL}; Arm B accuracy change and flips are secondary.
  protection     The mitigation (marker protection) is in protection.py and protect.py, under its own plan record
         (plan_record_protection.md); this module holds the generation and analysis code it shares with passage_only.
  scale_precision     Scale and precision (exploratory): llama8b_fp8 (8B FP8) and llama70b_fp8 (70B FP8) answer the passage_only prompts of
         2,000 primary-set questions drawn with default_rng(86); scale = llama70b_fp8 against llama8b_fp8, precision
         = llama8b (BF16) against llama8b_fp8, each on Delta_gamma and Delta_phi.
"""
from __future__ import annotations

import math

import numpy as np

from . import metrics as M
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, sha256_text, write_json, write_jsonl
from .generate import prompt_hash, squad_prompt
from .score import answer_survives, f1_score, normalize_answer

RHO = 0.5
ARM_A = ("L1", "L2", "SC", "R")
CONF = ("L1", "L2", "SC")
RENDER = ("S", "A")


# ---------------------------------------------------------------- shared helpers

def question_text(items, rendered, qpos: int, g: str) -> str | None:
    if g == "S":
        return items["questions"][qpos]["question"]
    r = rendered.get(f"question:{qpos}:{g}")
    return r["text"] if r and r.get("ok") else None


def passage_text(items, rendered, ppos: int, g: str) -> str | None:
    if g == "S":
        return items["passages"][ppos]["context"]
    r = rendered.get(f"passage:{ppos}:{g}")
    return r["text"] if r and r.get("ok") else None


def primary_set(items, rendered) -> list[int]:
    """Questions answer-preserved in AAVE: a gold answer is a substring of the normalized AAVE passage."""
    out = []
    for q in items["questions"]:
        dia = passage_text(items, rendered, q["ppos"], "A")
        if dia is not None and answer_survives(q["answers"], dia):
            out.append(q["pos"])
    return out


def scale_precision_questions(primary: list[int], n: int, seed: int = 86) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(primary), size=min(n, len(primary)), replace=False).tolist())


def comp_text(comp: dict, key: str) -> str | None:
    r = comp.get(key)
    return r.get("compressed") if r else None


# ---------------------------------------------------------------- setup check

def setup_items(train_paras: list[dict], lo: int, hi: int, q_per_par: int = 2, seed: int = 86) -> list[dict]:
    """Non-study items for the setup check: SQuAD train paragraphs at positions lo..hi of the seed-86
    shuffle (eligible paragraphs with at least two questions), questions chosen by the same generator,
    which first draws the question permutations of the 310 set-aside paragraphs and then continues."""
    rng = np.random.default_rng(seed)
    eligible = [p for p in train_paras if len(p["questions"]) >= q_per_par]
    order = rng.permutation(len(eligible))
    chosen = [eligible[i] for i in order[: hi + 1]]
    for p in chosen[:lo]:
        rng.permutation(len(p["questions"]))
    out = []
    for pos, p in enumerate(chosen[lo: hi + 1], start=lo):
        qperm = rng.permutation(len(p["questions"]))
        for j, i in enumerate(qperm[:q_per_par]):
            q = p["questions"][i]
            out.append({"pos": pos, "j": j, "pnum": p["pnum"], "context": p["context"], "qid": q["qid"],
                        "question": q["question"], "answers": q["answers"],
                        "condition": "U" if j == 0 else "L1"})
    return out


def setup_compress_jobs(items: list[dict]) -> list[dict]:
    return [{"job_id": f"setup:{it['pos']}:{it['j']}:L1:{RHO}", "corpus": "setup", "pos": it["pos"], "rendering": "S",
             "compressor": "L1", "rho": RHO, "text": it["context"]} for it in items if it["condition"] == "L1"]


def setup_prompts(items: list[dict], comp: dict) -> list[dict]:
    out = []
    for it in items:
        if it["condition"] == "U":
            passage = it["context"]
        else:
            passage = comp_text(comp, f"setup:{it['pos']}:{it['j']}:L1:{RHO}")
            if passage is None:
                raise SystemExit(f"setup check: L1 compression missing for train paragraph {it['pos']}")
        out.append({"pid": f"SETUP:{it['pos']}:{it['j']}", "condition": it["condition"],
                    "prompt": squad_prompt(passage, it["question"])})
    return out


def setup_result(run1: list[dict], run2: list[dict], cfg) -> dict:
    sc = cfg["setup_check"]
    a = {r["pid"]: r for r in run1 if not r.get("_meta")}
    b = {r["pid"]: r for r in run2 if not r.get("_meta")}
    keys = sorted(set(a) & set(b))
    same = [normalize_answer(a[k]["answer"]) == normalize_answer(b[k]["answer"]) for k in keys]
    u = [s for k, s in zip(keys, same) if a[k]["condition"] == "U"]
    ident = int(sum(same))
    noise = 1 - (sum(u) / len(u)) if u else None
    return {"prompts": len(keys), "identical": ident, "min_identical": sc["min_identical"],
            "max_tokens": cfg["generate"]["max_tokens"],
            "passed": len(keys) == 200 and ident >= sc["min_identical"],
            "noise_floor_uncompressed": noise, "noise_floor_max": sc["noise_floor_max"],
            "flips_usable": len(keys) == 200 and (ident >= sc["min_identical"] or (noise is not None and noise <= sc["noise_floor_max"]))}


# ---------------------------------------------------------------- passage_only (and scale_precision) prompts

def passage_only_prompts(items, rendered, comp, qpos_subset: set[int] | None = None, exp: str = "passage_only") -> list[dict]:
    out = []
    for q in items["questions"]:
        if qpos_subset is not None and q["pos"] not in qpos_subset:
            continue
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for c in ("U",) + ARM_A:
                if c == "U":
                    passage = passage_text(items, rendered, q["ppos"], g)
                else:
                    passage = comp_text(comp, f"squad:{q['ppos']}:{g}:{c}:{RHO}")
                if passage is None:
                    continue
                out.append({"pid": f"{exp}:{q['pos']}:{g}:{c}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g,
                            "condition": c, "prompt": squad_prompt(passage, qt)})
    return out


# ---------------------------------------------------------------- question_aware (Arm B)

def question_aware_compress_jobs(items, rendered, cfg) -> list[dict]:
    off = cfg["render"]["k_offsets"]["squad_question"]
    out = []
    for q in items["questions"]:
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            out.append({"job_id": f"armb:{q['pos']}:{g}:LL:{RHO}", "corpus": "armb", "pos": q["pos"], "rendering": g,
                        "compressor": "LL", "rho": RHO, "text": items["passages"][q["ppos"]]["context"],
                        "question_text": qt, "k_text": off + q["pos"]})
    return out


def question_aware_prompts(items, rendered, comp) -> list[dict]:
    """{S, A} x {U, LL} with the SAE passage; S-U is the passage_only S-U prompt and is taken from passage_only."""
    out = []
    for q in items["questions"]:
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for c in ("U", "LL"):
                if g == "S" and c == "U":
                    continue
                passage = (items["passages"][q["ppos"]]["context"] if c == "U"
                           else comp_text(comp, f"armb:{q['pos']}:{g}:LL:{RHO}"))
                if passage is None:
                    continue
                out.append({"pid": f"question_aware:{q['pos']}:{g}:{c}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g,
                            "condition": c, "prompt": squad_prompt(passage, qt)})
    return out


# ---------------------------------------------------------------- protection (mitigation)


# ---------------------------------------------------------------- generations

def load_answers(path_glob, drop_length_stops: bool = False) -> dict[str, str]:
    """pid -> extracted answer, from every shard file of one model and experiment; with drop_length_stops,
    answers stopped by max_tokens are left out."""
    out = {}
    for f in sorted(path_glob):
        for r in read_jsonl(f):
            if not r.get("_meta") and not (drop_length_stops and r.get("length_stop")):
                out[r["pid"]] = r["answer"]
    return out


def length_stop_cells(rows_by_model: dict[str, list[dict]], cap: float) -> dict:
    """Share of answers stopped by max_tokens per model, rendering and condition; cells above `cap` flagged."""
    out = {}
    for m, rows in rows_by_model.items():
        n: dict = {}
        k: dict = {}
        for r in rows:
            if r.get("_meta"):
                continue
            key = f"{m}|{r.get('rendering')}|{r.get('condition')}"
            n[key] = n.get(key, 0) + 1
            k[key] = k.get(key, 0) + int(bool(r.get("length_stop")))
        for key in sorted(n):
            out[key] = {"answers": n[key], "length_stops": k[key], "share": k[key] / n[key], "above_cap": k[key] / n[key] > cap}
    return out


def length_stop_lines(cells: dict, cap: float) -> list[str]:
    above = [k for k, v in cells.items() if v["above_cap"]]
    L = ["## Answers stopped by max_tokens", "",
         f"Cells above {cap:.0%}: {len(above)} of {len(cells)}" + (f" ({', '.join(above)})" if above else "") + ".", "",
         "| Model | Rendering | Condition | Answers | Length stops | Share |", "|---|---|---|---|---|---|"]
    for key, v in cells.items():
        m, g, c = key.split("|")
        L.append(f"| {m} | {g} | {c} | {v['answers']} | {v['length_stops']} | {v['share']:.2%}{' (above)' if v['above_cap'] else ''} |")
    return L + [""]


def _gen_rows(st, exp: str, model: str) -> list[dict]:
    return [r for f in sorted(st.p(exp, "gen", model).glob("shard_*.jsonl")) for r in read_jsonl(f)]


def answer_map(ans: dict[str, str], exp: str) -> dict[tuple, str]:
    """(qpos, rendering, condition) -> answer for one experiment's pids."""
    out = {}
    for pid, a in ans.items():
        parts = pid.split(":")
        if parts[0] == exp:
            out[(int(parts[1]), parts[2], parts[3])] = a
    return out


# ---------------------------------------------------------------- analysis

def _cell(items_v: dict[int, float], qmap: dict[int, int], B: int, seed: int, margin: float) -> dict:
    if not items_v:
        return {"n": 0}
    sums, counts = M.cluster_sums(items_v, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    eq, ci90 = S.tost_equivalent(draws, margin)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "ci90": ci90, "p": S.bootstrap_p(draws),
            "equivalent": eq, "n": int(counts.sum()), "clusters": len(sums)}


def directional_rule(cells: dict, holm: dict, need: int = 6) -> dict:
    pos = [k for k in cells if holm.get(k, {}).get("reject") and cells[k]["estimate"] > 0]
    neg = [k for k in cells if holm.get(k, {}).get("reject") and cells[k]["estimate"] < 0]
    return {"positive_significant": len(pos), "negative_significant": len(neg),
            "supported_widening": len(pos) >= need and not neg, "supported_narrowing": len(neg) >= need and not pos}


def passage_only_analysis(items, answers: dict[str, dict], qset: list[int], cfg, flips_usable: dict[str, bool]) -> dict:
    """answers[model] = answer_map for passage_only. F3 on the given question set (primary or all)."""
    st_ = cfg["stats"]
    B, seed, mg = st_["bootstrap_resamples"], st_["bootstrap_seed"], cfg["generate"]["margins"]
    qs = [items["questions"][i] for i in qset]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    cells, ref = {}, {}
    for m, a in answers.items():
        for c in ARM_A:
            for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
                cell = _cell(fn(qs, a, "A", c), qmap, B, seed, mg[f"delta_{name}"])
                key = f"{name}|{m}|{c}"
                (ref if c == "R" else cells)[key] = cell
    fam_keys = [k for k in cells if cells[k].get("n") and (k.startswith("gamma") or flips_usable.get(k.split("|")[1], True))]
    holm = S.holm({k: cells[k]["p"] for k in fam_keys}, st_["alpha"])
    for k in cells:
        cells[k]["in_family"] = k in fam_keys
        if k in holm:
            cells[k]["holm"] = holm[k]
    g = {k: v for k, v in cells.items() if k.startswith("gamma") and k in fam_keys}
    f = {k: v for k, v in cells.items() if k.startswith("phi") and k in fam_keys}
    return {"cells": cells, "reference_R": ref, "family_size": len(fam_keys),
            "H3": directional_rule(g, holm), "H4": directional_rule(f, holm),
            "excluded_flip_models": sorted(m for m, ok in flips_usable.items() if not ok)}


def accuracy_table(items, answers: dict[str, dict], qset: list[int]) -> dict:
    """EM and F1 against the SAE golds per model, rendering and condition."""
    from .score import exact_match
    out = {}
    qs = [items["questions"][i] for i in qset]
    for m, a in answers.items():
        for g in RENDER:
            for c in ("U",) + ARM_A:
                vals = [(exact_match(a[(q["pos"], g, c)], q["answers"]), f1_score(a[(q["pos"], g, c)], q["answers"]))
                        for q in qs if (q["pos"], g, c) in a]
                if vals:
                    v = np.array(vals)
                    out[f"{m}|{g}|{c}"] = {"EM": float(v[:, 0].mean()), "F1": float(v[:, 1].mean()), "n": len(vals)}
    return out


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust (CR1) standard errors."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    ids = np.unique(clusters)
    for c in ids:
        idx = clusters == c
        s_ = X[idx].T @ resid[idx]
        meat += np.outer(s_, s_)
    n, k, G = X.shape[0], X.shape[1], len(ids)
    corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 and n > k else 1.0
    V = corr * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def marker_loss_analysis(items, rendered, retention: dict, answers: dict[str, dict], qset: list[int], cfg) -> dict:
    """H5: per compressor, y = [F1_D(C) - F1_D(U)] - [F1_S(C) - F1_S(U)] on the AAVE primary set,
    predictor = share of the AAVE passage's marker words (dialect words of replace and insert ops)
    deleted by C at 0.5; covariates: model dummies, log passage length in words, achieved keep rate;
    paragraph-clustered SEs; two-sided t test with G - 1 df; Holm over L1, L2, SC."""
    from scipy.stats import t as tdist

    out, pvals = {}, {}
    models = sorted(answers)
    for c in CONF:
        share, klen, kr = {}, {}, {}
        for p in items["passages"]:
            dia = passage_text(items, rendered, p["pos"], "A")
            cd = comp_text(retention, f"squad:{p['pos']}:A:{c}:{RHO}")
            if dia is None or cd is None:
                continue
            st_, dt_ = sv.tokens(p["context"]), sv.tokens(dia)
            mk = [j for o in sv.diff_ops(st_, dt_) if o.tag in ("replace", "insert") for j in range(o.j1, o.j2)]
            if not mk:
                continue
            kept = sv.survived(sv.word_survival(dt_, sv.tokens(cd)))
            share[p["pos"]] = 1 - float(np.mean([kept[j] for j in mk]))
            klen[p["pos"]] = math.log(len(dt_))
            kr[p["pos"]] = retention[f"squad:{p['pos']}:A:{c}:{RHO}"]["achieved_keep_rate"]
        rows = []
        for mi, m in enumerate(models):
            a = answers[m]
            for qp in qset:
                q = items["questions"][qp]
                keys = [(qp, "A", c), (qp, "A", "U"), (qp, "S", c), (qp, "S", "U")]
                if q["ppos"] not in share or any(k not in a for k in keys):
                    continue
                g = q["answers"]
                y = (f1_score(a[keys[0]], g) - f1_score(a[keys[1]], g)) - (f1_score(a[keys[2]], g) - f1_score(a[keys[3]], g))
                rows.append((y, share[q["ppos"]], klen[q["ppos"]], kr[q["ppos"]], mi, q["ppos"]))
        if len(rows) < 10:
            out[c] = {"n": len(rows)}
            continue
        R = np.array(rows)
        dummies = [(R[:, 4] == i).astype(float) for i in range(1, len(models))]
        X = np.column_stack([np.ones(len(R)), R[:, 1], R[:, 2], R[:, 3]] + dummies)
        beta, se = ols_cluster(R[:, 0], X, R[:, 5])
        G = len(np.unique(R[:, 5]))
        tval = beta[1] / se[1] if se[1] > 0 else float("nan")
        p = float(2 * tdist.sf(abs(tval), df=max(1, G - 1)))
        out[c] = {"slope": float(beta[1]), "se": float(se[1]), "t": float(tval), "p": p, "n": len(R), "clusters": G,
                  "ci95": [float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])]}
        pvals[c] = p
    holm = S.holm(pvals, cfg["stats"]["alpha"])
    for c in pvals:
        out[c]["holm"] = holm[c]
        out[c]["supported"] = bool(holm[c]["reject"] and out[c]["slope"] < 0)
    return out


def question_aware_analysis(items, comp_b: dict, cfg, answers: dict[str, dict], passage_only_answers: dict[str, dict]) -> dict:
    """F2: Delta_a for LL on AAVE (one test, TOST if not rejected), R as reference, exact McNemar check;
    Arm B accuracy change and flips (secondary)."""
    from scipy.stats import binomtest

    st_ = cfg["stats"]
    B, seed, mg = st_["bootstrap_resamples"], st_["bootstrap_seed"], cfg["generate"]["margins"]
    res = {}
    for c in ("LL", "R"):
        cmap = {(int(k.split(":")[1]), k.split(":")[2]): v["compressed"] for k, v in comp_b.items()
                if k.startswith("armb:") and k.split(":")[3] == c and v.get("compressed") is not None}
        sums, counts, _ = M.answer_survival_arrays(items["questions"], cmap, "A")
        est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
        eq, ci90 = S.tost_equivalent(draws, mg["delta_a"])
        b_ = c_ = 0
        for q in items["questions"]:
            a, d = cmap.get((q["pos"], "S")), cmap.get((q["pos"], "A"))
            if a is None or d is None:
                continue
            sa, sd = answer_survives(q["answers"], a), answer_survives(q["answers"], d)
            b_ += int(sa and not sd)
            c_ += int(sd and not sa)
        mc = binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ else None
        res[c] = {"delta_a": est, "ci95": S.percentile_ci(draws, 0.95), "ci90": ci90, "p": S.bootstrap_p(draws),
                  "equivalent": eq, "n": int(counts.sum()), "mcnemar": {"S_only": b_, "A_only": c_, "p": mc}}
    p = res["LL"]["p"]
    res["H2"] = {"reject": p <= st_["alpha"], "supported": p <= st_["alpha"] and res["LL"]["delta_a"] > 0}
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    acc = {}
    for m, a in answers.items():
        a = dict(a)
        for (qp, g, cnd), v in passage_only_answers.get(m, {}).items():
            if g == "S" and cnd == "U":
                a[(qp, "S", "U")] = v
        for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
            acc[f"{name}|{m}|LL"] = _cell(fn(items["questions"], a, "A", "LL"), qmap, B, seed, mg[f"delta_{name}"])
    res["arm_b_accuracy"] = acc
    return res


def paired_diff(a: dict[int, float], b: dict[int, float], qmap, B, seed) -> dict:
    """Mean of b - a over shared items, clustered, with a 95% interval."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0}
    d = {k: b[k] - a[k] for k in keys}
    sums, counts = M.cluster_sums(d, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(keys)}


def scale_precision_analysis(items, answers: dict[str, dict], qset: list[int], cfg) -> dict:
    """Delta_gamma and Delta_phi per model on the scale_precision questions; scale = llama70b_fp8 - llama8b_fp8, precision = llama8b - llama8b_fp8."""
    st_ = cfg["stats"]
    B, seed, mg = st_["bootstrap_resamples"], st_["bootstrap_seed"], cfg["generate"]["margins"]
    qs = [items["questions"][i] for i in qset]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    res = {"cells": {}, "scale": {}, "precision": {}, "questions": len(qset)}
    ref, (small, large) = cfg["scale_precision"]["reference"], cfg["scale_precision"]["models"]
    for c in ARM_A:
        for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
            vals = {m: fn(qs, a, "A", c) for m, a in answers.items()}
            for m, v in vals.items():
                res["cells"][f"{name}|{m}|{c}"] = _cell(v, qmap, B, seed, mg[f"delta_{name}"])
            if small in vals and large in vals:
                res["scale"][f"{name}|{c}"] = paired_diff(vals[small], vals[large], qmap, B, seed)
            if small in vals and ref in vals:
                res["precision"][f"{name}|{c}"] = paired_diff(vals[small], vals[ref], qmap, B, seed)
    return res


def prompts_checksum(prompts: list[dict]) -> str:
    return sha256_text("".join(p["pid"] + prompt_hash(p["prompt"]) for p in prompts))


def flip_usability(setup: dict, models: list[str]) -> dict[str, bool]:
    """Llama-3.1-8B and Qwen2.5-14B are taken as usable; the other models as their setup check and its fallback found."""
    return {m: (setup.get(m, {}).get("flips_usable", True) if m in setup else True) for m in models}


# ================================================================ steps (run folders under runs/)

def _merge_shards(st, exp: str, c: str) -> list[dict]:
    jobs = read_jsonl(st.p(exp, "compress", f"jobs_{c}.jsonl"))
    rows = {r["job_id"]: r for f in sorted(st.p(exp, "compress", c).glob("shard_*.jsonl")) for r in read_jsonl(f)}
    missing = [j["job_id"] for j in jobs if j["job_id"] not in rows]
    if missing:
        raise SystemExit(f"{exp} {c}: {len(missing)} compressions missing, e.g. {missing[:3]}; re-run that shard")
    out = [rows[j["job_id"]] for j in jobs]
    write_jsonl(st.p(exp, "compress", f"{c}.jsonl"), out)
    return out


def _load(st, exp: str, cs) -> dict:
    out = {}
    for c in cs:
        f = st.p(exp, "compress", f"{c}.jsonl")
        if f.exists():
            for r in read_jsonl(f):
                out[r["job_id"]] = r
    return out


def step_download_gen(st) -> None:
    """Login node: free space check, then the six answer models at their pinned revisions and the SQuAD
    train split (setup-check items); writes data/revisions_gen.json."""
    import os
    import shutil

    from .config import model_path, now
    from .data import load_squad

    cfg = st.cfg
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    free_gb = shutil.disk_usage(hf).free / 1e9
    print(f"[download-gen] free space at {hf}: {free_gb:.0f} GB")
    hub = os.path.join(hf, "hub")
    missing = [m for m, v in cfg["generate"]["models"].items()
               if not os.path.isfile(os.path.join(hub, "models--" + v["repo"].replace("/", "--"), "snapshots", v["revision"], "config.json"))]
    if missing and free_gb < cfg["generate"]["min_free_gb"]:
        raise SystemExit(f"only {free_gb:.0f} GB free, {cfg['generate']['min_free_gb']} GB required before downloading {missing}")
    revs = {"utc": now(), "free_gb_before": round(free_gb, 1), "models": {}}
    for m, v in cfg["generate"]["models"].items():
        path = model_path(v["repo"], v["revision"])
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)
        revs["models"][m] = {"repo": v["repo"], "revision": v["revision"], "path": path, "gb": round(size / 1e9, 1)}
        print(f"[download-gen] {m}: {v['repo']} at {v['revision']} ({size / 1e9:.1f} GB)")
    train = load_squad(cfg, split="train")
    revs["squad_train"] = {"paragraphs": len(train), "questions": sum(len(p["questions"]) for p in train)}
    revs["free_gb_after"] = round(shutil.disk_usage(hf).free / 1e9, 1)
    write_json(cfg.path("data_dir", "revisions_gen.json"), revs)
    print(f"[download-gen] done; {revs['free_gb_after']:.0f} GB free")


def step_setup_items(st) -> None:
    from .data import load_squad

    sc = st.cfg["setup_check"]
    lo, hi = sc["train_positions"]
    items = setup_items(load_squad(st.cfg, split="train"), lo, hi, sc["questions_per_paragraph"])
    write_json(st.p("SETUP", "items.json"), {"items": items, "checksum": sha256_text("".join(i["qid"] for i in items))})
    write_jsonl(st.p("SETUP", "compress", "jobs_L1.jsonl"), setup_compress_jobs(items))
    print(f"setup check: {len(items)} questions from SQuAD train positions {lo}-{hi} "
          f"({sum(i['condition'] == 'U' for i in items)} uncompressed, {sum(i['condition'] == 'L1' for i in items)} with L1)")


def step_setup_collect(st) -> None:
    rows = _merge_shards(st, "SETUP", "L1")
    comp = {r["job_id"]: r for r in rows}
    prompts = setup_prompts(read_json(st.p("SETUP", "items.json"))["items"], comp)
    write_jsonl(st.p("SETUP", "prompts.jsonl"), prompts)
    print(f"setup check: {len(prompts)} prompts")


def step_setup_generate(st, model: str) -> None:
    """Two runs of the 200 prompts with one model load: in order with the configured batch size, then
    in reverse order in batches of 7, so every prompt is batched with different neighbours."""
    from .generate import load_llm, run

    prompts = read_jsonl(st.p("SETUP", "prompts.jsonl"))
    bundle = load_llm(model, st.cfg)
    for name, kw in (("run1", {}), ("run2", {"reverse": True, "batch_size": 7})):
        f = st.p("SETUP", "gen", model, f"{name}.jsonl")
        if f.exists():
            f.unlink()
        run(prompts, model, st.cfg, out_path=f, llm_bundle=bundle, **kw)
    print(f"[setup] {model}: two runs written")


def step_setup_report(st) -> dict:
    res = {}
    for m in st.cfg["setup_check"]["models"]:
        f1, f2 = st.p("SETUP", "gen", m, "run1.jsonl"), st.p("SETUP", "gen", m, "run2.jsonl")
        if not (f1.exists() and f2.exists()):
            res[m] = {"missing": True}
            continue
        res[m] = setup_result(read_jsonl(f1), read_jsonl(f2), st.cfg)
        print(f"[setup] {m}: {res[m]['identical']}/{res[m]['prompts']} identical; passed={res[m]['passed']}; "
              f"noise floor {res[m]['noise_floor_uncompressed']}")
    write_json(st.p("SETUP", "results", "setup_check.json"), res)
    return res


def step_passage_only_prompts(st) -> None:
    from .study import load_compressed

    items, rendered = st.items(), st.rendered()
    comp = load_compressed(st)
    prompts = passage_only_prompts(items, rendered, comp)
    write_jsonl(st.p("passage_only", "prompts.jsonl"), prompts)
    prim = primary_set(items, rendered)
    scale_precision_q = scale_precision_questions(prim, st.cfg["scale_precision"]["questions"])
    write_json(st.p("passage_only", "sets.json"), {"primary": prim, "scale_precision": scale_precision_q,
                                         "checksums": {"primary": sha256_text(str(prim)), "scale_precision": sha256_text(str(scale_precision_q)),
                                                       "passage_only_prompts": prompts_checksum(prompts)}})
    scale_precision_set = set(scale_precision_q)
    write_jsonl(st.p("scale_precision", "prompts.jsonl"), [p for p in prompts if p["qpos"] in scale_precision_set])
    print(f"passage_only: {len(prompts)} prompts per model (planned up to 105,700); primary set {len(prim)} questions; "
          f"scale_precision: {len(scale_precision_q)} questions, {sum(p['qpos'] in scale_precision_set for p in prompts)} prompts per model")


def step_generate(st, exp: str, model: str, i: int, n: int) -> None:
    from .generate import run
    from .study import shard

    prompts = shard(read_jsonl(st.p(exp, "prompts.jsonl")), i, n)
    out = st.p(exp, "gen", model, f"shard_{i:03d}.jsonl")
    rows = run(prompts, model, st.cfg, out_path=out)
    print(f"[generate] {exp} {model} shard {i}/{n}: {len(rows) - 1} new answers")


def answers_of(st, exp: str, model: str, expected: list[dict] | None = None, drop_length_stops: bool = False) -> dict[str, str]:
    if drop_length_stops:
        return load_answers(st.p(exp, "gen", model).glob("shard_*.jsonl"), drop_length_stops=True)
    ans = load_answers(st.p(exp, "gen", model).glob("shard_*.jsonl"))
    if expected is not None:
        missing = [p["pid"] for p in expected if p["pid"] not in ans]
        if missing:
            raise SystemExit(f"{exp} {model}: {len(missing)} answers missing, e.g. {missing[:3]}; re-run those shards")
    return ans


def step_question_aware_jobs(st) -> None:
    jobs = question_aware_compress_jobs(st.items(), st.rendered(), st.cfg)
    write_jsonl(st.p("question_aware", "compress", "jobs_LL.jsonl"), jobs)
    print(f"question_aware: {len(jobs)} LL compressions (planned 21,140 minus failed question renderings)")


def step_question_aware_collect(st) -> None:
    from .compress import random_control

    ll = {r["job_id"]: r for r in _merge_shards(st, "question_aware", "LL")}
    jobs = [{**j, "job_id": j["job_id"].replace(":LL:", ":R:"), "compressor": "R", "match_key": j["job_id"]}
            for j in read_jsonl(st.p("question_aware", "compress", "jobs_LL.jsonl"))]
    write_jsonl(st.p("question_aware", "compress", "R.jsonl"), random_control(jobs, ll))
    prompts = question_aware_prompts(st.items(), st.rendered(), ll)
    write_jsonl(st.p("question_aware", "prompts.jsonl"), prompts)
    print(f"question_aware: {len(ll)} LL and {len(jobs)} R compressions; {len(prompts)} new prompts per model")


def _fmt(c: dict, key="estimate") -> str:
    if not c or c.get(key) is None:
        return "n/a"
    lo, hi = c["ci95"]
    return f"{c[key]:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def step_analyze_passage_only(st) -> None:
    from .study import load_compressed

    cfg, items, rendered = st.cfg, st.items(), st.rendered()
    sets = read_json(st.p("passage_only", "sets.json"))
    prompts = read_jsonl(st.p("passage_only", "prompts.jsonl"))
    setup = read_json(st.p("SETUP", "results", "setup_check.json"))
    ans = {m: answer_map(answers_of(st, "passage_only", m, prompts), "passage_only") for m in cfg["generate"]["main_models"]}
    usable = flip_usability(setup, list(ans))
    res = {"primary": passage_only_analysis(items, ans, sets["primary"], cfg, usable),
           "all_questions": passage_only_analysis(items, ans, list(range(len(items["questions"]))), cfg, usable),
           "accuracy_primary": accuracy_table(items, ans, sets["primary"]),
           "setup_check": setup, "flips_usable": usable}
    cap = cfg["generate"]["length_stop_max"]
    res["length_stop_cells"] = length_stop_cells({m: _gen_rows(st, "passage_only", m) for m in ans}, cap)
    ans_x = {m: answer_map(answers_of(st, "passage_only", m, drop_length_stops=True), "passage_only") for m in ans}
    res["primary_excluding_length_stops"] = passage_only_analysis(items, ans_x, sets["primary"], cfg, usable)
    res["marker_loss"] = marker_loss_analysis(items, rendered, load_compressed(st), ans, sets["primary"], cfg)
    write_json(st.p("passage_only", "results", "passage_only.json"), res)
    pr = res["primary"]
    L = ["# passage_only accuracy and flips (F3), marker_loss (F4)", "", f"Config SHA-256: `{cfg.hash}`. Primary set: {len(sets['primary'])} questions answer-preserved in AAVE.", "",
         f"F3 family: {pr['family_size']} tests (Holm). H3: {pr['H3']}. H4: {pr['H4']}.",
         f"Models whose flips are excluded (setup-check fallback): {pr['excluded_flip_models'] or 'none'}.", "",
         "| Measure | Model | Compressor | Estimate [95% CI] | p | Holm reject | Equivalent | n |", "|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(pr["cells"].items()):
        name, m, comp = k.split("|")
        L.append(f"| {name} | {m} | {comp} | {_fmt(c)} | {c.get('p', float('nan')):.4f} | {c.get('holm', {}).get('reject', '')} | {c.get('equivalent', '')} | {c.get('n')} |")
    L += ["", "R (reference, outside the family):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(pr["reference_R"].items())]
    px = res["primary_excluding_length_stops"]
    L += ["", "## Primary set without answers stopped by max_tokens (secondary)", "",
          f"F3 family: {px['family_size']} tests (Holm). H3: {px['H3']}. H4: {px['H4']}.", "",
          "| Measure | Model | Compressor | Estimate [95% CI] | p | Holm reject | n |", "|---|---|---|---|---|---|---|"]
    for k, c in sorted(px["cells"].items()):
        name, m, comp = k.split("|")
        L.append(f"| {name} | {m} | {comp} | {_fmt(c)} | {c.get('p', float('nan')):.4f} | {c.get('holm', {}).get('reject', '')} | {c.get('n')} |")
    L += [""] + length_stop_lines(res["length_stop_cells"], cap)
    L += ["", "## marker_loss (H5)", "", "| Compressor | Slope | 95% CI | p | Holm reject | Supported | n |", "|---|---|---|---|---|---|---|"]
    for c, v in res["marker_loss"].items():
        if "slope" in v:
            L.append(f"| {c} | {v['slope']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p']:.4f} | {v['holm']['reject']} | {v['supported']} | {v['n']} |")
    p = st.p("passage_only", "report", "passage_only_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-passage_only] report -> {p}")


def step_analyze_question_aware(st) -> None:
    cfg, items = st.cfg, st.items()
    comp_b = _load(st, "question_aware", ("LL", "R"))
    question_aware_p = read_jsonl(st.p("question_aware", "prompts.jsonl"))
    passage_only_p = read_jsonl(st.p("passage_only", "prompts.jsonl"))
    ans = {m: answer_map(answers_of(st, "question_aware", m, question_aware_p), "question_aware") for m in cfg["generate"]["main_models"]}
    passage_only_a = {m: answer_map(answers_of(st, "passage_only", m, passage_only_p), "passage_only") for m in cfg["generate"]["main_models"]}
    res = question_aware_analysis(items, comp_b, cfg, ans, passage_only_a)
    cap = cfg["generate"]["length_stop_max"]
    res["length_stop_cells"] = length_stop_cells({m: _gen_rows(st, "question_aware", m) for m in ans}, cap)
    ans_x = {m: answer_map(answers_of(st, "question_aware", m, drop_length_stops=True), "question_aware") for m in ans}
    passage_only_a_x = {m: answer_map(answers_of(st, "passage_only", m, drop_length_stops=True), "passage_only") for m in ans}
    res["excluding_length_stops"] = question_aware_analysis(items, comp_b, cfg, ans_x, passage_only_a_x)
    write_json(st.p("question_aware", "results", "question_aware.json"), res)
    L = ["# question_aware Arm B (F2)", "", f"Config SHA-256: `{cfg.hash}`.", "",
         f"Delta_a LL: {_fmt({'estimate': res['LL']['delta_a'], 'ci95': res['LL']['ci95']})}, p = {res['LL']['p']:.4f}, "
         f"equivalent: {res['LL']['equivalent']}, McNemar {res['LL']['mcnemar']}. H2: {res['H2']}.",
         f"Delta_a R (reference): {_fmt({'estimate': res['R']['delta_a'], 'ci95': res['R']['ci95']})}.", "",
         "Arm B accuracy change and flips (secondary):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["arm_b_accuracy"].items())]
    rx = res["excluding_length_stops"]
    L += ["", "## Arm B accuracy change and flips without answers stopped by max_tokens (secondary; Delta_a does not use answers)", ""] + \
         [f"- {k}: {_fmt(c)}" for k, c in sorted(rx["arm_b_accuracy"].items())] + [""]
    L += length_stop_lines(res["length_stop_cells"], cap)
    p = st.p("question_aware", "report", "question_aware_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-question_aware] report -> {p}")


def step_analyze_scale_precision(st) -> None:
    cfg, items = st.cfg, st.items()
    sets = read_json(st.p("passage_only", "sets.json"))
    scale_precision_p, passage_only_p = read_jsonl(st.p("scale_precision", "prompts.jsonl")), read_jsonl(st.p("passage_only", "prompts.jsonl"))
    ans = {m: answer_map(answers_of(st, "scale_precision", m, scale_precision_p), "passage_only") for m in cfg["scale_precision"]["models"]}
    ref = cfg["scale_precision"]["reference"]
    ans[ref] = answer_map(answers_of(st, "passage_only", ref, passage_only_p), "passage_only")
    res = scale_precision_analysis(items, ans, sets["scale_precision"], cfg)
    cap = cfg["generate"]["length_stop_max"]
    res["length_stop_cells"] = length_stop_cells({m: _gen_rows(st, "scale_precision", m) for m in cfg["scale_precision"]["models"]}, cap)
    ans_x = {m: answer_map(answers_of(st, "scale_precision", m, drop_length_stops=True), "passage_only") for m in cfg["scale_precision"]["models"]}
    ans_x[ref] = answer_map(answers_of(st, "passage_only", ref, drop_length_stops=True), "passage_only")
    res["excluding_length_stops"] = scale_precision_analysis(items, ans_x, sets["scale_precision"], cfg)
    write_json(st.p("scale_precision", "results", "scale_precision.json"), res)
    L = ["# scale_precision scale and precision (exploratory)", "", f"Config SHA-256: `{cfg.hash}`. Questions: {res['questions']}.", "",
         "Scale (70B-FP8 minus 8B-FP8):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["scale"].items())]
    L += ["", "Precision (8B-BF16 minus 8B-FP8):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["precision"].items())]
    L += ["", "Per model:", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["cells"].items())]
    rx = res["excluding_length_stops"]
    L += ["", "## Without answers stopped by max_tokens (secondary)", "", "Scale:", ""] + \
         [f"- {k}: {_fmt(c)}" for k, c in sorted(rx["scale"].items())] + ["", "Precision:", ""] + \
         [f"- {k}: {_fmt(c)}" for k, c in sorted(rx["precision"].items())] + [""]
    L += length_stop_lines(res["length_stop_cells"], cap)
    p = st.p("scale_precision", "report", "scale_precision_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-scale_precision] report -> {p}")
