"""Robustness analyses, part A: from saved main-study outputs.

Added after the main experiments, for robustness; exploratory; outside every Holm family. No new compression
or generation except llmlingua_settings, which re-compresses 100 SAE SQuAD passages with LLMLingua (L1) on one GPU.

  alternative_scoring  Re-scoring SQuAD answers (passage_only cells, protection and random_protection) under two scoring variants, next to the original scoring:
        v1  dialect-symmetric normalisation: SQuAD v1.1 normalisation, then also the determiner substitutes that
            the rendering's active features put in place of a/an/the are removed, in every answer and gold;
            the substitutes are read off the rendering_audit rule logs (replace ops with one SAE article and one other
            dialect word, typed by a logged feature; a word is a substitute with at least MIN_SUB_OPS such ops);
            a string that the removal would leave empty keeps its original normalisation (counted);
        v1b as v1, but "one" is never removed (it is also a number);
        v2  the gold set extended with the aligned span of each gold answer in the rendered AAVE passage
            (word alignment of the SAE and AAVE passages, as for Delta_s); each answer scores the max over
            the SAE golds and the aligned AAVE spans; original normalisation.
      Recomputed: EM and F1 per model, rendering and condition; the accuracy gap without compression
      (SAE minus AAVE, F1 and EM); Delta_gamma for L1, L2, SC and R; the protection change (rule-log and lexicon
      protection minus none) and the random_protection changes in Delta_gamma. Flips do not use gold answers: the script
      recomputes the flip cells and stops unless they equal passage_only.json, protection.json and random_protection.json. It also stops unless
      the original scoring reproduces the reported Delta_gamma cells.
  feature_type_survival  Marker survival (Delta_s) without the dominant feature (demonstrative_for_definite_articles, the -> that):
      replace ops of that feature left out; and Delta_s per feature for the five most frequent features; every
      compressor at keep rate 0.5, on rendered SQuAD (retention) and on rendered tweets (rendered_vs_natural, SAE side from retention).
  audited_pairs  Delta_s (SQuAD, rho 0.5) and Delta_phi (passage_only, primary set) restricted to the 150 audited pairs, to the
      pairs neither annotator rated FLUENCY = SEVERE, and to the pairs both rated FLUENCY = NONE (reported only
      with at least MIN_audited_pairs_PAIRS pairs).
  initial_correctness  Delta_phi split by whether the uncompressed answer was correct (EM = 1 against the SAE golds): flip rates
      in each variety among its own correct (incorrect) answers and their difference, and Delta_phi on the
      questions correct in both varieties, wrong in both, and correct in only one. Sensitivity: the same with
      "correct" = EM under the v1b normalisation (flips unchanged).
  llmlingua_settings  LLMLingua configuration: our call against the package defaults (read from the installed llmlingua), the
      README example and the paper's settings; 100 SAE passages (default_rng(86) sample of primary-set
      paragraphs) compressed with each call; word overlap of the kept words with our call, the share of words in
      the uncompressed tail, keep rate and gold-answer survival; every call split by passages with at least and
      fewer than 200 Llama-2 tokens.
  broken_word_check  Broken words (retention outputs, SQuAD, rho 0.5, usable pairs; L1, L2, SC, R; SAE and AAVE side): per text, output
      word tokens / original words; original words kept whole (PARTIAL not counted) / original words; the share of
      output word tokens outside the equal blocks of the alignment. R only deletes whole words, so its values show
      the alignment's own loss. Also gold-answer survival on the primary set (checked against passage_only_survival).

  partial_words  (added after part A and retention's saved partial-word cells had been seen, before partial_words ran) Delta_s with partial words
      counted as kept, next to the original rule, L1, L2, SC and R: natural and rendered AAE on the same tweets (rendered_vs_natural)
      at every keep rate, with rendered minus natural paired by tweet; and ReDial (redial) at 0.5. Stops unless the
      original rule reproduces rendered_vs_natural.json and redial.json, and the partial rule reproduces retention's partial_kept cells.

Reads only (runs/saved_output_checks/ is the only folder written):
  configs/main.yaml; runs/rendering_audit/items.json, runs/rendering_audit/render/rendered.json,
  runs/rendering_audit/audit/labels_rendering_audit_audit.jsonl, runs/rendering_audit/audit/annotator_B/labels_rendering_audit_audit_B.jsonl;
  runs/retention/compress/{L1,L2,SC,R}.jsonl, runs/retention/results/retention.json;
  runs/passage_only/sets.json, runs/passage_only/prompts.jsonl, runs/passage_only/gen/<llama8b..gemma9b>/, runs/passage_only/results/passage_only.json;
  runs/protection/compress/*.jsonl, runs/protection/prompts.jsonl, runs/protection/gen/<llama8b..gemma9b>/, runs/protection/results/protection.json;
  runs/random_protection/compress/*.jsonl, runs/random_protection/gen/<llama8b..gemma9b>/, runs/random_protection/results/random_protection.json;
  runs/rendered_vs_natural/render/rendered.json, runs/rendered_vs_natural/compress/{L1,L2,SC,R}.jsonl; passage_only_survival's answer_survival.json
  partial_words also: runs/rendered_vs_natural/results/rendered_vs_natural.json; runs/redial/items.json, runs/redial/compress/*.jsonl, runs/redial/results/redial.json
Writes: runs/saved_output_checks/results/{alternative_scoring_initial_correctness.json,llmlingua_settings.json,saved_output_checks.json,partial_words.json}, runs/saved_output_checks/report/{saved_output_checks_report.md,robustness_partial_words_report.md}

Run from the repository root:
  python scripts/exploratory/saved_output_checks.py cpu      (env-stats; alternative_scoring to initial_correctness, broken_word_check)
  python scripts/exploratory/saved_output_checks.py llmlingua_settings       (env-compress, one GPU; llmlingua_settings)
  python scripts/exploratory/saved_output_checks.py report   (env-stats; merges both into saved_output_checks.json and the report)
  python scripts/exploratory/saved_output_checks.py partial_words       (env-stats; partial_words, its own json and report)
"""
import json
import sys
from collections import Counter

import numpy as np

from dialect_compression import metrics as M
from dialect_compression import stats as S
from dialect_compression import survival as sv
from dialect_compression.config import load, read_json, read_jsonl, write_json
from dialect_compression.isolation import install_guard
from dialect_compression.score import answer_survives, exact_match, is_flip, normalize_answer
from dialect_compression.study import Study

OUT = "saved_output_checks"
RHO = 0.5
COMP = ("L1", "L2", "SC", "R")
CONF = ("L1", "L2", "SC")
ARTICLES = {"a", "an", "the"}
MIN_SUB_OPS = 30          # a determiner substitute needs at least this many logged article replacements (as rendered_vs_natural.matched_min_ops)
DOMINANT = "demonstrative_for_definite_articles"   # the -> that
TOP_FEATURES = 5
MIN_audited_pairs_PAIRS = 20
llmlingua_settings_PASSAGES = 100
llmlingua_settings_SPLIT = 200            # Llama-2 tokens: the package's default window
KEEP_IN_V1B = frozenset({"one"})
window_tail_REF = ("runs/window_tail/report/window_tail_report.md, section 4: for passages with at least 200 Llama-2 tokens our call and "
              "the package's default call give identical outputs (30 of 30 sampled passages); for shorter passages the "
              "package's default call keeps 0.956 of the words.")
VARIANTS = ("original", "v1_symmetric_normalisation", "v1b_one_kept", "v2_aligned_aave_gold")
TOL = 1e-9


# ---------------------------------------------------------------- shared

def cell_items(values: dict, qmap: dict, B: int, seed: int) -> dict:
    """Mean over items with the paragraph-clustered bootstrap used by passage_only (gen._cell without TOST)."""
    if not values:
        return {"n": 0}
    sums, counts = M.cluster_sums(values, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws),
            "n": int(counts.sum()), "clusters": len(sums)}


def cell_texts(values: dict, B: int, seed: int) -> dict:
    """Mean over texts, texts resampled (as study.cell, the retention unit)."""
    if len(values) < 2:
        return {"n": len(values), "estimate": float(np.mean(list(values.values()))) if values else None}
    v = np.array([values[k] for k in sorted(values)], dtype=float)
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws), "n": len(v)}


def paired(a: dict, b: dict, qmap: dict, B: int, seed: int) -> dict:
    """Mean of b - a over shared items, clustered (gen.paired_diff, with p)."""
    keys = sorted(set(a) & set(b))
    return cell_items({k: b[k] - a[k] for k in keys}, qmap, B, seed) if keys else {"n": 0}


def check(name: str, got: float, want, tol: float = TOL) -> None:
    if want is None or abs(got - want) > tol:
        raise SystemExit(f"{name}: recomputed {got} != reported {want}; stopping")


def stream(path):
    """Rows of a jsonl file one at a time (the retention files hold three keep rates; only 0.5 is kept in memory)."""
    if not path.exists():
        raise SystemExit(f"{path} missing")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_rho(st, exp: str) -> dict:
    """job_id -> {"compressed"} for the L1, L2, SC and R compressions of one experiment at RHO."""
    return {r["job_id"]: {"compressed": r.get("compressed")} for c in COMP
            for r in stream(st.p(exp, "compress", f"{c}.jsonl")) if r["rho"] == RHO}


def survival_file(st):
    """answer_survival.py writes to runs/passage_only_survival/; the laptop copy has a results/ folder."""
    for f in (st.p("passage_only_survival", "answer_survival.json"), st.p("passage_only_survival", "results", "answer_survival.json")):
        if f.exists():
            return f
    raise SystemExit(f"{st.p('passage_only_survival', 'answer_survival.json')} missing (broken_word_check checks gold-answer survival against it)")


# ---------------------------------------------------------------- alternative_scoring scoring variants


def make_norm(drop: frozenset):
    """SQuAD v1.1 normalisation, then the words in `drop` removed (v1, v1b); a string that this would leave empty
    keeps its original normalisation; drop empty gives the original. Results are cached per string."""
    cache: dict[str, str] = {}

    def norm(s: str) -> str:
        if s not in cache:
            n = normalize_answer(s)
            cache[s] = (" ".join(w for w in n.split() if w not in drop) or n) if drop else n
        return cache[s]
    return norm


def emptied(s: str, drop: frozenset) -> bool:
    """Removing `drop` from the normalised string would leave nothing (and the string is not already empty)."""
    w = normalize_answer(s).split()
    return bool(w) and all(x in drop for x in w)


def emptied_counts(qs, answers: dict, drop: frozenset) -> dict:
    """Strings that keep the original normalisation: gold strings (distinct per question) and saved answers.
    answers: experiment -> model -> answer map whose keys start with the question position."""
    pos = {q["pos"] for q in qs}
    gold_q, ans_q, by_exp, n_gold, distinct = set(), set(), {}, 0, set()
    for q in qs:
        for g in set(q["answers"]):
            if emptied(g, drop):
                n_gold += 1
                gold_q.add(q["pos"])
                distinct.add(normalize_answer(g))
    for exp, maps in answers.items():
        n = total = 0
        for a in maps.values():
            for k, v in a.items():
                if k[0] not in pos:
                    continue
                total += 1
                if emptied(v, drop):
                    n += 1
                    ans_q.add(k[0])
                    distinct.add(normalize_answer(v))
        by_exp[exp] = {"affected": n, "answers": total}
    return {"gold_strings": n_gold, "questions_with_affected_gold": len(gold_q), "answers": by_exp,
            "questions_with_affected_answer": len(ans_q), "questions_affected": len(gold_q | ans_q),
            "distinct_normalised_strings": sorted(distinct)[:50]}


def f1_with(norm, pred: str, gold: str) -> float:
    pt, gt = norm(pred).split(), norm(gold).split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    p, r = same / len(pt), same / len(gt)
    return 2 * p * r / (p + r)


def make_scorer(norm):
    def em(pred, golds):
        p = norm(pred)
        return float(any(p == norm(g) for g in golds))

    memo: dict = {}

    def f1(pred, golds):
        k = (pred, tuple(golds))
        if k not in memo:
            memo[k] = max(f1_with(norm, pred, g) for g in golds)
        return memo[k]
    return em, f1


def determiner_substitutes(pairs, rendered, min_ops: int) -> tuple[frozenset, dict]:
    """Dialect words that replace one SAE article in a replace op typed by a logged rendering feature."""
    by_pair: Counter = Counter()
    for pos, sae, dia in pairs:
        rules = (rendered.get(f"passage:{pos}:A") or {}).get("rules") or []
        st_, dt_ = sv.tokens(sae), sv.tokens(dia)
        for o in sv.diff_ops(st_, dt_):
            if o.tag != "replace" or o.i2 - o.i1 != 1 or o.j2 - o.j1 != 1:
                continue
            a, w = st_[o.i1].norm, dt_[o.j1].norm
            if a not in ARTICLES or w in ARTICLES:
                continue
            t = sv.type_op(o, st_, len(sae), rules)
            if t != "unlogged":
                by_pair[(t, w)] += 1
    by_word: Counter = Counter()
    for (t, w), n in by_pair.items():
        by_word[w] += n
    subs = frozenset(w for w, n in by_word.items() if n >= min_ops)
    table = {f"{t}|{w}": n for (t, w), n in sorted(by_pair.items(), key=lambda x: -x[1]) if n >= 5}
    return subs, {"min_ops": min_ops, "substitutes": sorted(subs), "ops_by_word": dict(by_word.most_common()),
                  "ops_by_feature_and_word_at_least_5": table}


def aligned_golds(sae: str, dia: str, golds: list[str]) -> list[str]:
    """For every occurrence of a gold answer's words in the SAE passage, the AAVE passage text spanning the
    aligned words (equal and replace ops of the SAE/AAVE word alignment); spans equal to the gold after
    normalisation are left out."""
    st_, dt_ = sv.tokens(sae), sv.tokens(dia)
    amap: dict[int, list[int]] = {}
    for o in sv.diff_ops(st_, dt_):
        if o.tag == "equal":
            for k in range(o.i2 - o.i1):
                amap[o.i1 + k] = [o.j1 + k]
        elif o.tag == "replace":
            for i in range(o.i1, o.i2):
                amap[i] = list(range(o.j1, o.j2))
    norms = [t.norm for t in st_]
    out = set()
    for g in golds:
        gn = [t.norm for t in sv.tokens(g)]
        if not gn:
            continue
        for a in range(len(norms) - len(gn) + 1):
            if norms[a:a + len(gn)] != gn:
                continue
            js = [j for i in range(a, a + len(gn)) for j in amap.get(i, [])]
            if not js:
                continue
            text = dia[dt_[min(js)].start:dt_[max(js)].end]
            if normalize_answer(text) != normalize_answer(g):
                out.add(text)
    return sorted(out)


def gap_items_with(questions, ans, cond, f1, golds_of) -> dict:
    """metrics.gap_items with a given F1 scorer and gold set per question."""
    out = {}
    for q in questions:
        keys = [(q["pos"], "S", cond), (q["pos"], "A", cond), (q["pos"], "S", "U"), (q["pos"], "A", "U")]
        if any(k not in ans for k in keys):
            continue
        g = golds_of(q)
        out[q["pos"]] = ((f1(ans[keys[0]], g) - f1(ans[keys[1]], g)) - (f1(ans[keys[2]], g) - f1(ans[keys[3]], g)))
    return out


def u_gap_items(questions, ans, fn, golds_of) -> dict:
    out = {}
    for q in questions:
        a, b = (q["pos"], "S", "U"), (q["pos"], "A", "U")
        if a in ans and b in ans:
            g = golds_of(q)
            out[q["pos"]] = fn(ans[a], g) - fn(ans[b], g)
    return out


def alternative_scoring(st, cfg, items, rendered, qs, qmap, passage_only_a, protection_a, random_protection_a, protection, random_protection, B, seed) -> dict:
    from dialect_compression.gen import passage_text

    passage_only = read_json(st.p("passage_only", "results", "passage_only.json"))["primary"]
    protection_r = read_json(st.p("protection", "results", "protection.json"))["accuracy"]
    random_protection_r = read_json(st.p("random_protection", "results", "random_protection.json"))["accuracy"]
    from dialect_compression.study import pair_texts
    pairs = list(pair_texts(items, rendered, "squad"))
    subs, sub_info = determiner_substitutes(pairs, rendered, MIN_SUB_OPS)
    ext = {}
    for q in qs:
        sae, dia = items["passages"][q["ppos"]]["context"], passage_text(items, rendered, q["ppos"], "A")
        ext[q["pos"]] = aligned_golds(sae, dia, q["answers"]) if dia is not None else []
    variants = {
        "original": (make_norm(frozenset()), lambda q: q["answers"]),
        "v1_symmetric_normalisation": (make_norm(frozenset(subs)), lambda q: q["answers"]),
        "v1b_one_kept": (make_norm(subs - KEEP_IN_V1B), lambda q: q["answers"]),
        "v2_aligned_aave_gold": (make_norm(frozenset()), lambda q: q["answers"] + ext[q["pos"]]),
    }
    models = sorted(passage_only_a)
    # flips: gold-free; recomputed cells must equal the reported ones
    flips = {}
    for m in models:
        for c in COMP:
            v = cell_items(M.flip_items(qs, passage_only_a[m], "A", c), qmap, B, seed)
            rep = (passage_only["cells"] if c != "R" else passage_only["reference_R"]).get(f"phi|{m}|{c}", {})
            check(f"passage_only phi|{m}|{c}", v["estimate"], rep.get("estimate"))
            flips[f"{m}|{c}"] = v
    # flip decisions that would change if flips also used the v1 normalisation (descriptive only)
    changed = {}
    for vname in ("v1_symmetric_normalisation", "v1b_one_kept"):
        nv = variants[vname][0]
        changed[vname] = {m: sum(1 for (qp, g, c), a in passage_only_a[m].items() if c != "U" and (qp, g, "U") in passage_only_a[m]
                                 and is_flip(a, passage_only_a[m][(qp, g, "U")]) != (nv(a) != nv(passage_only_a[m][(qp, g, "U")]))) for m in models}
    saved = {"passage_only": passage_only_a, "protection": protection_a, "random_protection": random_protection_a}
    kept_original = {"v1_symmetric_normalisation": emptied_counts(qs, saved, subs),
                     "v1b_one_kept": emptied_counts(qs, saved, subs - KEEP_IN_V1B)}
    res = {"substitutes": sub_info, "questions": len(qs),
           "questions_with_aligned_aave_gold": sum(1 for v in ext.values() if v),
           "flip_cells_identical_to_reported": True, "flip_cells": flips,
           "flip_decisions_changed_if_flips_used_v1": changed,
           "original_normalisation_kept": kept_original, "variants": {}}
    for vname, (norm, golds_of) in variants.items():
        em, f1 = make_scorer(norm)
        out = {"accuracy": {}, "gap_uncompressed": {}, "delta_gamma": {}, "protection": {}, "random_protection": {}}
        for m in models:
            a = passage_only_a[m]
            for g in ("S", "A"):
                for c in ("U",) + COMP:
                    vals = [(em(a[(q["pos"], g, c)], golds_of(q)), f1(a[(q["pos"], g, c)], golds_of(q)))
                            for q in qs if (q["pos"], g, c) in a]
                    if vals:
                        arr = np.array(vals)
                        out["accuracy"][f"{m}|{g}|{c}"] = {"EM": float(arr[:, 0].mean()), "F1": float(arr[:, 1].mean()), "n": len(vals)}
            out["gap_uncompressed"][f"F1|{m}"] = cell_items(u_gap_items(qs, a, f1, golds_of), qmap, B, seed)
            out["gap_uncompressed"][f"EM|{m}"] = cell_items(u_gap_items(qs, a, em, golds_of), qmap, B, seed)
            for c in COMP:
                v = cell_items(gap_items_with(qs, a, c, f1, golds_of), qmap, B, seed)
                if vname == "original":
                    rep = (passage_only["cells"] if c != "R" else passage_only["reference_R"]).get(f"gamma|{m}|{c}", {})
                    check(f"passage_only gamma|{m}|{c}", v["estimate"], rep.get("estimate"))
                out["delta_gamma"][f"{m}|{c}"] = v
            # protection: protected minus unprotected, per source
            for src in cfg["protection"]["sources"]:
                alternative_scoring_ = dict(a)
                for (qp, g, cnd, s_), val in protection_a[m].items():
                    if s_ == src:
                        alternative_scoring_[(qp, g, cnd)] = val
                for c in CONF:
                    d = paired(gap_items_with(qs, a, c, f1, golds_of), gap_items_with(qs, alternative_scoring_, c, f1, golds_of), qmap, B, seed)
                    k = f"{src}|{m}|{c}"
                    if vname == "original":
                        check(f"protection gamma|{k}", d["estimate"], protection_r.get(f"gamma|{k}", {}).get("estimate"))
                    out["protection"][k] = d
                    if vname == "original":
                        dphi = paired(M.flip_items(qs, a, "A", c), M.flip_items(qs, alternative_scoring_, "A", c), qmap, B, seed)
                        check(f"protection phi|{k}", dphi["estimate"], protection_r.get(f"phi|{k}", {}).get("estimate"))
            # random_protection: questions on passages both protections re-compressed
            a_rule, a_rand = dict(a), dict(a)
            for (qp, g, cnd, s_), val in protection_a[m].items():
                if s_ == "rule":
                    a_rule[(qp, g, cnd)] = val
            for (qp, g, cnd, s_), val in random_protection_a[m].items():
                if s_ == "random":
                    a_rand[(qp, g, cnd)] = val
            for c in CONF:
                both = {q["ppos"] for q in qs if f"squad:{q['ppos']}:A:{c}:{RHO}:random" in random_protection
                        and f"squad:{q['ppos']}:A:{c}:{RHO}:rule" in protection}
                sub = [q for q in qs if q["ppos"] in both]
                d0, dr, dx = (gap_items_with(sub, x, c, f1, golds_of) for x in (a, a_rule, a_rand))
                cellv = {"random_minus_unprotected": paired(d0, dx, qmap, B, seed),
                         "rule_minus_unprotected": paired(d0, dr, qmap, B, seed),
                         "rule_minus_random": paired(dx, dr, qmap, B, seed), "questions": len(sub)}
                rep = random_protection_r.get(f"gamma|{m}|{c}", {})
                if vname == "original":
                    for k2 in ("random_minus_unprotected", "rule_minus_unprotected", "rule_minus_random"):
                        check(f"random_protection gamma|{m}|{c}|{k2}", cellv[k2]["estimate"], rep.get(k2, {}).get("estimate"))
                    p0, pr, px = (M.flip_items(sub, x, "A", c) for x in (a, a_rule, a_rand))
                    check(f"random_protection phi|{m}|{c}", paired(p0, px, qmap, B, seed)["estimate"],
                          random_protection_r.get(f"phi|{m}|{c}", {}).get("random_minus_unprotected", {}).get("estimate"))
                out["random_protection"][f"{m}|{c}"] = cellv
        # Holm over the reported passage_only family: the 12 gamma cells (this variant) and the family's flip cells (unchanged)
        fam = {k: v for k, v in passage_only["cells"].items() if v.get("in_family")}
        pv = {k: (out["delta_gamma"][k.split("|", 1)[1]]["p"] if k.startswith("gamma") else v["p"]) for k, v in fam.items()}
        holm = S.holm(pv, cfg["stats"]["alpha"])
        out["holm_passage_only_family"] = {k: holm[k] for k in sorted(holm)}
        out["gamma_widening_significant"] = sorted(k for k in holm if k.startswith("gamma") and holm[k]["reject"]
                                                   and out["delta_gamma"][k.split("|", 1)[1]]["estimate"] > 0)
        out["gamma_narrowing_significant"] = sorted(k for k in holm if k.startswith("gamma") and holm[k]["reject"]
                                                    and out["delta_gamma"][k.split("|", 1)[1]]["estimate"] < 0)
        res["variants"][vname] = out
    return res


# ---------------------------------------------------------------- feature_type_survival per-feature survival

def per_feature(groups, rules_of, comp_of, B, seed) -> dict:
    """groups: list of (pos, sae, dia); rules_of(pos) -> rule log; comp_of(pos, side, c) -> compressed or None."""
    ops_count: Counter = Counter()
    typed = {}
    for pos, sae, dia in groups:
        st_, dt_ = sv.tokens(sae), sv.tokens(dia)
        ops = [o for o in sv.diff_ops(st_, dt_) if o.tag == "replace"]
        ts = [sv.type_op(o, st_, len(sae), rules_of(pos)) for o in ops]
        typed[pos] = (st_, dt_, ops, ts)
        ops_count.update(ts)
    top = [t for t, _ in ops_count.most_common() if t != "unlogged"][:TOP_FEATURES]
    out = {"replace_ops": sum(ops_count.values()), "ops_by_feature": dict(ops_count.most_common(25)), "top_features": top,
           "dominant_share": ops_count[DOMINANT] / max(1, sum(ops_count.values())), "cells": {}}
    for c in COMP:
        full, without, feat = {}, {}, {t: {} for t in top}
        for pos, (st_, dt_, ops, ts) in typed.items():
            cs, cd = comp_of(pos, "S", c), comp_of(pos, "D", c)
            if cs is None or cd is None or not ops:
                continue
            ks = sv.survived(sv.word_survival(st_, sv.tokens(cs)))
            kd = sv.survived(sv.word_survival(dt_, sv.tokens(cd)))
            d = [float(kd[o.j1:o.j2].mean() - ks[o.i1:o.i2].mean()) for o in ops]
            full[pos] = float(np.mean(d))
            rest = [x for x, t in zip(d, ts) if t != DOMINANT]
            if rest:
                without[pos] = float(np.mean(rest))
            for t in top:
                sel = [x for x, tt in zip(d, ts) if tt == t]
                if sel:
                    feat[t][pos] = float(np.mean(sel))
        cell = {"all_ops": cell_texts(full, B, seed), "without_dominant": cell_texts(without, B, seed),
                "by_feature": {t: cell_texts(v, B, seed) for t, v in feat.items()}}
        out["cells"][c] = cell
    return out


def feature_type_survival(st, cfg, items, rendered, retention, B, seed) -> dict:
    from dialect_compression.study import pair_texts

    ret = read_json(st.p("retention", "results", "retention.json"))["cells"]
    sq = list(pair_texts(items, rendered, "squad"))

    def sq_comp(pos, side, c):
        r = retention.get(f"squad:{pos}:{'S' if side == 'S' else 'A'}:{c}:{RHO}")
        return r.get("compressed") if r else None

    res = {"squad_rendered": per_feature(sq, lambda p: (rendered.get(f"passage:{p}:A") or {}).get("rules") or [], sq_comp, B, seed)}
    for c in COMP:
        check(f"retention squad|{c}|{RHO}", res["squad_rendered"]["cells"][c]["all_ops"]["estimate"], ret.get(f"squad|{c}|{RHO}", {}).get("estimate"))
    if res["squad_rendered"]["top_features"][:1] != [DOMINANT]:
        raise SystemExit(f"the most frequent feature on SQuAD is {res['squad_rendered']['top_features'][:1]}, not {DOMINANT}")
    rendered_vs_natural_r = read_json(st.p("rendered_vs_natural", "render", "rendered.json"))
    rt = {v["pos"]: v for v in rendered_vs_natural_r.values() if v.get("ok") and v.get("text")}
    if any("rules" not in v for v in rt.values()):
        raise SystemExit("rendered_vs_natural rendered tweets carry no rule log; per-feature survival on rendered tweets cannot be typed")
    rendered_vs_natural = load_rho(st, "rendered_vs_natural")
    tw = {t["pos"]: t for t in items["tweets"]}

    def tw_comp(pos, side, c):
        r = (retention.get(f"tweets:{pos}:SAE:{c}:{RHO}") if side == "S" else rendered_vs_natural.get(f"tweets:{pos}:RAAE:{c}:{RHO}"))
        return r.get("compressed") if r else None

    groups = [(p, tw[p]["sae"], v["text"]) for p, v in sorted(rt.items())]
    res["tweets_rendered"] = per_feature(groups, lambda p: rt[p].get("rules") or [], tw_comp, B, seed)
    return res


# ---------------------------------------------------------------- audited_pairs audited pairs

def audited_pairs(st, items, rendered, retention, passage_only_a, qs, qmap, B, seed) -> dict:
    from dialect_compression.study import pair_texts

    la = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "labels_rendering_audit_audit.jsonl"))}
    lb = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "annotator_B", "labels_rendering_audit_audit_B.jsonl"))}
    if set(la) != set(lb) or len(la) != 150:
        raise SystemExit(f"audit label files do not line up: {len(la)} and {len(lb)} pairs")
    for r in list(la.values()) + list(lb.values()):
        if r.get("FLUENCY") not in ("NONE", "MINOR", "SEVERE"):
            raise SystemExit(f"unknown FLUENCY label {r.get('FLUENCY')!r} for {r.get('item_key')}")
    ppos = lambda k: int(k.split(":")[1])   # noqa: E731
    subsets = {"all_audited": {ppos(k) for k in la},
               "neither_severe": {ppos(k) for k in la if la[k]["FLUENCY"] != "SEVERE" and lb[k]["FLUENCY"] != "SEVERE"},
               "both_none": {ppos(k) for k in la if la[k]["FLUENCY"] == "NONE" and lb[k]["FLUENCY"] == "NONE"}}
    pairs = {pos: (s, d) for pos, s, d in pair_texts(items, rendered, "squad")}
    res = {"pairs": {k: len(v) for k, v in subsets.items()}, "min_pairs": MIN_audited_pairs_PAIRS, "cells": {}}
    for name, keep in subsets.items():
        if len(keep) < MIN_audited_pairs_PAIRS:
            res["cells"][name] = {"skipped": f"{len(keep)} pairs, fewer than {MIN_audited_pairs_PAIRS}"}
            continue
        out = {"delta_s": {}, "delta_phi": {}}
        for c in COMP:
            vals = {}
            for pos in keep:
                if pos not in pairs:
                    continue
                cs, cd = retention.get(f"squad:{pos}:S:{c}:{RHO}"), retention.get(f"squad:{pos}:A:{c}:{RHO}")
                if cs and cd and cs.get("compressed") is not None and cd.get("compressed") is not None:
                    v = M.delta_s_text(pairs[pos][0], pairs[pos][1], cs["compressed"], cd["compressed"])
                    if v is not None:
                        vals[pos] = v
            out["delta_s"][c] = cell_texts(vals, B, seed)
            sub = [q for q in qs if q["ppos"] in keep]
            for m, a in passage_only_a.items():
                out["delta_phi"][f"{m}|{c}"] = cell_items(M.flip_items(sub, a, "A", c), qmap, B, seed)
        res["cells"][name] = out
    return res


# ---------------------------------------------------------------- initial_correctness flips by uncompressed correctness

def ratio_diff_cell(num_a, den_a, num_b, den_b, B, seed) -> dict:
    """(sum num_a / sum den_a) - (sum num_b / sum den_b) over clusters, clusters resampled together."""
    na, da, nb, db = (np.asarray(x, float) for x in (num_a, den_a, num_b, den_b))
    if da.sum() == 0 or db.sum() == 0:
        return {"n_a": int(da.sum()), "n_b": int(db.sum())}

    def stat(idx):
        x, y = da[idx].sum(), db[idx].sum()
        return float(na[idx].sum() / x - nb[idx].sum() / y) if x and y else float("nan")
    est, draws = S.bootstrap(stat, len(na), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "rate_a": float(na.sum() / da.sum()),
            "rate_b": float(nb.sum() / db.sum()), "n_a": int(da.sum()), "n_b": int(db.sum())}


def initial_correctness(passage_only_a, qs, qmap, B, seed, em=exact_match) -> dict:
    """em(answer, golds) decides whether the uncompressed answer was correct; flips keep the original definition."""
    clusters = sorted({qmap[q["pos"]] for q in qs})
    ci = {c: i for i, c in enumerate(clusters)}
    res = {}
    for m, a in passage_only_a.items():
        for c in COMP:
            arr = {k: np.zeros(len(clusters)) for k in ("fA1", "nA1", "fS1", "nS1", "fA0", "nA0", "fS0", "nS0")}
            both = {"both_correct": {}, "both_wrong": {}, "only_sae_correct": {}, "only_aave_correct": {}}
            for q in qs:
                k = {(g, x): (q["pos"], g, x) for g in ("S", "A") for x in ("U", c)}
                if any(v not in a for v in k.values()):
                    continue
                corr = {g: em(a[k[(g, "U")]], q["answers"]) == 1.0 for g in ("S", "A")}
                flip = {g: float(is_flip(a[k[(g, c)]], a[k[(g, "U")]])) for g in ("S", "A")}
                j = ci[qmap[q["pos"]]]
                for g, tag in (("A", "A"), ("S", "S")):
                    s = "1" if corr[g] else "0"
                    arr[f"f{tag}{s}"][j] += flip[g]
                    arr[f"n{tag}{s}"][j] += 1
                grp = ("both_correct" if corr["S"] and corr["A"] else "both_wrong" if not corr["S"] and not corr["A"]
                       else "only_sae_correct" if corr["S"] else "only_aave_correct")
                both[grp][q["pos"]] = flip["A"] - flip["S"]
            res[f"{m}|{c}"] = {
                "uncompressed_correct": ratio_diff_cell(arr["fA1"], arr["nA1"], arr["fS1"], arr["nS1"], B, seed),
                "uncompressed_wrong": ratio_diff_cell(arr["fA0"], arr["nA0"], arr["fS0"], arr["nS0"], B, seed),
                "paired": {g: cell_items(v, qmap, B, seed) for g, v in both.items()}}
    return res


# ---------------------------------------------------------------- broken_word_check broken words

def broken_words(text: str, out: str) -> dict | None:
    """Output word tokens and whole kept words over original words, and the share of output word tokens that are
    not matched to an original word (pieces of split words, words glued together). Equal blocks have the same
    length on both sides, so the matched output tokens are as many as the kept words."""
    orig, comp = sv.tokens(text), sv.tokens(out)
    if not orig:
        return None
    kept = int(sv.survived(sv.word_survival(orig, comp)).sum())
    return {"output_words": len(comp) / len(orig), "whole_words_kept": kept / len(orig),
            "output_unmatched": 1 - kept / len(comp) if comp else None}


def broken_word_check(st, items, rendered, retention, qs, qmap, B, seed) -> dict:
    from dialect_compression.study import pair_texts

    pairs = list(pair_texts(items, rendered, "squad"))
    comp = lambda pos, g, c: (retention.get(f"squad:{pos}:{g}:{c}:{RHO}") or {}).get("compressed")   # noqa: E731
    res = {"pairs": len(pairs), "cells": {}, "gold_survival": {}}
    for c in COMP:
        for g in ("S", "A"):
            vals = {k: {} for k in ("output_words", "whole_words_kept", "output_unmatched")}
            for pos, sae, dia in pairs:
                out = comp(pos, g, c)
                b = broken_words(sae if g == "S" else dia, out) if out is not None else None
                for k, v in (b or {}).items():
                    if v is not None:
                        vals[k][pos] = v
            res["cells"][f"{c}|{g}"] = {k: cell_texts(v, B, seed) for k, v in vals.items()}
    rep = read_json(survival_file(st))["squad_answer_survival"]
    for c in COMP:
        v = {"S": {}, "A": {}}
        for q in qs:
            out = {g: comp(q["ppos"], g, c) for g in v}
            if None in out.values():
                continue
            for g in v:
                v[g][q["pos"]] = float(answer_survives(q["answers"], out[g]))
        for g, name in (("S", "SAE"), ("A", "AAVE")):
            cell = cell_items(v[g], qmap, B, seed)
            check(f"broken_word_check gold survival {c}|{name}", cell["estimate"], rep[c][name]["estimate"])
            res["gold_survival"][f"{c}|{g}"] = cell
    return res


# ---------------------------------------------------------------- llmlingua_settings LLMLingua configuration (GPU)

PAPER_SETTINGS = {   # Jiang et al. (2023), Section 5, "Implementation Details"
    "small_lm": "Alpaca-7B or GPT2-Alpaca", "granular_control_coefficient_k": 2,
    "instruction_rate": 0.85, "question_rate": 0.9, "segment_size": 100, "budget_controller": True}
README_EXAMPLE = 'PromptCompressor(); compress_prompt(prompt, instruction="", question="", target_token=200)'


llmlingua_settings_KEYS = ("keep_rate", "tail_word_share", "kept_words_from_tail_share", "answer_survives", "jaccard_with_ours", "identical_to_ours")


def llmlingua_settings_summary(rows: list[dict], names) -> dict:
    """Per call: means over all passages, and over passages with at least / fewer than llmlingua_settings_SPLIT Llama-2 tokens."""
    groups = {"all": rows, "ge_200": [r for r in rows if r["llama_tokens"] >= llmlingua_settings_SPLIT],
              "lt_200": [r for r in rows if r["llama_tokens"] < llmlingua_settings_SPLIT]}
    out = {}
    for name in names:
        out[name] = {}
        for lab, rs in groups.items():
            vs = [r["variants"][name] for r in rs if "error" not in r["variants"][name]]
            cell = {"passages": len(vs), "errors": len(rs) - len(vs)}
            for k in llmlingua_settings_KEYS:
                x = [v[k] for v in vs if v.get(k) is not None]
                cell[k] = float(np.mean(x)) if x else None
            out[name][lab] = cell
        if rows and not out[name]["all"]["passages"]:
            raise SystemExit(f"llmlingua_settings: every call of variant {name} failed; first error: {rows[0]['variants'][name]['error']}")
    return out


def step_llmlingua_settings(st, cfg) -> dict:
    import inspect

    import llmlingua
    from dialect_compression.compress import ITERATIVE_SIZE, LLMLinguaFamily, _path
    from dialect_compression.gen import primary_set
    from dialect_compression.window_tail import covered, word_regions

    items, rendered = st.items(), st.rendered()
    fam = LLMLinguaFamily(_path(cfg, "llama2"))
    pc = fam.llama
    sig = inspect.signature(type(pc).compress_prompt)
    defaults = {k: repr(v.default) for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    init_defaults = {k: repr(v.default) for k, v in inspect.signature(type(pc).__init__).parameters.items()
                     if v.default is not inspect.Parameter.empty}
    pkg_window = int(sig.parameters["iterative_size"].default)
    ours = {"model": cfg["compress"]["models"]["llama2"], "rate": RHO, "use_context_level_filter": False,
            "use_token_level_filter": True, "iterative_size": f"min({ITERATIVE_SIZE}, Llama-2 tokens of the text)",
            "condition_in_question": "none", "input": "[text] (one context)", "target_token": "package default"}
    prim = set(primary_set(items, rendered))
    paras = sorted({items["questions"][q]["ppos"] for q in prim})
    rng = np.random.default_rng(86)
    sample = sorted(int(x) for x in rng.choice(paras, size=min(llmlingua_settings_PASSAGES, len(paras)), replace=False).tolist())
    retention = {r["job_id"]: r for r in read_jsonl(st.p("retention", "compress", "L1.jsonl"))}
    tok = pc.tokenizer
    variants = {
        "ours": lambda t: fam.l1(t, RHO),
        "package_defaults_rate_0.5": lambda t: pc.compress_prompt([t], rate=RHO),
        "readme_example_target_200": lambda t: pc.compress_prompt(t, instruction="", question="", target_token=200),
        "paper_segment_100_rate_0.5": lambda t: pc.compress_prompt([t], rate=RHO, iterative_size=100),
    }
    windows = {"ours": None, "package_defaults_rate_0.5": pkg_window, "readme_example_target_200": pkg_window,
               "paper_segment_100_rate_0.5": 100}
    rows = []
    for ppos in sample:
        p = items["passages"][ppos]
        text = p["context"]
        q = next(items["questions"][i] for i in p["qpos"] if i in prim)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        n = len(enc["input_ids"])
        words = sv.tokens(text)
        row = {"ppos": ppos, "llama_tokens": n, "words": len(words), "variants": {}}
        kept_ours = out_ours = None
        for name, fn in variants.items():
            w = min(ITERATIVE_SIZE, n) if windows[name] is None else windows[name]
            # llmlingua 0.2.2 compresses only full windows; with n < w nothing is covered (window_tail.covered gives 0)
            reg = word_regions(text, enc["offset_mapping"], covered(n, w))
            try:
                out = fn(text)["compressed_prompt"]
            except Exception as e:  # recorded and counted; the report shows the count
                row["variants"][name] = {"error": f"{type(e).__name__}: {e}"[:300]}
                continue
            kept = sv.survived(sv.word_survival(words, sv.tokens(out)))
            if name == "ours":
                kept_ours, out_ours = kept, out
                rec = retention.get(f"squad:{ppos}:S:L1:{RHO}")
                row["ours_identical_to_retention"] = bool(rec and rec.get("compressed") == out)
            tail = np.array([r == "tail" for r in reg], dtype=bool)
            v = {"keep_rate": sv.achieved_keep_rate(text, out), "window": w,
                 "tail_word_share": float(tail.mean()) if len(tail) else 0.0,
                 "kept_words_from_tail_share": float(kept[tail].sum() / kept.sum()) if kept.sum() else None,
                 "answer_survives": bool(answer_survives(q["answers"], out))}
            if kept_ours is not None and name != "ours":
                inter, union = float((kept * kept_ours).sum()), float(((kept + kept_ours) > 0).sum())
                v["jaccard_with_ours"] = inter / union if union else None
                v["identical_to_ours"] = out == out_ours
            row["variants"][name] = v
        rows.append(row)
    summ = llmlingua_settings_summary(rows, variants)
    res = {"llmlingua_version": getattr(llmlingua, "__version__", None), "compress_prompt_defaults": defaults,
           "init_defaults": init_defaults, "our_call": ours, "readme_example": README_EXAMPLE,
           "paper_settings": PAPER_SETTINGS, "window_tail": window_tail_REF, "passages": sample,
           "ours_identical_to_retention": sum(1 for r in rows if r.get("ours_identical_to_retention")), "summary": summ, "rows": rows}
    write_json(st.p(OUT, "results", "llmlingua_settings.json"), res)
    print(f"[check-llmlingua_settings] {st.p(OUT, 'results', 'llmlingua_settings.json')}")
    return res


# ---------------------------------------------------------------- partial_words partial words counted as kept

RULES = ("original", "partial_kept")


def two_rules(ops, sae_status, dia_status) -> dict | None:
    """Delta_s of one pair under both rules (survival.paired_span_delta); None without a replace op."""
    v = {r: sv.paired_span_delta(ops, sae_status, dia_status, partial_as_kept=r == "partial_kept") for r in RULES}
    return None if v["original"] is None else v


def check_cell(name: str, got: dict, want: dict | None, n_got=None, n_want=None) -> None:
    """Estimate, interval and number of texts must equal the reported cell."""
    if not want or want.get("estimate") is None or not want.get("ci95"):
        raise SystemExit(f"partial_words {name}: no reported cell to check against; stopping")
    check(f"partial_words {name}", got["estimate"], want["estimate"])
    for k in (0, 1):
        check(f"partial_words {name} interval", got["ci95"][k], want["ci95"][k])
    if n_got != n_want:
        raise SystemExit(f"partial_words {name}: recomputed n {n_got} != reported {n_want}; stopping")


def ordered_cell(values, B: int, seed: int) -> dict:
    v = np.array(list(values), dtype=float)
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(v)}


def partial_words(st, cfg, B, seed) -> dict:
    from dialect_compression import redial
    from dialect_compression.study import pair_texts
    from dialect_compression.rendered_vs_natural import RENDERING, _paired, rendered_tweets

    rep_rendered_vs_natural = read_json(st.p("rendered_vs_natural", "results", "rendered_vs_natural.json"))["cells"]
    rep_redial = read_json(st.p("redial", "results", "redial.json"))["retention"]
    rep_pk = read_json(st.p("retention", "results", "retention.json"))["partial_kept"]
    rates = cfg["compress"]["rates"]
    items, rendered = st.items(), st.rendered()
    status = lambda toks, out: sv.word_survival(toks, sv.tokens(out))   # noqa: E731

    # tweets: every natural pair (retention) and, where the rendering is usable, the rendered one (rendered_vs_natural)
    comp = {r["job_id"]: r.get("compressed") for exp in ("retention", "rendered_vs_natural") for c in COMP
            for r in stream(st.p(exp, "compress", f"{c}.jsonl")) if r["rho"] in rates
            and (exp == "rendered_vs_natural" or r["corpus"] == "tweets" or r["rho"] == RHO)}
    rt = rendered_tweets(st)
    nat = {(c, rho, r): {} for c in COMP for rho in rates for r in RULES}
    ren = {k: {} for k in nat}
    for t in items["tweets"]:
        p, sae = t["pos"], sv.tokens(t["sae"])
        sides = [(nat, "AAE", sv.tokens(t["aae"]))] + ([(ren, RENDERING, sv.tokens(rt[p]))] if p in rt else [])
        sides = [(d, g, dt_, ops) for d, g, dt_ in sides for ops in [sv.diff_ops(sae, dt_)] if any(o.tag == "replace" for o in ops)]
        if not sides:
            continue
        for rho in rates:
            for c in COMP:
                cs = comp.get(f"tweets:{p}:SAE:{c}:{rho}")
                if cs is None:
                    continue
                s_status = status(sae, cs)
                for d, g, dt_, ops in sides:
                    cd = comp.get(f"tweets:{p}:{g}:{c}:{rho}")
                    v = two_rules(ops, s_status, status(dt_, cd)) if cd is not None else None
                    if v is not None:
                        for r in RULES:
                            d[(c, rho, r)][p] = v[r]
    res = {"status": "exploratory; added after part A and retention's saved partial-word cells had been seen, before partial_words ran; outside every Holm family",
           "same_tweets": {}, "redial": {}, "full_sets_0.5": {}}
    # checks on the full sets first: retention partial_kept, natural tweets and SQuAD
    sq = {c: {} for c in COMP}
    for pos, stext, dtext in pair_texts(items, rendered, "squad"):
        sae, dia = sv.tokens(stext), sv.tokens(dtext)
        ops = sv.diff_ops(sae, dia)
        for c in COMP:
            cs, cd = comp.get(f"squad:{pos}:S:{c}:{RHO}"), comp.get(f"squad:{pos}:A:{c}:{RHO}")
            v = two_rules(ops, status(sae, cs), status(dia, cd)) if cs is not None and cd is not None else None
            if v is not None:
                sq[c][pos] = v
    for c in COMP:
        for corpus, vals in (("squad", {r: {p: v[r] for p, v in sq[c].items()} for r in RULES}),
                             ("tweets", {r: {p: v for p, v in nat[(c, RHO, r)].items()} for r in RULES})):
            cells = {r: cell_texts(vals[r], B, seed) for r in RULES}
            want = rep_pk.get(f"{corpus}|{c}|{RHO}")
            check_cell(f"retention partial_kept {corpus}|{c}", cells["partial_kept"], want, cells["partial_kept"]["n"], (want or {}).get("n"))
            res["full_sets_0.5"][f"{corpus}|{c}"] = cells
    # same tweets: natural and rendered, paired by tweet (rendered_vs_natural's own function)
    for rho in rates:
        for c in COMP:
            cells = {r: _paired(nat[(c, rho, r)], ren[(c, rho, r)], B, seed) for r in RULES}
            want = rep_rendered_vs_natural.get(f"{c}|{rho}", {})
            for k in ("natural", "rendered", "rendered_minus_natural"):
                check_cell(f"rendered_vs_natural {c}|{rho} {k}", cells["original"][k], want.get(k), cells["original"]["n"], want.get("n"))
            res["same_tweets"][f"{c}|{rho}"] = cells
    # ReDial problem text
    pairs, rc = redial.items(st), redial.load_comp(st)
    rd = {(c, r): [] for c in COMP for r in RULES}
    for p in pairs:
        sae, dia = sv.tokens(redial.problem_text(p, "S")), sv.tokens(redial.problem_text(p, "A"))
        ops = sv.diff_ops(sae, dia)
        for c in COMP:
            cs, cd = (redial.compressed_problem(p, g, c, RHO, rc) for g in redial.FORMS)
            v = two_rules(ops, status(sae, cs), status(dia, cd)) if cs is not None and cd is not None else None
            if v is not None:
                for r in RULES:
                    rd[(c, r)].append(v[r])
    for c in COMP:
        cells = {r: ordered_cell(rd[(c, r)], B, seed) for r in RULES}
        want = rep_redial.get(f"{c}|{RHO}|all", {}).get("delta_s")
        check_cell(f"redial {c}", cells["original"], want, cells["original"]["n"], (want or {}).get("n"))
        res["redial"][c] = cells
    return res


def partial_words_report(st, cfg, res: dict) -> None:
    f = lambda x: f"{x['estimate']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"   # noqa: E731
    L = ["# Robustness analysis partial_words: Delta_s with partial words counted as kept (exploratory)", "",
         "Added after part A and retention's saved partial-word cells had been seen, before partial_words ran; outside every Holm family.", "",
         f"Config SHA-256: `{cfg.hash}`. Bootstrap: {cfg['stats']['bootstrap_resamples']} resamples, seed {cfg['stats']['bootstrap_seed']}; "
         "tweets, passages or ReDial pairs resampled. Estimates on the 0-1 scale (x100 for points).", "",
         "Original: a word is kept only if it survives whole. Partial kept: a word also counts as kept if an output word in the same "
         "replaced block contains it or is contained in it (survival.word_survival). The partial rule is lenient: it can credit a word "
         "found by chance inside another output word.", "",
         "Checked: the original rule equals rendered_vs_natural.json and redial.json, and the partial rule equals retention's partial_kept cells (estimate, interval, n).", "",
         "## Same tweets, natural and rendered AAE", "",
         "| Compressor | Rate | Tweets | Rule | Natural | Rendered | Rendered minus natural |", "|---|---|---|---|---|---|---|"]
    for k, v in res["same_tweets"].items():
        c, rho = k.split("|")
        for r in RULES:
            x = v[r]
            L.append(f"| {c} | {rho} | {x['n']} | {r} | {f(x['natural'])} | {f(x['rendered'])} | {f(x['rendered_minus_natural'])} |")
    L += ["", "## ReDial, keep rate 0.5", "", "| Compressor | Pairs | Original | Partial kept |", "|---|---|---|---|"]
    for c, v in res["redial"].items():
        L.append(f"| {c} | {v['original']['n']} | {f(v['original'])} | {f(v['partial_kept'])} |")
    L += ["", "## Full sets at keep rate 0.5 (retention, for reference)", "", "| Corpus | Compressor | Texts | Original | Partial kept |", "|---|---|---|---|---|"]
    for k, v in res["full_sets_0.5"].items():
        corpus, c = k.split("|")
        L.append(f"| {corpus} | {c} | {v['original']['n']} | {f(v['original'])} | {f(v['partial_kept'])} |")
    p = st.p(OUT, "report", "robustness_partial_words_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[check-partial_words] report -> {p}")


# ---------------------------------------------------------------- report

def fmt(c) -> str:
    if not c or c.get("estimate") is None:
        return "n/a" + (f" ({c.get('skipped')})" if c and c.get("skipped") else "")
    ci = c.get("ci95")
    s = f"{c['estimate']:+.4f}" + (f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "")
    n = c.get("n", c.get("n_a"))
    return s + (f" (n={n})" if n is not None else "")


def report(st, cfg, r: dict) -> None:
    L = ["# Robustness analyses, part A (exploratory; added after the main experiments)", "",
         f"Config SHA-256: `{cfg.hash}`. Bootstrap: {cfg['stats']['bootstrap_resamples']} resamples, seed "
         f"{cfg['stats']['bootstrap_seed']}; SQuAD clustered by paragraph; texts resampled for Delta_s. Estimates on the "
         "0-1 scale (x100 for points). Outside every Holm family unless stated.", ""]
    if "alternative_scoring" in r:
        a = r["alternative_scoring"]
        L += ["## alternative_scoring Re-scoring (primary set, rho 0.5)", "",
              f"Questions: {a['questions']}; with an aligned AAVE gold span different from the SAE gold: "
              f"{a['questions_with_aligned_aave_gold']}. Determiner substitutes removed by v1 (at least "
              f"{a['substitutes']['min_ops']} logged article replacements): {', '.join(a['substitutes']['substitutes']) or 'none'}. "
              "v1b removes the same words except 'one'. A string that removal would leave empty keeps its original normalisation.", ""]
        for vn, k in a["original_normalisation_kept"].items():
            L.append(f"- {vn}: original normalisation kept for {k['gold_strings']} gold strings ({k['questions_with_affected_gold']} questions) and "
                     + ", ".join(f"{v['affected']} of {v['answers']} {x} answers" for x, v in k["answers"].items())
                     + f" ({k['questions_with_affected_answer']} questions); {k['questions_affected']} of {a['questions']} questions affected in all.")
        L += ["",
              "Checks passed: the original scoring reproduces every reported Delta_gamma cell (passage_only, protection, random_protection), and the "
              "recomputed flip cells equal the reported ones (flips use no gold answer).", "",
              f"Flip decisions that would change if flips also used the v1 or v1b normalisation (descriptive): {a['flip_decisions_changed_if_flips_used_v1']}.", "",
              "### Accuracy gap without compression (SAE minus AAVE)", "", "| Model | Measure | Original | v1 | v1b | v2 |", "|---|---|---|---|---|---|"]
        V = VARIANTS
        for k in sorted(a["variants"]["original"]["gap_uncompressed"]):
            meas, m = k.split("|")
            L.append(f"| {m} | {meas} | " + " | ".join(fmt(a["variants"][v]["gap_uncompressed"][k]) for v in V) + " |")
        L += ["", "### Delta_gamma (gap change), passage_only", "", "| Model | Compressor | Original | v1 | v1b | v2 |", "|---|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["delta_gamma"]):
            m, c = k.split("|")
            L.append(f"| {m} | {c} | " + " | ".join(fmt(a["variants"][v]["delta_gamma"][k]) for v in V) + " |")
        L += ["", "Holm over the reported passage_only family (gap cells re-scored, flip cells unchanged): significant widening / narrowing gap cells:", ""]
        for v in V:
            L.append(f"- {v}: widening {a['variants'][v]['gamma_widening_significant']}; narrowing {a['variants'][v]['gamma_narrowing_significant']}")
        L += ["", "### protection protection: Delta_gamma protected minus unprotected", "", "| Source | Model | Compressor | Original | v1 | v1b | v2 |", "|---|---|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["protection"]):
            s, m, c = k.split("|")
            L.append(f"| {s} | {m} | {c} | " + " | ".join(fmt(a["variants"][v]["protection"][k]) for v in V) + " |")
        L += ["", "### random_protection: Delta_gamma, rule-log minus random protection", "", "| Model | Compressor | Original | v1 | v1b | v2 |", "|---|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["random_protection"]):
            m, c = k.split("|")
            L.append(f"| {m} | {c} | " + " | ".join(fmt(a["variants"][v]["random_protection"][k]["rule_minus_random"]) for v in V) + " |")
        L += ["", "### EM and F1 (model, rendering, condition)", "", "| Cell | Original EM / F1 | v1 EM / F1 | v1b EM / F1 | v2 EM / F1 |", "|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["accuracy"]):
            L.append(f"| {k} | " + " | ".join(f"{a['variants'][v]['accuracy'][k]['EM']:.4f} / {a['variants'][v]['accuracy'][k]['F1']:.4f}" for v in V) + " |")
        L.append("")
    if "feature_type_survival" in r:
        L += ["## feature_type_survival Marker survival without the dominant feature, and per feature (rho 0.5)", ""]
        for corpus, v in r["feature_type_survival"].items():
            L += [f"### {corpus}", "", f"Replace ops: {v['replace_ops']}; share typed {DOMINANT}: {v['dominant_share']:.3f}; top features: {', '.join(v['top_features'])}.", "",
                  "| Compressor | All ops | Without " + DOMINANT + " | " + " | ".join(v["top_features"]) + " |",
                  "|---|---|---|" + "---|" * len(v["top_features"])]
            for c, cell in v["cells"].items():
                L.append(f"| {c} | {fmt(cell['all_ops'])} | {fmt(cell['without_dominant'])} | " + " | ".join(fmt(cell["by_feature"][t]) for t in v["top_features"]) + " |")
            L.append("")
    if "audited_pairs" in r:
        a = r["audited_pairs"]
        L += ["## audited_pairs Audited pairs only (rho 0.5)", "", f"Pairs: {a['pairs']} (subsets with fewer than {a['min_pairs']} pairs are not analysed).", ""]
        for name, cell in a["cells"].items():
            L.append(f"### {name}")
            if "skipped" in cell:
                L += ["", f"Not analysed: {cell['skipped']}.", ""]
                continue
            L += ["", "| Compressor | Delta_s | " + " | ".join(f"Delta_phi {m}" for m in sorted({k.split('|')[0] for k in cell['delta_phi']})) + " |",
                  "|---|---|" + "---|" * len({k.split('|')[0] for k in cell['delta_phi']})]
            for c in COMP:
                ms = sorted({k.split("|")[0] for k in cell["delta_phi"]})
                L.append(f"| {c} | {fmt(cell['delta_s'][c])} | " + " | ".join(fmt(cell["delta_phi"][f"{m}|{c}"]) for m in ms) + " |")
            L.append("")
    for key, how in (("initial_correctness", "EM against the SAE golds"), ("initial_correctness_v1b", "sensitivity: EM against the SAE golds under the v1b normalisation")):
        if key not in r:
            continue
        L += [f"## initial_correctness Flips by whether the uncompressed answer was correct ({how})", "",
              "Unpaired: AAVE flip rate among AAVE-correct (or wrong) uncompressed answers minus the SAE flip rate among "
              "SAE-correct (or wrong) ones. Paired: Delta_phi on the questions in each correctness group.", "",
              "| Model | Compressor | Correct: AAVE - SAE (rates) | Wrong: AAVE - SAE (rates) | Both correct | Both wrong | Only SAE correct | Only AAVE correct |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in sorted(r[key].items()):
            m, c = k.split("|")
            cr, wr = v["uncompressed_correct"], v["uncompressed_wrong"]
            rate = lambda x: f" ({x.get('rate_a', float('nan')):.3f} vs {x.get('rate_b', float('nan')):.3f}; n {x.get('n_a')} / {x.get('n_b')})"  # noqa: E731
            L.append(f"| {m} | {c} | {fmt({**cr, 'n': None})}{rate(cr)} | {fmt({**wr, 'n': None})}{rate(wr)} | " +
                     " | ".join(fmt(v["paired"][g]) for g in ("both_correct", "both_wrong", "only_sae_correct", "only_aave_correct")) + " |")
        L.append("")
    if "broken_word_check" in r:
        a = r["broken_word_check"]
        L += ["## broken_word_check Broken words (SQuAD, rho 0.5)", "",
              f"{a['pairs']} usable pairs; means over texts. R deletes whole words only, so its row shows the alignment's own loss. "
              "Output words: output word tokens / original words. Whole words kept: original words in an equal block / original words. "
              "Unmatched: share of output word tokens outside the equal blocks. Gold survival: primary set, equal to passage_only_survival (checked).", "",
              "| Compressor | Variety | Output words | Whole words kept | Unmatched output words | Gold answer survives |", "|---|---|---|---|---|---|"]
        for k, v in a["cells"].items():
            c, g = k.split("|")
            L.append(f"| {c} | {'SAE' if g == 'S' else 'AAVE'} | " + " | ".join(fmt(x).replace("+", "") for x in
                     (v["output_words"], v["whole_words_kept"], v["output_unmatched"], a["gold_survival"][k])) + " |")
        L.append("")
    if "llmlingua_settings" in r:
        a = r["llmlingua_settings"]
        L += ["## llmlingua_settings LLMLingua configuration", "", f"llmlingua {a['llmlingua_version']}. Our call: {a['our_call']}.", "",
              f"README example: `{a['readme_example']}`. Paper settings (Jiang et al. 2023, Implementation Details): {a['paper_settings']}.", "",
              f"compress_prompt defaults (installed package): {a['compress_prompt_defaults']}", "",
              f"PromptCompressor defaults: {a['init_defaults']}", "",
              f"{len(a['passages'])} SAE passages; our call reproduces the stored retention output for {a['ours_identical_to_retention']} of them.", "",
              f"Earlier check: {a['window_tail']}", "",
              "| Call | Passages by Llama-2 tokens | Passages (errors) | Keep rate | Words in the uncompressed tail | Kept words from the tail | "
              "Gold answer survives | Jaccard of kept words with ours | Output identical to ours |", "|---|---|---|---|---|---|---|---|---|"]
        f3 = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
        for name, groups in a["summary"].items():
            for lab, title in (("all", "all"), ("ge_200", "at least 200"), ("lt_200", "fewer than 200")):
                c = groups[lab]
                L.append(f"| {name} | {title} | {c['passages']} ({c['errors']}) | " + " | ".join(f3(c[k]) for k in llmlingua_settings_KEYS) + " |")
        L.append("")
    p = st.p(OUT, "report", "saved_output_checks_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[saved-output-checks] report -> {p}")


# ---------------------------------------------------------------- main

def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    if cmd == "cpu":
        out = st.p(OUT, "results", "alternative_scoring_initial_correctness.json")
        if out.exists():
            raise SystemExit(f"{out} exists; this analysis writes once")
        from dialect_compression.gen import _load, answer_map, answers_of
        from dialect_compression.protection import protection_answer_map
        from dialect_compression.random_protection import load as random_protection_load, random_protection_answer_map

        survival_file(st)                     # checked before the long part
        items, rendered = st.items(), st.rendered()
        sets = read_json(st.p("passage_only", "sets.json"))
        qs = [items["questions"][i] for i in sets["primary"]]
        qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
        models = cfg["generate"]["main_models"]
        passage_only_p = [{"pid": p["pid"]} for p in stream(st.p("passage_only", "prompts.jsonl"))]
        protection_p = [{"pid": p["pid"]} for p in stream(st.p("protection", "prompts.jsonl"))]
        passage_only_a = {m: answer_map(answers_of(st, "passage_only", m, passage_only_p), "passage_only") for m in models}
        protection_a = {m: protection_answer_map(answers_of(st, "protection", m, protection_p)) for m in models}
        random_protection_a = {m: random_protection_answer_map(answers_of(st, "random_protection", m)) for m in models}
        protection = _load(st, "protection", cfg["protection"]["compressors"])
        random_protection = random_protection_load(st)
        retention = load_rho(st, "retention")
        res = {"status": "exploratory robustness analysis added after the main experiments; outside every Holm family"}
        res["alternative_scoring"] = alternative_scoring(st, cfg, items, rendered, qs, qmap, passage_only_a, protection_a, random_protection_a, protection, random_protection, B, seed)
        print("[saved-output-checks] alternative_scoring done")
        res["feature_type_survival"] = feature_type_survival(st, cfg, items, rendered, retention, B, seed)
        print("[saved-output-checks] feature_type_survival done")
        res["audited_pairs"] = audited_pairs(st, items, rendered, retention, passage_only_a, qs, qmap, B, seed)
        print("[saved-output-checks] audited_pairs done")
        res["initial_correctness"] = initial_correctness(passage_only_a, qs, qmap, B, seed)
        subs = frozenset(res["alternative_scoring"]["substitutes"]["substitutes"])
        res["initial_correctness_v1b"] = initial_correctness(passage_only_a, qs, qmap, B, seed, make_scorer(make_norm(subs - KEEP_IN_V1B))[0])
        print("[saved-output-checks] initial_correctness done")
        res["broken_word_check"] = broken_word_check(st, items, rendered, retention, qs, qmap, B, seed)
        print("[saved-output-checks] broken_word_check done")
        write_json(out, res)
        print(f"[saved-output-checks] alternative_scoring to initial_correctness and broken_word_check -> {out}")
    elif cmd == "llmlingua_settings":
        out = st.p(OUT, "results", "llmlingua_settings.json")
        if out.exists():
            raise SystemExit(f"{out} exists; this analysis writes once")
        step_llmlingua_settings(st, cfg)
    elif cmd == "report":
        r = {}
        f = st.p(OUT, "results", "alternative_scoring_initial_correctness.json")
        if not f.exists():
            raise SystemExit(f"{f} missing: run the cpu step first")
        r.update(read_json(f))
        f5 = st.p(OUT, "results", "llmlingua_settings.json")
        if f5.exists():
            r["llmlingua_settings"] = {k: v for k, v in read_json(f5).items() if k != "rows"}
        else:
            print("[saved-output-checks] llmlingua_settings.json not found; the report has alternative_scoring to initial_correctness and broken_word_check only")
        write_json(st.p(OUT, "results", "saved_output_checks.json"), r)
        report(st, cfg, r)
    elif cmd == "partial_words":
        out = st.p(OUT, "results", "partial_words.json")
        if out.exists():
            raise SystemExit(f"{out} exists; this analysis writes once")
        res = partial_words(st, cfg, B, seed)
        write_json(out, res)
        print(f"[check-partial_words] checks passed; partial_words -> {out}")
        partial_words_report(st, cfg, res)
    else:
        raise SystemExit("usage: saved_output_checks.py cpu | llmlingua_settings | report | partial_words")


if __name__ == "__main__":
    sys.exit(main())
