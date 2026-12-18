"""

Added after the main experiments; exploratory; outside every Holm family. SQuAD only.

  change_kinds  (saved answers, CPU) The saved all-questions results of passage_only (passage_only.json, all_questions), and every flip split by whether
      the uncompressed (U) and the compressed answer are correct: right_to_wrong, wrong_to_right, wrong_to_other_wrong,
      right_reworded (both correct, different normalised answers). A flip keeps its definition (score.is_flip); correct =
      EM against the SAE golds, with v1b (saved_output_checks.py, alternative_scoring) as sensitivity. Per model, variety and condition, and
      AAVE minus SAE, on the questions with all four answers: all questions (L1, L2, SC, R) and the primary set (also
      RL1, RL1W, RSC of own_length_random), with each compressor minus its own-length random deletion. The four AAVE-minus-SAE shares
      must add up to the reported flip difference (passage_only.json, length_matched_controls.json); the script stops otherwise.
  content_pairs  (saved outputs, CPU) Delta_s, Delta_phi and Delta_gamma (and compressor minus own-length random) on the audited
      pairs that BOTH annotators labelled CONTENT_PRESERVED = YES. Stops unless it reproduces audited_pairs's all-audited cells.
  other_rates  (GPU) Answers at keep rates 0.75 and 0.33: L1, L2, SC (saved retention compressions) and random deletion matched to each
      one's own length at that rate (RL1, RSC: new, own_length_random's rule; for L2 the saved R, which is matched to L2), llama8b to gemma9b,
      passage_only's prompt, primary set. U is taken from passage_only.
  word_choice  (GPU) Remedy test at 0.5, an oracle because it needs the SAE text. The words to keep are chosen on the SAE passage
      (the SAE words that survive whole in the compressor's saved SAE output) and projected onto the AAVE passage by the
      Delta_s word alignment: an AAVE word in an equal block follows its SAE word; the words of a replaced block follow
      the block's SAE words; an inserted word follows the SAE word before and the SAE word after it. They are kept if at
      least half of those SAE words were kept (tie rule: a tie keeps the word). Conditions, per compressor c:
        P-c   AAVE passage, projected choice (AAVE question)
        RP-c  AAVE passage, random deletion keeping as many words as P-c (R's seed rule)
        W-c   each passage reduced to the words the normal output kept whole, by the same word deletion as P-c and RP-c (both
              varieties): separates the choice of words from how the text is written out (c's own output also drops
              punctuation and joins words; P-c and RP-c do not)
      Primary comparison (fixed before word_choice ran): projected_rebuilt minus rebuilt, that is P-c against W-c on the AAVE side
      with W-c on the SAE side of both, so every text is written out the same way: flip difference and gap change, four
      models. Every other comparison (with normal compression, with RP-c, EM, F1, gold-answer survival) is secondary.

Reads: configs/main.yaml; runs/rendering_audit (items, renderings, both annotators' audit labels); runs/retention/compress, runs/retention/results;
  runs/passage_only (sets, prompts, gen, results); runs/saved_output_checks/results/saved_output_checks.json; runs/length_matched_controls (prompts, compress, gen, results).
Writes only under runs/further_analyses/: results/{change_kinds_content_pairs.json,prepare_other_rates.json,prepare_word_choice_<c>.json,other_rates.json,word_choice_<c>.json},
  report/*.md, compress/, prompts_<set>.jsonl, gen/<set>/<M>/. Each prepare step runs once.

Run from the repository root (sets: other_rates_0.75, other_rates_0.33, word_choice_SC, word_choice_L2):
  python scripts/exploratory/further_analyses.py cpu                        (env-stats; change_kinds and content_pairs)
  python scripts/exploratory/further_analyses.py prepare other_rates | word_choice <SC|L2>  (env-stats)
  python scripts/exploratory/further_analyses.py speed                      (env-stats; own_length_random's saved generation speed)
  python scripts/exploratory/further_analyses.py generate <set> <M> <n>      (env-gen, one GPU; shard = SLURM_ARRAY_TASK_ID)
  python scripts/exploratory/further_analyses.py analyze other_rates | word_choice <SC|L2>  (env-stats)
"""
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_output_checks as RA  # noqa: E402
import length_matched_controls as RB  # noqa: E402

from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.score import answer_survives, exact_match, f1_score, is_flip  # noqa: E402
from dialect_compression.study import Study  # noqa: E402

OUT = "further_analyses"
CATS = ("right_to_wrong", "wrong_to_right", "wrong_to_other_wrong", "right_reworded")
passage_only_C = ("L1", "L2", "SC", "R")
own_length_random_C = ("RL1", "RL1W", "RSC")
CMP = RB.F1_CMP                                          # compressor, own-length random deletion (0.5)
BOTH_YES = 123                                           # audited pairs both annotators labelled content-preserving (rendering_audit agreement)
RATES = (0.75, 0.33)
other_rates_NEW = {"RL1": "L1", "RSC": "SC"}
other_rates_CMP = (("L1", "RL1"), ("L2", "R"), ("SC", "RSC"))
other_rates_C = ("L1", "RL1", "L2", "R", "SC", "RSC")
word_choice_C = ("SC", "L2")                                      # L1 dropped
word_choice_SAE_RANDOM = {"SC": "RSC", "L2": "R"}                 # SAE side of the random control
SETS = tuple(f"other_rates_{r}" for r in RATES) + tuple(f"word_choice_{c}" for c in word_choice_C)
SHARDS = {"other_rates": {"llama8b": 1, "qwen14b": 2, "mistral7b": 1, "gemma9b": 1}, "word_choice": {"llama8b": 1, "qwen14b": 1, "mistral7b": 1, "gemma9b": 1}}   # own_length_random speed: 0.47 to 1.3 million prompts per GPU-hour
TOL = 1e-9


# ---------------------------------------------------------------- shared

def bs(cfg) -> tuple[int, int]:
    return cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]


def qmap_of(items) -> dict:
    return {q["pos"]: q["ppos"] for q in items["questions"]}


def saved_answers(st, models, own_length_random: bool = True, drop: bool = False) -> dict:
    """model -> answer map of passage_only (all questions) plus, with own_length_random, the own-length random deletions of own_length_random (primary set).
    Stops if an expected answer is missing; with drop, answers stopped by max_tokens are left out."""
    from dialect_compression.gen import answer_map, answers_of

    passage_only_p = read_jsonl(st.p("passage_only", "prompts.jsonl"))
    out = {}
    for m in models:
        a = answer_map(answers_of(st, "passage_only", m, None if drop else passage_only_p, drop_length_stops=drop), "passage_only")
        if own_length_random:
            a.update(new_answers(st, "length_matched_controls", "squad", m, drop))
        out[m] = a
    return out


def new_answers(st, exp: str, which: str, m: str, drop: bool = False) -> dict:
    rows = RB._rows(st, exp, "gen", which, m)
    new = {(r["qpos"], r["rendering"], r["condition"]): r["answer"] for r in rows if not (drop and r.get("length_stop"))}
    if not drop:
        miss = [p["pid"] for p in read_jsonl(st.p(exp, f"prompts_{which}.jsonl")) if (p["qpos"], p["rendering"], p["condition"]) not in new]
        if miss:
            raise SystemExit(f"{exp} {which} {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run those shards")
    return new


def load_retention(st, comps, rhos) -> dict:
    """job_id -> {"compressed", "achieved_keep_rate"} of the SQuAD compressions, read one row at a time."""
    out = {}
    for c in comps:
        for r in RA.stream(st.p("retention", "compress", f"{c}.jsonl")):
            if r["corpus"] == "squad" and r["rho"] in rhos:
                out[r["job_id"]] = {"compressed": r.get("compressed"), "achieved_keep_rate": r.get("achieved_keep_rate")}
    return out


def check_sum(name: str, got: float, want) -> None:
    RA.check(name, got, want, TOL)


def diff_cell(a: dict, b: dict, qmap, B, seed) -> dict:
    """Mean of a - b over shared questions, clustered by paragraph."""
    return RB.cell({k: a[k] - b[k] for k in sorted(set(a) & set(b))}, qmap, B, seed)


# ---------------------------------------------------------------- change_kinds

def flip_category(u: str, c: str, golds, em) -> str | None:
    """None if the answer did not change; otherwise one of CATS."""
    if not is_flip(c, u):
        return None
    ru, rc = em(u, golds) == 1.0, em(c, golds) == 1.0
    return ("right_reworded" if rc else "right_to_wrong") if ru else ("wrong_to_right" if rc else "wrong_to_other_wrong")


def split_items(qs, a: dict, c: str, em) -> dict:
    """category -> variety -> {question: 0/1}, on the questions answered in both varieties under U and c."""
    out = {k: {"S": {}, "A": {}} for k in CATS}
    for q in qs:
        keys = {(g, x): (q["pos"], g, x) for g in ("S", "A") for x in ("U", c)}
        if any(k not in a for k in keys.values()):
            continue
        for g in ("S", "A"):
            cat = flip_category(a[keys[(g, "U")]], a[keys[(g, c)]], q["answers"], em)
            for k in CATS:
                out[k][g][q["pos"]] = float(cat == k)
    return out


def change_kinds_part(qs, answers: dict, conds, cmps, em, reported, qmap, B, seed) -> dict:
    """reported(model, cond) -> the reported flip difference that the four categories must add up to."""
    res = {"cells": {}, "minus_random": {}}
    for m, a in answers.items():
        d = {}
        for c in conds:
            it = split_items(qs, a, c, em)
            cells, d[c] = {}, {}
            for k in CATS:
                d[c][k] = {q: it[k]["A"][q] - it[k]["S"][q] for q in it[k]["S"]}
                cells[k] = {"S": RB.cell(it[k]["S"], qmap, B, seed), "A": RB.cell(it[k]["A"], qmap, B, seed),
                            "A-S": RB.cell(d[c][k], qmap, B, seed)}
            check_sum(f"change_kinds {m}|{c}: the four categories", sum(v["A-S"]["estimate"] for v in cells.values()), reported(m, c))
            res["cells"][f"{m}|{c}"] = cells
        for c, rc in cmps:
            res["minus_random"][f"{m}|{c}-{rc}"] = {k: diff_cell(d[c][k], d[rc][k], qmap, B, seed) for k in CATS}
    return res


def change_kinds(st, cfg, items, rendered, answers) -> dict:
    from dialect_compression.study import pair_texts

    B, seed = bs(cfg)
    qmap = qmap_of(items)
    passage_only = read_json(st.p("passage_only", "results", "passage_only.json"))
    own_length_random = read_json(st.p("length_matched_controls", "results", "length_matched_controls.json"))["squad"]["all_answers"]
    subs, info = RA.determiner_substitutes(list(pair_texts(items, rendered, "squad")), rendered, RA.MIN_SUB_OPS)
    want = read_json(st.p("saved_output_checks", "results", "saved_output_checks.json"))["alternative_scoring"]["substitutes"]["substitutes"]
    if sorted(subs) != sorted(want):
        raise SystemExit(f"change_kinds: determiner substitutes {sorted(subs)} != alternative_scoring's {sorted(want)}")
    scorers = {"EM": exact_match, "v1b": RA.make_scorer(RA.make_norm(subs - RA.KEEP_IN_V1B))[0]}

    def rep(part):
        def f(m, c):
            if c in own_length_random_C:
                return own_length_random[f"phi|{m}|{c}"]["estimate"]
            return (passage_only[part]["reference_R"] if c == "R" else passage_only[part]["cells"])[f"phi|{m}|{c}"]["estimate"]
        return f
    prim = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    out = {"saved_all_questions": {k: passage_only["all_questions"][k] for k in ("cells", "reference_R", "H3", "H4", "family_size")}}
    for name, em in scorers.items():
        out[name] = {"all_questions": change_kinds_part(items["questions"], answers, passage_only_C, (("L2", "R"),), em, rep("all_questions"), qmap, B, seed),
                     "primary": change_kinds_part(prim, answers, passage_only_C + own_length_random_C, CMP, em, rep("primary"), qmap, B, seed)}
    # the gap changes of the saved all-questions results are reproduced too
    for m, a in answers.items():
        for c in passage_only_C:
            got = RB.cell(M.gap_items(items["questions"], a, "A", c), qmap, B, seed)
            part = passage_only["all_questions"]["reference_R" if c == "R" else "cells"][f"gamma|{m}|{c}"]
            RA.check(f"change_kinds all questions gamma|{m}|{c}", got["estimate"], part["estimate"])
            if got["n"] != part["n"]:
                raise SystemExit(f"change_kinds all questions gamma|{m}|{c}: n {got['n']} != {part['n']}")
    return out


# ---------------------------------------------------------------- content_pairs

def content_yes_both(st) -> tuple[set, set]:
    """(all audited paragraphs, those both annotators labelled CONTENT_PRESERVED = YES)."""
    la = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "labels_rendering_audit_audit.jsonl"))}
    lb = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "annotator_B", "labels_rendering_audit_audit_B.jsonl"))}
    if set(la) != set(lb) or len(la) != 150:
        raise SystemExit(f"audit label files do not line up: {len(la)} and {len(lb)} pairs")
    for r in list(la.values()) + list(lb.values()):
        if r.get("CONTENT_PRESERVED") not in ("YES", "NO"):
            raise SystemExit(f"unknown CONTENT_PRESERVED label {r.get('CONTENT_PRESERVED')!r} for {r.get('item_key')}")
    pos = lambda k: int(k.split(":")[1])   # noqa: E731
    return {pos(k) for k in la}, {pos(k) for k in la if la[k]["CONTENT_PRESERVED"] == lb[k]["CONTENT_PRESERVED"] == "YES"}


def content_pairs_cells(keep: set, qs, answers, pairs, retention, qmap, B, seed) -> dict:
    out = {"pairs": len(keep), "delta_s": {}, "delta_s_minus_R": {}, "phi": {}, "gamma": {}, "phi_minus_random": {}, "gamma_minus_random": {}}
    ds = {}
    for c in passage_only_C:
        vals = {}
        for pos in sorted(keep & set(pairs)):
            cs, cd = (retention.get(f"squad:{pos}:{g}:{c}:0.5") for g in ("S", "A"))
            if cs and cd and cs["compressed"] is not None and cd["compressed"] is not None:
                v = M.delta_s_text(*pairs[pos], cs["compressed"], cd["compressed"])
                if v is not None:
                    vals[pos] = v
        ds[c] = vals
        out["delta_s"][c] = RB.text_cell(vals, B, seed)
    for c in ("L1", "L2", "SC"):
        out["delta_s_minus_R"][c] = RB.text_cell({k: ds[c][k] - ds["R"][k] for k in set(ds[c]) & set(ds["R"])}, B, seed)
    sub = [q for q in qs if q["ppos"] in keep]
    out["questions"] = len(sub)
    for m, a in answers.items():
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(sub, a, "A", c) for c in passage_only_C + own_length_random_C}
            for c in it:
                out[name][f"{m}|{c}"] = RB.cell(it[c], qmap, B, seed)
            for c, rc in CMP:
                out[f"{name}_minus_random"][f"{m}|{c}-{rc}"] = diff_cell(it[c], it[rc], qmap, B, seed)
    return out


def content_pairs(st, cfg, items, rendered, answers) -> dict:
    from dialect_compression.study import pair_texts

    B, seed = bs(cfg)
    every, both = content_yes_both(st)
    if len(both) != BOTH_YES:
        raise SystemExit(f"content_pairs: {len(both)} pairs both annotators labelled content-preserving, the agreement table says {BOTH_YES}")
    pairs = {p: (s, d) for p, s, d in pair_texts(items, rendered, "squad")}
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    retention = load_retention(st, passage_only_C, (0.5,))
    args = (qs, answers, pairs, retention, qmap_of(items), B, seed)
    allc = content_pairs_cells(every, *args)
    audited_pairs = read_json(st.p("saved_output_checks", "results", "saved_output_checks.json"))["audited_pairs"]["cells"]["all_audited"]
    for c in passage_only_C:
        RA.check(f"content_pairs all audited delta_s {c}", allc["delta_s"][c]["estimate"], audited_pairs["delta_s"][c]["estimate"])
        for m in answers:
            RA.check(f"content_pairs all audited phi {m}|{c}", allc["phi"][f"{m}|{c}"]["estimate"], audited_pairs["delta_phi"][f"{m}|{c}"]["estimate"])
    return {"all_audited": allc, "both_content_preserved": content_pairs_cells(both, *args)}


def step_cpu(st, cfg) -> None:
    items, rendered = st.items(), st.rendered()
    answers = saved_answers(st, cfg["generate"]["main_models"])
    res = {"status": "exploratory; outside every Holm family",
           "change_kinds": change_kinds(st, cfg, items, rendered, answers), "content_pairs": content_pairs(st, cfg, items, rendered, answers)}
    write_json(st.p(OUT, "results", "change_kinds_content_pairs.json"), res)
    report_cpu(st, cfg, res)


# ---------------------------------------------------------------- other_rates and word_choice: texts and prompts

def delete_words(text: str, keep: set) -> str:
    """Keep the word tokens with these indices; everything else as compress.random_delete (punctuation stays,
    spaces are collapsed)."""
    out, prev = [], 0
    for i, t in enumerate(sv.tokens(text)):
        out.append(text[prev:t.start])
        if i in keep:
            out.append(t.text)
        prev = t.end
    out.append(text[prev:])
    s = re.sub(r"[ \t]+", " ", "".join(out))
    return re.sub(r" +([,.;:!?])", r"\1", s).strip()


def kept_words(text: str, compressed: str) -> set:
    """Indices of the words of `text` that survive whole in `compressed` (survival.word_survival, PARTIAL not kept)."""
    return {i for i, x in enumerate(sv.word_survival(sv.tokens(text), sv.tokens(compressed))) if x == sv.KEPT}


def project(sae: str, dia: str, kept: set) -> tuple[set, dict]:
    """The SAE choice `kept` carried to the AAVE words (module docstring, word_choice). Also counts AAVE words by block type and
    the words decided by a tie."""
    st_, dt_ = sv.tokens(sae), sv.tokens(dia)
    out, n = set(), {"equal": 0, "replace": 0, "insert": 0, "tie": 0}
    for o in sv.diff_ops(st_, dt_):
        js = range(o.j1, o.j2)
        if o.tag == "equal":
            out.update(o.j1 + k for k in range(o.i2 - o.i1) if o.i1 + k in kept)
        elif o.tag in ("replace", "insert"):
            src = list(range(o.i1, o.i2)) if o.tag == "replace" else [i for i in (o.i1 - 1, o.i1) if 0 <= i < len(st_)]
            k = sum(i in kept for i in src)
            if src and 2 * k >= len(src):
                out.update(js)
            if src and 2 * k == len(src):
                n["tie"] += len(js)
        if o.tag in n:
            n[o.tag] += len(js)
    return out, n


def require_equal_counts(name: str, chk: dict) -> None:
    if chk["mismatched"]:
        raise SystemExit(f"{name}: {chk['mismatched']} texts do not keep the matched number of words ({chk})")


def prompt_rows(pid: str, items, rendered, primary, texts) -> list[dict]:
    """texts: list of (rendering, condition, function ppos -> passage or None)."""
    from dialect_compression.gen import question_text
    from dialect_compression.generate import squad_prompt

    out = []
    for qi in primary:
        q = items["questions"][qi]
        for g, cond, fn in texts:
            qt, passage = question_text(items, rendered, q["pos"], g), fn(q["ppos"])
            if qt is None or passage is None:
                continue
            out.append({"pid": f"{pid}:{q['pos']}:{g}:{cond}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g, "condition": cond,
                        "prompt": squad_prompt(passage, qt)})
    return out


def once(st, name: str) -> None:
    if st.p(OUT, name).exists():
        raise SystemExit(f"{st.p(OUT, name)} exists; prepare runs once")


def step_prepare_other_rates(st, cfg) -> None:
    from dialect_compression.study import text_units

    for r in RATES:
        once(st, f"prompts_other_rates_{r}.jsonl")
    items, rendered = st.items(), st.rendered()
    retention = load_retention(st, passage_only_C, RATES)
    units = [u for u in text_units(items, rendered, cfg) if u["corpus"] == "squad"]
    primary = read_json(st.p("passage_only", "sets.json"))["primary"]
    chk, n = {}, {}
    for rho in RATES:
        key = lambda u, c: f"squad:{u['pos']}:{u['rendering']}:{c}:{rho}"   # noqa: E731,B023
        miss = [key(u, c) for u in units for c in passage_only_C if key(u, c) not in retention]
        if miss:
            raise SystemExit(f"{len(miss)} retention records missing, e.g. {miss[:3]}")
        comp = {k: v["compressed"] for k, v in retention.items()}
        for cond, ref in other_rates_NEW.items():
            jobs = [{**u, "job_id": key(u, cond), "compressor": cond, "rho": rho, "match_key": key(u, ref)} for u in units]
            rows = RB.matched_random(jobs, retention, False)
            chk[f"{cond}|{rho}"] = RB.keep_check(rows, retention)
            require_equal_counts(f"other_rates {cond} {rho}", chk[f"{cond}|{rho}"])
            write_jsonl(st.p(OUT, "compress", f"squad_{cond}_{rho}.jsonl"), rows)
            comp.update({r["job_id"]: r["compressed"] for r in rows})
        # the saved R is L2's own-length random deletion
        chk[f"R|{rho}"] = RB.keep_check([{"compressed": comp[key(u, "R")], "match_key": key(u, "L2")} for u in units], retention)
        require_equal_counts(f"other_rates saved R {rho}", chk[f"R|{rho}"])
        texts = [(g, c, lambda p, g=g, c=c, rho=rho: comp.get(f"squad:{p}:{g}:{c}:{rho}")) for g in ("S", "A") for c in other_rates_C]
        pr = prompt_rows(f"other_rates_{rho}", items, rendered, primary, texts)
        write_jsonl(st.p(OUT, f"prompts_other_rates_{rho}.jsonl"), pr)
        n[str(rho)] = len(pr)
    write_json(st.p(OUT, "results", "prepare_other_rates.json"), {"prompts_per_model": n, "keep_checks": chk})
    print(f"[further-analyses] other_rates: prompts per model {n} (total {sum(n.values())}); keep checks {chk}")


def step_prepare_word_choice(st, cfg, c: str) -> None:
    from dialect_compression.compress import random_delete
    from dialect_compression.study import text_units

    once(st, f"prompts_word_choice_{c}.jsonl")
    items, rendered = st.items(), st.rendered()
    retention = load_retention(st, (c,), (0.5,))
    k_text = {u["pos"]: u["k_text"] for u in text_units(items, rendered, cfg) if u["corpus"] == "squad"}
    from dialect_compression.gen import passage_text
    P, RP, W = {}, {}, {"S": {}, "A": {}}
    rows, mism, totals, kr = [], 0, {"equal": 0, "replace": 0, "insert": 0, "tie": 0}, {"P": [], "W": [], "normal": [], "SAE": []}
    for p in items["passages"]:
        pos, sae, dia = p["pos"], p["context"], passage_text(items, rendered, p["pos"], "A")
        cs, cd = (retention.get(f"squad:{pos}:{g}:{c}:0.5", {}).get("compressed") for g in ("S", "A"))
        if dia is None or cs is None or cd is None:
            continue
        ks, kd = kept_words(sae, cs), kept_words(dia, cd)
        kp, cnt = project(sae, dia, ks)
        for k in totals:
            totals[k] += cnt[k]
        texts = {"P": delete_words(dia, kp), "RP": random_delete(dia, len(kp), k_text[pos], "A"),
                 "WS": delete_words(sae, ks), "WA": delete_words(dia, kd)}
        mism += sum(len(sv.tokens(texts[k])) != n for k, n in (("P", len(kp)), ("RP", len(kp)), ("WS", len(ks)), ("WA", len(kd))))
        P[pos], RP[pos], W["S"][pos], W["A"][pos] = texts["P"], texts["RP"], texts["WS"], texts["WA"]
        nd = len(sv.tokens(dia))
        kr["P"].append(len(kp) / nd)
        kr["W"].append(len(kd) / nd)
        kr["normal"].append(len(sv.tokens(cd)) / nd)
        kr["SAE"].append(len(ks) / len(sv.tokens(sae)))
        rows.append({"pos": pos, **texts})
    if mism:
        raise SystemExit(f"word_choice {c}: {mism} texts do not keep the chosen number of words")
    write_jsonl(st.p(OUT, "compress", f"word_choice_{c}.jsonl"), rows)
    tx = [("A", f"P-{c}", P.get), ("A", f"RP-{c}", RP.get), ("S", f"W-{c}", W["S"].get), ("A", f"W-{c}", W["A"].get)]
    pr = prompt_rows(f"word_choice_{c}", items, rendered, read_json(st.p("passage_only", "sets.json"))["primary"], tx)
    write_jsonl(st.p(OUT, f"prompts_word_choice_{c}.jsonl"), pr)
    info = {"passages": len(rows), "prompts_per_model": len(pr), "aave_words_by_block": totals,
            "words_kept": {"projected AAVE": float(np.mean(kr["P"])), "rebuilt AAVE": float(np.mean(kr["W"])), "normal AAVE output": float(np.mean(kr["normal"])),
                          "SAE words kept whole": float(np.mean(kr["SAE"]))}}
    write_json(st.p(OUT, "results", f"prepare_word_choice_{c}.json"), info)
    print(f"[further-analyses] word_choice {c}: {info}")


def step_speed(st, cfg) -> None:
    """Prompts per GPU-hour of the saved own_length_random answers (the generation rows' _meta), to size other_rates to longllmlingua_aae."""
    for w in RB.SETS:
        for m in cfg["generate"]["main_models"]:
            meta = [r for f in st.p("length_matched_controls", "gen", w, m).glob("shard_*.jsonl") for r in RA.stream(f) if r.get("_meta")]
            n, t = sum(r["prompts"] for r in meta), sum(r["seconds"] for r in meta)
            print(f"[further-analyses] own_length_random {w} {m}: {n} prompts in {t / 3600:.2f} GPU-hours" + (f" ({n / t * 3600:,.0f} per hour, loading time not counted)" if t else ""))


def step_generate(st, cfg, which: str, model: str, n: int) -> None:
    from dialect_compression.generate import run
    from dialect_compression.study import shard

    if which not in SETS:
        raise SystemExit(f"set must be one of {SETS}")
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(OUT, f"prompts_{which}.jsonl")), i, n), model, cfg, out_path=st.p(OUT, "gen", which, model, f"shard_{i:03d}.jsonl"))
    print(f"[further-analyses] {which} {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- other_rates and word_choice: analysis

def level_cells(qs, answers: dict, texts, text_of, qmap, B, seed) -> dict:
    """EM, F1, flip rate (per model) and gold-answer survival for each (rendering, condition), on the questions every
    model answered under all of them and U; plus the per-question values for paired differences."""
    common = [q for q in qs if all((q["pos"], g, c) in a for a in answers.values() for g, c in [*texts, ("S", "U"), ("A", "U")])]
    out, raw = {"questions": len(common), "cells": {}, "gold_survival": {}}, {}
    for g, c in texts:
        v = {q["pos"]: float(answer_survives(q["answers"], text_of(q, g, c))) for q in common}
        raw[("gold", g, c)] = v
        out["gold_survival"][f"{g}|{c}"] = RB.cell(v, qmap, B, seed)
        for m, a in answers.items():
            vals = {"EM": {q["pos"]: exact_match(a[(q["pos"], g, c)], q["answers"]) for q in common},
                    "F1": {q["pos"]: f1_score(a[(q["pos"], g, c)], q["answers"]) for q in common},
                    "flip": {q["pos"]: float(is_flip(a[(q["pos"], g, c)], a[(q["pos"], g, "U")])) for q in common}}
            for k, x in vals.items():
                raw[(m, k, g, c)] = x
            out["cells"][f"{m}|{g}|{c}"] = {k: RB.cell(x, qmap, B, seed) for k, x in vals.items()}
    return out, raw


def step_analyze_other_rates(st, cfg) -> None:
    B, seed = bs(cfg)
    models = cfg["generate"]["main_models"]
    items = st.items()
    qmap = qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    own_length_random = read_json(st.p("length_matched_controls", "results", "length_matched_controls.json"))["squad"]
    ret = read_json(st.p("retention", "results", "retention.json"))["cells"]
    retention = load_retention(st, passage_only_C, RATES)
    res = {"status": "exploratory, added on 8 December 2026; outside every Holm family", "prepare": read_json(st.p(OUT, "results", "prepare_other_rates.json")),
           "0.5": {"all_answers": {}}, "rates": {}}
    base = saved_answers(st, models)
    # 0.5 recomputed from the saved answers (must equal length_matched_controls.json), for the table next to the new rates
    for m, a in base.items():
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, "A", c) for c in other_rates_C}
            for c in other_rates_C:
                res["0.5"]["all_answers"][f"{name}|{m}|{c}"] = RB.cell(it[c], qmap, B, seed)
            for c, rc in other_rates_CMP:
                d = diff_cell(it[c], it[rc], qmap, B, seed)
                RA.check(f"other_rates at 0.5 {name}|{m}|{c}-{rc}", d["estimate"], own_length_random["all_answers"][f"{name}|{m}|{c}-{rc}"]["estimate"])
                res["0.5"]["all_answers"][f"{name}|{m}|{c}-{rc}"] = d
    dropped = saved_answers(st, models, own_length_random=False, drop=True)
    for rho in RATES:
        for cond in other_rates_NEW:
            for r in RA.stream(st.p(OUT, "compress", f"squad_{cond}_{rho}.jsonl")):
                retention[r["job_id"]] = r
        out = {"delta_s": {c: ret.get(f"squad|{c}|{rho}") for c in passage_only_C}}
        full = {}
        for drop, part in ((False, "all_answers"), (True, "without_length_stops")):
            cells = {}
            for m in models:
                src = dropped[m] if drop else base[m]
                a = {k: v for k, v in src.items() if k[2] == "U"}
                a.update(new_answers(st, OUT, f"other_rates_{rho}", m, drop))
                if not drop:
                    full[m] = a
                for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
                    it = {c: fn(qs, a, "A", c) for c in other_rates_C}
                    for c in other_rates_C:
                        cells[f"{name}|{m}|{c}"] = RB.cell(it[c], qmap, B, seed)
                    for c, rc in other_rates_CMP:
                        cells[f"{name}|{m}|{c}-{rc}"] = diff_cell(it[c], it[rc], qmap, B, seed)
            out[part] = cells
        texts = [(g, c) for g in ("S", "A") for c in other_rates_C]
        lv, raw = level_cells(qs, full, texts, lambda q, g, c: retention[f"squad:{q['ppos']}:{g}:{c}:{rho}"]["compressed"], qmap, B, seed)   # noqa: B023
        lv["f1_minus_random"] = {f"{m}|{g}|{c}-{rc}": diff_cell(raw[(m, "F1", g, c)], raw[(m, "F1", g, rc)], qmap, B, seed)
                                 for m in models for g in ("S", "A") for c, rc in other_rates_CMP}
        out["levels"] = lv
        out["keep_rate"] = {f"{c}|{g}": float(np.mean([v["achieved_keep_rate"] for k, v in retention.items() if k.split(":")[2:] == [g, c, str(rho)]
                                                       and v.get("achieved_keep_rate") is not None])) for c in other_rates_C for g in ("S", "A")}
        res["rates"][str(rho)] = out
    write_json(st.p(OUT, "results", "other_rates.json"), res)
    report_other_rates(st, cfg, res)


def word_choice_variants(c: str) -> dict:
    """name -> (SAE-side condition, AAVE-side condition)"""
    return {"normal": (c, c), "projected": (c, f"P-{c}"), "random": (word_choice_SAE_RANDOM[c], f"RP-{c}"),
            "rebuilt": (f"W-{c}", f"W-{c}"), "projected_rebuilt": (f"W-{c}", f"P-{c}")}


word_choice_PRIMARY = ("projected_rebuilt", "rebuilt")
word_choice_DIFFS = (word_choice_PRIMARY, ("projected", "normal"), ("projected", "random"))


def variant_map(a: dict, sc: str, ac: str) -> dict:
    """Answers with the SAE-side condition sc and the AAVE-side condition ac under one name, and U."""
    out = {k: v for k, v in a.items() if k[2] == "U"}
    out.update({(k[0], "S", "X"): v for k, v in a.items() if k[1:] == ("S", sc)})
    out.update({(k[0], "A", "X"): v for k, v in a.items() if k[1:] == ("A", ac)})
    return out


def step_analyze_word_choice(st, cfg, c: str) -> None:
    B, seed = bs(cfg)
    models = cfg["generate"]["main_models"]
    items = st.items()
    qmap = qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]
    passage_only = read_json(st.p("passage_only", "results", "passage_only.json"))["primary"]["cells"]
    res = {"status": "exploratory, added on 8 December 2026; outside every Holm family; an oracle (needs the SAE text)", "compressor": c,
           "primary": "-".join(word_choice_PRIMARY),
           "prepare": read_json(st.p(OUT, "results", f"prepare_word_choice_{c}.json")), "cells": {}, "differences": {}}
    answers = saved_answers(st, models)
    for m in models:
        answers[m].update(new_answers(st, OUT, f"word_choice_{c}", m))
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {v: fn(qs, variant_map(answers[m], *sa), "A", "X") for v, sa in word_choice_variants(c).items()}
            for v in it:
                res["cells"][f"{name}|{m}|{v}"] = RB.cell(it[v], qmap, B, seed)
            RA.check(f"word_choice normal {name}|{m}|{c}", res["cells"][f"{name}|{m}|normal"]["estimate"], passage_only[f"{name}|{m}|{c}"]["estimate"])
            for x, y in word_choice_DIFFS:
                res["differences"][f"{name}|{m}|{x}-{y}"] = diff_cell(it[x], it[y], qmap, B, seed)
    tx = {r["pos"]: r for r in read_jsonl(st.p(OUT, "compress", f"word_choice_{c}.jsonl"))}
    retention = load_retention(st, (c,), (0.5,))

    def text_of(q, g, cond):
        p = q["ppos"]
        if cond == c:
            return retention[f"squad:{p}:{g}:{c}:0.5"]["compressed"]
        return tx[p][{"P": "P", "RP": "RP", "W": f"W{g}"}[cond.split("-")[0]]]
    texts = [("S", c), ("S", f"W-{c}"), ("A", c), ("A", f"P-{c}"), ("A", f"RP-{c}"), ("A", f"W-{c}")]
    lv, raw = level_cells(qs, answers, texts, text_of, qmap, B, seed)
    lv["aave_side"] = {f"{m}|{k}|P-{other}": diff_cell(raw[(m, k, "A", f"P-{c}")], raw[(m, k, "A", y)], qmap, B, seed) for m in models
                       for k in ("EM", "F1", "flip") for other, y in (("normal", c), ("random", f"RP-{c}"), ("rebuilt", f"W-{c}"))}
    lv["gold_aave_side"] = {f"P-{other}": diff_cell(raw[("gold", "A", f"P-{c}")], raw[("gold", "A", y)], qmap, B, seed)
                            for other, y in (("normal", c), ("random", f"RP-{c}"), ("rebuilt", f"W-{c}"))}
    lv["gold_SAE_minus_AAVE"] = {"normal": diff_cell(raw[("gold", "S", c)], raw[("gold", "A", c)], qmap, B, seed),
                                 "projected": diff_cell(raw[("gold", "S", c)], raw[("gold", "A", f"P-{c}")], qmap, B, seed)}
    res["levels"] = lv
    write_json(st.p(OUT, "results", f"word_choice_{c}.json"), res)
    report_word_choice(st, cfg, res)


# ---------------------------------------------------------------- reports

VN = {"S": "SAE", "A": "AAVE"}


def f3(c) -> str:
    return "n/a" if not c or c.get("estimate") is None else f"{c['estimate']:.3f}"


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]


def save_report(st, cfg, name: str, title: str, lines: list) -> None:
    p = st.p(OUT, "report", name)
    p.parent.mkdir(parents=True, exist_ok=True)
    head = [f"# {title}", "", f"Config SHA-256: `{cfg.hash}`. Exploratory, added on 8 December 2026 after the main experiments; outside every Holm "
            "family. Paired cluster bootstrap (2,000 resamples, seed 86, clusters = paragraphs) unless stated. Estimates on the 0-1 scale.", ""]
    p.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print(f"[further-analyses] report -> {p}")


def report_cpu(st, cfg, res: dict) -> None:
    models = cfg["generate"]["main_models"]
    s = res["change_kinds"]["saved_all_questions"]
    star = lambda v: RB.fmt(v) + (" *" if (v.get("holm") or {}).get("reject") else "")   # noqa: E731
    L = ["## change_kinds: saved all-questions results (passage_only all_questions; * rejected by Holm within this secondary set)", "",
         f"H3 rule: {s['H3']}. H4 rule: {s['H4']}.", ""]
    L += table(["Measure", "Model", *passage_only_C], [[n, m] + [star((s["reference_R"] if c == "R" else s["cells"])[f"{n}|{m}|{c}"]) for c in passage_only_C]
                                            for n in ("phi", "gamma") for m in models])
    for sc in ("EM", "v1b"):
        for part in ("all_questions", "primary"):
            r = res["change_kinds"][sc][part]
            L += [f"## change_kinds: flips by kind, {part.replace('_', ' ')}, correct = {sc}", "",
                  "Shares of all questions answered in both varieties; the four kinds add up to the flip rate.", ""]
            L += table(["Model", "Condition", "Variety", *CATS], [[m, c, VN.get(g, "AAVE - SAE")] + [
                (RB.fmt(v[k][g]) if g == "A-S" else f3(v[k][g])) for k in CATS] for mc, v in r["cells"].items() for m, c in [mc.split("|")]
                for g in ("S", "A", "A-S")])
            L += ["AAVE minus SAE, compressor minus random deletion:", ""]
            L += table(["Model", "Comparison", *CATS], [mc.split("|") + [RB.fmt(v[k]) for k in CATS] for mc, v in r["minus_random"].items()])
    for name, r in res["content_pairs"].items():
        L += [f"## content_pairs: {name.replace('_', ' ')} ({r['pairs']} pairs, {r['questions']} primary-set questions)", "", "Delta_s: pairs resampled.", ""]
        L += table(["", *passage_only_C], [["Delta_s"] + [RB.fmt(r["delta_s"][c]) for c in passage_only_C],
                                 ["Delta_s minus R"] + [RB.fmt(r["delta_s_minus_R"].get(c)) for c in passage_only_C]])
        cm = [f"{c}-{rc}" for c, rc in CMP]
        L += table(["Measure", "Model", *passage_only_C, *own_length_random_C, *cm], [[n, m] + [RB.fmt(r[n][f"{m}|{c}"]) for c in passage_only_C + own_length_random_C]
                   + [RB.fmt(r[f"{n}_minus_random"][f"{m}|{x}"]) for x in cm] for n in ("phi", "gamma") for m in models])
    save_report(st, cfg, "robustness_change_kinds_content_pairs_report.md", "Robustness change_kinds (kinds of flips) and content_pairs (content-preserving pairs)", L)


def report_other_rates(st, cfg, res: dict) -> None:
    models, cm = cfg["generate"]["main_models"], [f"{c}-{rc}" for c, rc in other_rates_CMP]
    L = [f"Prepare: {res['prepare']}", "", "Random deletion matched to the compressor's own length at the same rate: RL1, RSC, and R for L2.", ""]
    for rho, part in (("0.75", "all_answers"), ("0.5", "all_answers"), ("0.33", "all_answers"), ("0.75", "without_length_stops"), ("0.33", "without_length_stops")):
        o = (res["0.5"] if rho == "0.5" else res["rates"][rho])[part]
        L += [f"## Keep rate {rho}, {part.replace('_', ' ')}" + (" (saved answers)" if rho == "0.5" else ""), ""]
        L += table(["Measure", "Model", *other_rates_C, *cm], [[n, m] + [RB.fmt(o[f"{n}|{m}|{x}"]) for x in [*other_rates_C, *cm]] for n in ("phi", "gamma") for m in models])
    for rho, o in res["rates"].items():
        lv = o["levels"]
        L += [f"## Keep rate {rho}: EM / F1 / flip rate on {lv['questions']} common questions", ""]
        L += table(["Model", "Variety", *other_rates_C], [[m, VN[g]] + [" / ".join(f3(lv["cells"][f"{m}|{g}|{c}"][k]) for k in ("EM", "F1", "flip")) for c in other_rates_C]
                                                for m in models for g in ("S", "A")])
        L += table(["Variety", "", *other_rates_C], [[VN[g], w] + [fn(g, c) for c in other_rates_C] for g in ("S", "A") for w, fn in
                   (("gold answer survives", lambda g, c: f3(lv["gold_survival"][f"{g}|{c}"])),   # noqa: B023
                    ("words kept", lambda g, c: f"{o['keep_rate'][f'{c}|{g}']:.3f}"))])           # noqa: B023
        L += ["F1, compressor minus matched random:", ""]
        L += table(["Model", "Variety", *cm], [[m, VN[g]] + [RB.fmt(lv["f1_minus_random"][f"{m}|{g}|{x}"]) for x in cm] for m in models for g in ("S", "A")])
    save_report(st, cfg, "robustness_other_rates_report.md", "Robustness other_rates: answers at keep rates 0.75 and 0.33", L)


def report_word_choice(st, cfg, res: dict) -> None:
    models, c = cfg["generate"]["main_models"], res["compressor"]
    vs, ds = list(word_choice_variants(c)), [f"{x}-{y}" for x, y in word_choice_DIFFS]
    L = [f"Prepare: {res['prepare']}", "", "SAE side / AAVE side of each variant: " + "; ".join(f"{k}: {a} / {b}" for k, (a, b) in word_choice_variants(c).items()) + ".", "",
         "## Primary comparison: projected_rebuilt minus rebuilt (the same text format on both sides)", ""]
    pk = "-".join(word_choice_PRIMARY)
    L += table(["Model", "flip difference (phi)", "gap change (gamma)"], [[m] + [RB.fmt(res["differences"][f"{n}|{m}|{pk}"]) for n in ("phi", "gamma")] for m in models])
    L += ["## All variants (secondary): flip difference (phi) and gap change (gamma)", ""]
    L += table(["Measure", "Model", *vs, *ds], [[n, m] + [RB.fmt(res["cells"][f"{n}|{m}|{v}"]) for v in vs] + [RB.fmt(res["differences"][f"{n}|{m}|{d}"]) for d in ds]
                                               for n in ("phi", "gamma") for m in models])
    lv = res["levels"]
    keys = list(lv["gold_survival"])
    L += [f"## EM / F1 / flip rate on {lv['questions']} common questions", ""]
    L += table(["Model", *keys], [[m] + [" / ".join(f3(lv["cells"][f"{m}|{k}"][x]) for x in ("EM", "F1", "flip")) for k in keys] for m in models])
    L += ["Gold answer survives:", ""] + table(keys, [[f3(lv["gold_survival"][k]) for k in keys]])
    L += ["AAVE side, projected minus another AAVE text:", ""]
    L += table(["Measure", "Model", "minus normal", "minus random", "minus rebuilt"], [[k, m] + [RB.fmt(lv["aave_side"][f"{m}|{k}|P-{o}"]) for o in ("normal", "random", "rebuilt")]
               for k in ("flip", "EM", "F1") for m in models] + [["gold survival", ""] + [RB.fmt(lv["gold_aave_side"][f"P-{o}"]) for o in ("normal", "random", "rebuilt")]])
    L += ["Gold-answer survival, SAE minus AAVE: " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in lv["gold_SAE_minus_AAVE"].items()) + ".", ""]
    save_report(st, cfg, f"robustness_word_choice_{c}_report.md", f"Robustness word_choice: the SAE choice of words projected onto the AAVE passage, {c} (oracle)", L)


def main() -> None:
    a = sys.argv[1:]
    if a[:1] == ["nshards"] and len(a) == 3 and a[1] in SETS:
        print(SHARDS[a[1].rsplit("_", 1)[0]][a[2]])
        return
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if a == ["cpu"]:
        step_cpu(st, cfg)
    elif a == ["speed"]:
        step_speed(st, cfg)
    elif a == ["prepare", "other_rates"]:
        step_prepare_other_rates(st, cfg)
    elif a[:2] == ["prepare", "word_choice"] and len(a) == 3 and a[2] in word_choice_C:
        step_prepare_word_choice(st, cfg, a[2])
    elif a[:1] == ["generate"] and len(a) == 4:
        step_generate(st, cfg, a[1], a[2], int(a[3]))
    elif a == ["analyze", "other_rates"]:
        step_analyze_other_rates(st, cfg)
    elif a[:2] == ["analyze", "word_choice"] and len(a) == 3 and a[2] in word_choice_C:
        step_analyze_word_choice(st, cfg, a[2])
    else:
        raise SystemExit("usage: further_analyses.py cpu | speed | prepare other_rates | prepare word_choice <SC|L2> | generate <set> <model> <nshards> | "
                         "nshards <set> <model> | analyze other_rates | analyze word_choice <SC|L2>")


if __name__ == "__main__":
    sys.exit(main())
