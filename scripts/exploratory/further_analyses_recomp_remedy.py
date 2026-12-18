"""Robustness analyses recomp to longllmlingua_broken: a trained sentence compressor, a practical
remedy for Selective Context, and a check of the LongLLMLingua outputs. Outside every Holm family; keep rate 0.5.

  longllmlingua_broken  (saved outputs, CPU) LongLLMLingua (LL) against random deletion of its own length (RLL), both varieties (longllmlingua_aae's
      texts): broken words as in broken_word_check, what happens to the gold answer's own words, and gold-answer survival (must equal
      longllmlingua_aae.json).
  recomp  RECOMP's extractive compressor (Xu et al., 2024; RECOMP below) on the primary set. Every sentence is scored against
      the question in the same variety as their run_extractive_compressor.py does (mean-pooled embeddings, dot product);
      the top-scored sentences are kept, in original order, for the number of sentences whose words come closest to half
      the passage (at least one; a tie takes fewer). One sentence splitter for both varieties (NLTK Punkt, English).
      Controls, per question and variety: RW, random deletion of exactly as many words (R's rule, seeded by question);
      RS, random whole sentences (the prefix of one seeded random order whose words come closest to RECOMP's). Marker
      survival, flip difference, gap change, gold-answer survival, and RECOMP (RE) minus each control.
  remedy  Practical remedy for SC: no original SAE text is used. qwen14b rewrites every passage, of both varieties, into SAE
      (REWRITE_PROMPT, greedy); SC chooses words on the rewrite; the words kept whole are projected onto the original
      text with word_choice's rule. Equal length: per text, the remedy's words and the words normal SC kept whole are cut to the
      smaller number by dropping words at random (seeded), and both are written out by the same word deletion:
        QE remedy, WE normal SC (rebuilt); SRW: SC's output on the rewrite itself.
      Primary comparison: QE minus WE, flip difference and gap change. Beside it: the oracle (word_choice, saved), SRW, normal SC,
      gold-answer survival in the rewrite, and how close the rewrites are to the original SAE. qwen14b may have memorised
      SQuAD, so a rewrite can recover SAE wording it was never given. Repeated on the 662 ReDial math and logic pairs,
      per problem segment, with redial's template handling. Cost: one extra model call per text.

Writes only under runs/further_analyses/. Run through run_main.sh (check-recomp, check-remedy, check-longllmlingua_broken).
"""
import json
import os
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_output_checks as RA  # noqa: E402
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.config import Config, load, model_path, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.score import answer_survives  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

OUT = RC.OUT
RECOMP = {"repo": "fangyuan/nq_extractive_compressor", "revision": "46f98c1f57fa919c72d86ced16e3ece3403f9e9e"}
G_IDX = {"S": 0, "A": 1}
recomp_C = ("RE", "RW", "RS")
recomp_CMP = (("RE", "RW"), ("RE", "RS"))
remedy_C = ("QE", "WE", "SRW")
remedy_CMP = (("QE", "WE"), ("QE", "SC"), ("SRW", "SC"))
REWRITER = "qwen14b"
REWRITE_MAX_TOKENS = 1536
REWRITE_PROMPT = (
    "Rewrite the text below in Standard American English. Change only dialect features (grammar, word forms and spelling). "
    "Keep all facts, names, numbers and quotations exactly as they are, and keep the sentences and lines in the same order. "
    "If a sentence is already in Standard American English, copy it unchanged. Do not answer any question in the text, and do "
    "not add, remove or explain anything. Reply with the rewritten text only.\n\n"
    "Text: {TEXT}"
)
WORDS_KEPT = ("remedy", "normal SC, whole", "both after the cut")     # JSON files sort their keys, so columns are read by name
SETS = ("recomp", "remedy", "remedy_rd")


# ---------------------------------------------------------------- shared

def primary(st, items) -> list[dict]:
    return [items["questions"][i] for i in read_json(st.p("passage_only", "sets.json"))["primary"]]


def cells(qs, ans: dict, conds, cmps, qmap, B, seed) -> dict:
    """phi and gamma per model and condition, and differences between conditions."""
    out = {}
    for m, a in ans.items():
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, "A", c) for c in {*conds, *(x for p in cmps for x in p)}}
            for c in conds:
                out[f"{name}|{m}|{c}"] = RB.cell(it[c], qmap, B, seed)
            for x, y in cmps:
                out[f"{name}|{m}|{x}-{y}"] = RC.diff_cell(it[x], it[y], qmap, B, seed)
    return out


def pg_table(c: dict, models, cols) -> list:
    return RC.table(["Measure", "Model", *cols], [[k, m] + [RB.fmt(c[f"{k}|{m}|{x}"]) for x in cols] for k in ("phi", "gamma") for m in models])


def side_table(lv, raw_diff, models, cmps) -> list:
    return RC.table(["Model", "Variety", "Measure", *(f"{x}-{y}" for x, y in cmps)],
                    [[m, RC.VN[g], k] + [RB.fmt(raw_diff[f"{m}|{g}|{k}|{x}-{y}"]) for x, y in cmps] for m in models for g in ("S", "A") for k in ("EM", "F1", "flip")])


def side_diffs(raw, models, cmps, qmap, B, seed) -> dict:
    return {f"{m}|{g}|{k}|{x}-{y}": RC.diff_cell(raw[(m, k, g, x)], raw[(m, k, g, y)], qmap, B, seed)
            for m in models for g in ("S", "A") for k in ("EM", "F1", "flip") for x, y in cmps}


def level_table(lv, models, cols) -> list:
    return RC.table(["Model", *(f"{RC.VN[g]} {c}" for g, c in cols)],
                    [[m] + [" / ".join(RC.f3(lv["cells"][f"{m}|{g}|{c}"][k]) for k in ("EM", "F1", "flip")) for g, c in cols] for m in models])


def append_rows(path, rows_iter) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as h:
        for r in rows_iter:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
            h.flush()
            n += 1
    return n


# ---------------------------------------------------------------- longllmlingua_broken

def answer_words(text: str, golds, out: str) -> dict | None:
    """What happened to the words of the gold answer (the first gold that occurs in the text): shares kept whole, broken
    and deleted, and whether the answer is lost although none of its words was deleted."""
    hit = next(((text.find(g), g) for g in golds if g and text.find(g) >= 0), None)
    if hit is None:
        return None
    lo, hi = hit[0], hit[0] + len(hit[1])
    toks = sv.tokens(text)
    idx = [i for i, t in enumerate(toks) if t.start < hi and t.end > lo]
    if not idx:
        return None
    s = sv.word_survival(toks, sv.tokens(out))
    k = [s[i] for i in idx]
    r = {f"answer_words_{x}": k.count(x) / len(k) for x in (sv.KEPT, sv.PARTIAL, sv.DELETED)}
    r["lost_without_a_deleted_word"] = float(sv.DELETED not in k and not answer_survives(golds, out))
    return r


def step_longllmlingua_broken(st, cfg) -> None:
    import further_analyses_redial_longllmlingua as R5
    from dialect_compression.gen import passage_text

    B, seed = RC.bs(cfg)
    items, rendered = st.items(), st.rendered()
    qmap = RC.qmap_of(items)
    text = {k: v["compressed"] for k, v in R5.question_aware_ll(st).items()}
    for c in R5.longllmlingua_aae_C:
        text.update({r["job_id"]: r["compressed"] for r in RA.stream(st.p(OUT, "compress", f"longllmlingua_aae_{c}.jsonl"))})
    qs = [q for q in primary(st, items) if R5.ll_key(q["pos"], "A", "LL") in text]
    raw: dict = {}
    for q in qs:
        for g in ("S", "A"):
            src = passage_text(items, rendered, q["ppos"], g)
            for c in R5.longllmlingua_aae_C:
                out = text[R5.ll_key(q["pos"], g, c)]
                vals = {**(RA.broken_words(src, out) or {}), **(answer_words(src, q["answers"], out) or {}),
                        "gold_survives": float(answer_survives(q["answers"], out))}
                for k, v in vals.items():
                    if v is not None:
                        raw.setdefault((k, g, c), {})[q["pos"]] = v
    keys = list(dict.fromkeys(k for k, _, _ in raw))
    res = {"status": "exploratory check of longllmlingua_aae, added on 8 December 2026", "questions": len(qs), "cells": {}, "LL-RLL": {}, "SAE-AAVE": {}}
    for k in keys:
        for g in ("S", "A"):
            for c in R5.longllmlingua_aae_C:
                res["cells"][f"{k}|{g}|{c}"] = RB.cell(raw[(k, g, c)], qmap, B, seed)
            res["LL-RLL"][f"{k}|{g}"] = RC.diff_cell(raw[(k, g, "LL")], raw[(k, g, "RLL")], qmap, B, seed)
        res["SAE-AAVE"][k] = RC.diff_cell(raw[(k, "S", "LL")], raw[(k, "A", "LL")], qmap, B, seed)
    want = read_json(st.p(OUT, "results", "longllmlingua_aae.json"))["levels"]["gold_survival"]
    for g in ("S", "A"):
        for c in R5.longllmlingua_aae_C:
            RA.check(f"longllmlingua_broken gold survival {g}|{c}", res["cells"][f"gold_survives|{g}|{c}"]["estimate"], want[f"{g}|{c}"]["estimate"])
    res["L1_for_reference"] = {k: v for k, v in read_json(st.p("saved_output_checks", "results", "saved_output_checks.json"))["broken_word_check"]["cells"].items() if k.startswith("L1|")}
    write_json(st.p(OUT, "results", "longllmlingua_broken.json"), res)
    cols = [(g, c) for g in ("S", "A") for c in R5.longllmlingua_aae_C]
    L = [f"{len(qs)} questions. output_unmatched: share of output words that match no original word (broken or joined words).", ""]
    L += RC.table(["", *(f"{RC.VN[g]} {c}" for g, c in cols), "SAE LL-RLL", "AAVE LL-RLL", "LL, SAE-AAVE"],
                  [[k] + [RC.f3(res["cells"][f"{k}|{g}|{c}"]) for g, c in cols] + [RB.fmt(res["LL-RLL"][f"{k}|{g}"]) for g in ("S", "A")]
                   + [RB.fmt(res["SAE-AAVE"][k])] for k in keys])
    L += ["LLMLingua for reference (broken_word_check): " + "; ".join(f"{k} " + ", ".join(f"{x} {RC.f3(v)}" for x, v in c.items()) for k, c in res["L1_for_reference"].items()), ""]
    RC.save_report(st, cfg, "robustness_longllmlingua_broken_report.md", "Robustness longllmlingua_broken: what LongLLMLingua does to words and answers", L)


# ---------------------------------------------------------------- recomp

OK_LICENCES = {"mit", "apache-2.0", "bsd-3-clause", "cc-by-4.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0"}


def licence_verdict(licence) -> str:
    """Stops on a stated licence that is not known to allow research use."""
    if not licence:
        return "no licence stated (nothing forbids research use)"
    if str(licence).lower() not in OK_LICENCES:
        raise SystemExit(f"recomp: {RECOMP['repo']} states the licence {licence!r}; check that it allows research use before running")
    return f"{licence}: research use allowed"


def step_recomp_download(st, cfg) -> None:
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(RECOMP["repo"], revision=RECOMP["revision"])
    cd = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    card = cd.to_dict() if hasattr(cd, "to_dict") else dict(cd or {})
    v = licence_verdict(card.get("license") or next((t.split(":", 1)[1] for t in info.tags or [] if t.startswith("license:")), None))
    path = snapshot_download(RECOMP["repo"], revision=RECOMP["revision"])
    write_json(st.p(OUT, "results", "recomp_licence.json"), {**RECOMP, "verdict": v, "tags": info.tags})
    print(f"[further-analyses] recomp: {RECOMP['repo']} at {RECOMP['revision']} -> {path}; licence: {v}")


def punkt():
    from nltk.tokenize.punkt import PunktTokenizer   # env-compress; NLTK_DATA/punkt_tab

    t = PunktTokenizer("english")
    return lambda text: [(int(a), int(b)) for a, b in t.span_tokenize(text)]


def step_recomp_jobs(st, cfg, splitter=None) -> None:
    from dialect_compression.gen import passage_text, question_text

    split = splitter or punkt()
    items, rendered = st.items(), st.rendered()
    sents, jobs = {}, []
    for q in primary(st, items):
        pt = {g: passage_text(items, rendered, q["ppos"], g) for g in ("S", "A")}
        qt = {g: question_text(items, rendered, q["pos"], g) for g in ("S", "A")}
        if None in pt.values() or None in qt.values():
            continue
        for g in ("S", "A"):
            key = f"{q['ppos']}:{g}"
            if key not in sents:
                sents[key] = [pt[g][a:b] for a, b in split(pt[g])]
                if len(sv.tokens(" ".join(sents[key]))) != len(sv.tokens(pt[g])):
                    raise SystemExit(f"recomp: the sentences of passage {key} do not hold all its words")
            jobs.append({"qpos": q["pos"], "ppos": q["ppos"], "rendering": g, "question": qt[g]})
    write_json(st.p(OUT, "compress", "recomp_sentences.json"), sents)
    write_jsonl(st.p(OUT, "compress", "recomp_jobs.jsonl"), jobs)
    n = {g: float(np.mean([len(v) for k, v in sents.items() if k.endswith(g)])) for g in ("S", "A")}
    print(f"[further-analyses] recomp: {len(jobs)} question-passage pairs; sentences per passage {n}; passages with one sentence "
          f"{sum(len(v) == 1 for v in sents.values())} of {len(sents)}")


def step_recomp_score(st, cfg) -> None:
    """RECOMP's run_extractive_compressor.py, get_contriever_scores: question and sentences in one batch, mean pooling over
    the attention mask, dot product."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = model_path(RECOMP["repo"], RECOMP["revision"])
    tok, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).to("cuda").eval()
    sents = read_json(st.p(OUT, "compress", "recomp_sentences.json"))
    f = st.p(OUT, "compress", "recomp_scores.jsonl")
    done = {(r["qpos"], r["rendering"]) for r in read_jsonl(f)} if f.exists() else set()

    def rows():
        for j in read_jsonl(st.p(OUT, "compress", "recomp_jobs.jsonl")):
            if (j["qpos"], j["rendering"]) in done:
                continue
            x = tok([j["question"]] + sents[f"{j['ppos']}:{j['rendering']}"], padding=True, truncation=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h, mask = model(**x)[0], x["attention_mask"]
            e = h.masked_fill(~mask[..., None].bool(), 0.0).sum(dim=1) / mask.sum(dim=1)[..., None]
            yield {"qpos": j["qpos"], "rendering": j["rendering"], "scores": (e[1:] @ e[0]).float().cpu().tolist()}
    print(f"[further-analyses] recomp: {append_rows(f, rows())} pairs scored, {len(done)} already done")


def closest_prefix(order, n_words, target: float) -> list[int]:
    """The prefix of `order` (at least one sentence) whose word count is closest to target; a tie takes the shorter."""
    best, total = None, 0
    for k, i in enumerate(order, 1):
        total += n_words[i]
        d = abs(total - target)
        if best is None or d < best[0]:
            best = (d, k)
    return sorted(order[:best[1]])


def recomp_select(scores, n_words) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return closest_prefix(order, n_words, 0.5 * sum(n_words))


def step_recomp_prepare(st, cfg) -> None:
    from dialect_compression.compress import random_delete
    from dialect_compression.gen import passage_text, question_text
    from dialect_compression.generate import squad_prompt

    RC.once(st, "prompts_recomp.jsonl")
    items, rendered = st.items(), st.rendered()
    sents = read_json(st.p(OUT, "compress", "recomp_sentences.json"))
    jobs = read_jsonl(st.p(OUT, "compress", "recomp_jobs.jsonl"))
    sc = {(r["qpos"], r["rendering"]): r["scores"] for r in read_jsonl(st.p(OUT, "compress", "recomp_scores.jsonl"))}
    off = cfg["render"]["k_offsets"]["squad_question"]
    rows, pr, kr, d_rs, whole = [], [], {f"{c}|{g}": [] for c in recomp_C for g in G_IDX}, [], 0
    for j in jobs:
        q, g = j["qpos"], j["rendering"]
        ss = sents[f"{j['ppos']}:{g}"]
        if len(sc.get((q, g), [])) != len(ss):
            raise SystemExit(f"recomp: no score for every sentence of question {q} {g}; re-run the scoring task")
        nw = [len(sv.tokens(s)) for s in ss]
        pick = recomp_select(sc[(q, g)], nw)
        whole += len(pick) == len(ss)
        src = passage_text(items, rendered, j["ppos"], g)
        k = sum(nw[i] for i in pick)
        rs = closest_prefix(np.random.default_rng([86, 7, q, G_IDX[g]]).permutation(len(ss)).tolist(), nw, k)
        t = {"RE": " ".join(ss[i] for i in pick), "RW": random_delete(src, k, off + q, g), "RS": " ".join(ss[i] for i in rs)}
        if len(sv.tokens(t["RE"])) != k or len(sv.tokens(t["RW"])) != k:
            raise SystemExit(f"recomp: question {q} {g} does not keep the matched number of words")
        d_rs.append(sum(nw[i] for i in rs) - k)
        rows.append({"qpos": q, "rendering": g, **t})
        for c in recomp_C:
            kr[f"{c}|{g}"].append(len(sv.tokens(t[c])) / sum(nw))
            pr.append({"pid": f"recomp:{q}:{g}:{c}", "qpos": q, "ppos": j["ppos"], "rendering": g, "condition": c,
                       "prompt": squad_prompt(t[c], question_text(items, rendered, q, g))})
    write_jsonl(st.p(OUT, "compress", "recomp_texts.jsonl"), rows)
    write_jsonl(st.p(OUT, "prompts_recomp.jsonl"), pr)
    info = {"questions": len(jobs) // 2, "prompts_per_model": len(pr), "words_kept": {k: float(np.mean(v)) for k, v in kr.items()},
            "whole_passage_kept": whole / len(jobs), "RS_minus_RE_words": {"mean": float(np.mean(d_rs)), "mean_abs": float(np.mean(np.abs(d_rs)))}}
    write_json(st.p(OUT, "results", "prepare_recomp.json"), info)
    print(f"[further-analyses] recomp: {info}")


def step_recomp_analyze(st, cfg) -> None:
    from dialect_compression.gen import passage_text

    B, seed = RC.bs(cfg)
    models, items, rendered = cfg["generate"]["main_models"], st.items(), st.rendered()
    qmap, qs = RC.qmap_of(items), primary(st, items)
    res = {"status": "exploratory, added on 8 December 2026", "model": RECOMP, "prepare": read_json(st.p(OUT, "results", "prepare_recomp.json"))}
    full = None
    for drop, part in ((False, "all_answers"), (True, "without_length_stops")):
        passage_only = RC.saved_answers(st, models, own_length_random=False, drop=drop)
        ans = {m: {**{k: v for k, v in passage_only[m].items() if k[2] == "U"}, **RC.new_answers(st, OUT, "recomp", m, drop)} for m in models}
        res[part] = cells(qs, ans, recomp_C, recomp_CMP, qmap, B, seed)
        full = full or ans
    text = {(r["qpos"], r["rendering"]): r for r in read_jsonl(st.p(OUT, "compress", "recomp_texts.jsonl"))}
    cols = [(g, c) for g in ("S", "A") for c in recomp_C]
    lv, raw = RC.level_cells(qs, full, cols, lambda q, g, c: text[(q["pos"], g)][c], qmap, B, seed)
    gap = {c: {k: raw[("gold", "S", c)][k] - raw[("gold", "A", c)][k] for k in raw[("gold", "S", c)]} for c in recomp_C}
    lv["gold_SAE_minus_AAVE"] = {**{c: RB.cell(gap[c], qmap, B, seed) for c in recomp_C}, **{f"{x}-{y}": RC.diff_cell(gap[x], gap[y], qmap, B, seed) for x, y in recomp_CMP}}
    res["levels"], res["sides"] = lv, side_diffs(raw, models, recomp_CMP, qmap, B, seed)
    ds = {c: {} for c in recomp_C}
    for q in qs:
        if (q["pos"], "A") not in text:
            continue
        pair = [passage_text(items, rendered, q["ppos"], g) for g in ("S", "A")]
        for c in recomp_C:
            v = M.delta_s_text(*pair, text[(q["pos"], "S")][c], text[(q["pos"], "A")][c])
            if v is not None:
                ds[c][q["pos"]] = v
    res["delta_s"] = {**{c: RB.cell(ds[c], qmap, B, seed) for c in recomp_C}, **{f"{x}-{y}": RC.diff_cell(ds[x], ds[y], qmap, B, seed) for x, y in recomp_CMP}}
    write_json(st.p(OUT, "results", "recomp.json"), res)
    xs = [*recomp_C, *(f"{x}-{y}" for x, y in recomp_CMP)]
    L = [f"Model: {RECOMP}. Prepare: {res['prepare']}", "", "RE: RECOMP; RW: random words of exactly its length; RS: random whole sentences closest to its length.", "",
         "Marker survival (Delta_s, per question): " + "; ".join(f"{x} {RB.fmt(res['delta_s'][x])}" for x in xs), ""]
    for part in ("all_answers", "without_length_stops"):
        L += [f"## Flip difference (phi) and gap change (gamma), {part.replace('_', ' ')}", ""] + pg_table(res[part], models, xs)
    L += [f"## EM / F1 / flip rate on {lv['questions']} common questions", ""] + level_table(lv, models, cols)
    L += ["RECOMP minus each control:", ""] + side_table(lv, res["sides"], models, recomp_CMP)
    L += ["Gold-answer survival: " + "; ".join(f"{RC.VN[g]} {c} {RC.f3(lv['gold_survival'][f'{g}|{c}'])}" for g, c in cols), "",
          "Gold-answer survival, SAE minus AAVE: " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in lv["gold_SAE_minus_AAVE"].items()), ""]
    RC.save_report(st, cfg, "robustness_recomp_report.md", "Robustness recomp: RECOMP's extractive compressor", L)


# ---------------------------------------------------------------- remedy

def cut(kept: set, n: int, seed: list[int]) -> set:
    """n of the kept words, the surplus dropped at random (seeded)."""
    k = sorted(kept)
    if len(k) < n:
        raise SystemExit(f"cannot cut {len(k)} kept words to {n}")
    return set(k) if len(k) == n else set(np.random.default_rng(seed).choice(k, size=n, replace=False).tolist())


def equal_pair(text: str, a: set, b: set, seed: list[int]) -> tuple[str, str, int]:
    """Two choices of words of `text` cut to the smaller count and written out by the same word deletion."""
    n = min(len(a), len(b))
    ta, tb = (RC.delete_words(text, cut(x, n, [*seed, i])) for i, x in enumerate((a, b)))
    if len(sv.tokens(ta)) != n or len(sv.tokens(tb)) != n:
        raise SystemExit(f"equal length failed for seed {seed}")
    return ta, tb, n


def remedy_units(st, cfg) -> list[dict]:
    """Every text qwen14b rewrites: both sides of every usable SQuAD pair; both forms of the ReDial math and logic problem segments."""
    from dialect_compression import redial
    from dialect_compression.study import pair_texts

    out = []
    for pos, sae, dia in pair_texts(st.items(), st.rendered(), "squad"):
        out += [{"rid": f"squad:{pos}:{g}", "corpus": "squad", "pos": pos, "rendering": g, "segment": 0, "text": t} for g, t in (("S", sae), ("A", dia))]
    for p in redial.items(st):
        if p["task"] in cfg["redial"]["accuracy_tasks"]:
            out += [{"rid": f"redial:{p['pos']}:{g}:{i}", "corpus": "redial", "pos": p["pos"], "rendering": g, "segment": i, "text": t}
                    for g in redial.FORMS for i, t in enumerate(redial.problem_segments(p, g))]
    return out


def step_remedy_jobs(st, cfg) -> None:
    RC.once(st, "prompts_remedy_rw.jsonl")
    pr = [{"pid": u["rid"], "prompt": REWRITE_PROMPT.replace("{TEXT}", u["text"])} for u in remedy_units(st, cfg)]
    write_jsonl(st.p(OUT, "prompts_remedy_rw.jsonl"), pr)
    n = sum(p["pid"].startswith("squad") for p in pr)
    print(f"[further-analyses] remedy: {len(pr)} texts for {REWRITER} to rewrite ({n} SQuAD passages, {len(pr) - n} ReDial segments)")


def step_remedy_rewrite(st, cfg) -> None:
    from dialect_compression.generate import run

    c = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": REWRITE_MAX_TOKENS}})
    rows = run(read_jsonl(st.p(OUT, "prompts_remedy_rw.jsonl")), REWRITER, c, out_path=st.p(OUT, "gen", "remedy_rw", REWRITER, "shard_000.jsonl"))
    print(f"[further-analyses] remedy: {len(rows) - 1} rewrites")


def step_remedy_collect(st, cfg) -> None:
    """The rewrites, and SC's jobs on them. A rewrite that hit the token limit or has no words is replaced by the original
    text (counted), so that every text still has a remedy."""
    got = {r["pid"]: r for r in RB._rows(st, OUT, "gen", "remedy_rw", REWRITER)}
    units = remedy_units(st, cfg)
    miss = [u["rid"] for u in units if u["rid"] not in got]
    if miss:
        raise SystemExit(f"remedy: {len(miss)} rewrites missing, e.g. {miss[:3]}; re-run the rewrite task")
    rows, jobs, bad, same = [], [], {}, {}
    for u in units:
        r = got[u["rid"]]
        t = r["output"].strip()
        ok = not r["length_stop"] and bool(sv.tokens(t))
        key = f"{u['corpus']}|{u['rendering']}"
        bad[key] = bad.get(key, 0) + (not ok)
        same[key] = same.get(key, 0) + (ok and t == u["text"].strip())
        t = t if ok else u["text"]
        rows.append({**u, "rewrite": t, "rewritten": ok})
        jobs.append({"job_id": u["rid"], "corpus": u["corpus"], "pos": u["pos"], "rendering": u["rendering"], "compressor": "SC", "rho": 0.5, "text": t})
    write_jsonl(st.p(OUT, "compress", "remedy_rewrites.jsonl"), rows)
    write_jsonl(st.p(OUT, "compress", "remedy_jobs_SC.jsonl"), jobs)
    write_json(st.p(OUT, "results", "remedy_rewrites.json"), {"texts": len(rows), "replaced_by_original": bad, "unchanged": same})
    print(f"[further-analyses] remedy: {len(rows)} rewrites; replaced by the original text {bad}; copied unchanged {same}")


def step_remedy_sc(st, cfg) -> None:
    from dialect_compression.compress import run_jobs

    rows = run_jobs(read_jsonl(st.p(OUT, "compress", "remedy_jobs_SC.jsonl")), "SC", cfg)
    write_jsonl(st.p(OUT, "compress", "remedy_SC.jsonl"), rows)
    print(f"[further-analyses] remedy: SC on {len(rows)} rewrites; excluded {sum(r.get('compressed') is None for r in rows)}")


def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, [t.norm for t in sv.tokens(a)], [t.norm for t in sv.tokens(b)], autojunk=False).ratio()


def closeness(sae: str, dia: str, rw_s: str, rw_a: str) -> dict:
    """Word similarity (0 to 1) to the original SAE, and the share of the SAE words that the rendering changed which the
    rewrite of the AAVE text has again, word for word."""
    st_, dt_ = sv.tokens(sae), sv.tokens(dia)
    ch = [i for o in sv.diff_ops(st_, dt_) if o.tag in ("replace", "delete") for i in range(o.i1, o.i2)]
    s = sv.word_survival(st_, sv.tokens(rw_a))
    num = lambda t: [x.norm for x in sv.tokens(t) if x.norm[0].isdigit()]   # noqa: E731
    na, nr = num(dia), num(rw_a)
    out = {"AAVE to SAE": ratio(sae, dia), "rewrite of AAVE to SAE": ratio(sae, rw_a), "rewrite of SAE to SAE": ratio(sae, rw_s),
           "rewrite of AAVE identical to SAE": float([t.norm for t in st_] == [t.norm for t in sv.tokens(rw_a)]),
           "words, rewrite of AAVE / AAVE": len(sv.tokens(rw_a)) / len(dt_)}
    if ch:
        out["changed SAE words restored"] = sum(s[i] == sv.KEPT for i in ch) / len(ch)
    if na:
        out["numbers kept in the rewrite of AAVE"] = sum(min(na.count(x), nr.count(x)) for x in set(na)) / len(na)
    return out


def step_remedy_prepare(st, cfg) -> None:
    from dialect_compression import redial

    for w in ("remedy", "remedy_rd"):
        RC.once(st, f"prompts_{w}.jsonl")
    items, rendered = st.items(), st.rendered()
    rw = {r["rid"]: r for r in read_jsonl(st.p(OUT, "compress", "remedy_rewrites.jsonl"))}
    sc = {r["job_id"]: r.get("compressed") for r in read_jsonl(st.p(OUT, "compress", "remedy_SC.jsonl"))}
    miss = [k for k in rw if k not in sc]
    if miss:
        raise SystemExit(f"remedy: SC is missing for {len(miss)} rewrites, e.g. {miss[:3]}")
    retention = {k: v["compressed"] for k, v in RC.load_retention(st, ("SC",), (0.5,)).items()}
    redial_c = {r["job_id"]: r.get("compressed") for r in read_jsonl(st.p("redial", "compress", "SC.jsonl"))}
    texts, words = {}, {}
    for rid, r in rw.items():
        normal = retention.get(f"squad:{r['pos']}:{r['rendering']}:SC:0.5") if r["corpus"] == "squad" else redial_c.get(redial.job_key(r["pos"], r["rendering"], "SC", 0.5, r["segment"]))
        if sc[rid] is None or normal is None:
            continue
        kq, _ = RC.project(r["rewrite"], r["text"], RC.kept_words(r["rewrite"], sc[rid]))
        kw = RC.kept_words(r["text"], normal)
        seed = [86, 8, int(r["corpus"] == "redial"), r["pos"], G_IDX[r["rendering"]], r["segment"]]
        qe, we, n = equal_pair(r["text"], kq, kw, seed)
        texts[rid] = {"rid": rid, "QE": qe, "WE": we, "SRW": sc[rid]}
        w = words.setdefault(f"{r['corpus']}|{r['rendering']}", [])
        tot = max(1, len(sv.tokens(r["text"])))
        w.append((len(kq) / tot, len(kw) / tot, n / tot))
    write_jsonl(st.p(OUT, "compress", "remedy_texts.jsonl"), list(texts.values()))
    have = {p["pos"] for p in items["passages"] if all(f"squad:{p['pos']}:{g}" in texts for g in G_IDX)}
    tx = [(g, c, lambda p, g=g, c=c: texts[f"squad:{p}:{g}"][c] if p in have else None) for g in G_IDX for c in remedy_C]
    pr = RC.prompt_rows("remedy", items, rendered, read_json(st.p("passage_only", "sets.json"))["primary"], tx)
    write_jsonl(st.p(OUT, "prompts_remedy.jsonl"), pr)
    rd = []
    for p in redial.items(st):
        if p["task"] not in cfg["redial"]["accuracy_tasks"]:
            continue
        for g in redial.FORMS:
            for c in ("QE", "WE"):
                comp = {redial.job_key(p["pos"], g, c, 0.5, i): {"compressed": (texts.get(f"redial:{p['pos']}:{g}:{i}") or {}).get(c)}
                        for i in range(len(redial.problem_segments(p, g)))}
                q = redial.compressed_question(p, g, c, 0.5, comp)
                if q is not None:
                    rd.append({"pid": f"remedy_redial:{p['pos']}:{g}:{c}", "pos": p["pos"], "task": p["task"], "rendering": g, "condition": c, "prompt": redial.prompt(q, cfg)})
    write_jsonl(st.p(OUT, "prompts_remedy_rd.jsonl"), rd)
    close: dict = {}
    for p in items["passages"]:
        a, s = rw.get(f"squad:{p['pos']}:A"), rw.get(f"squad:{p['pos']}:S")
        if a and s:
            for k, v in closeness(p["context"], a["text"], s["rewrite"], a["rewrite"]).items():
                close.setdefault(k, []).append(v)
    info = {"passages": len(have), "prompts_per_model": {"remedy": len(pr), "remedy_rd": len(rd)}, "rewrites": read_json(st.p(OUT, "results", "remedy_rewrites.json")),
            "words_kept": {k: dict(zip(WORDS_KEPT, np.mean(v, axis=0).tolist())) for k, v in words.items()},
            "closeness": {k: {"mean": float(np.mean(v)), "passages": len(v)} for k, v in close.items()}}
    write_json(st.p(OUT, "results", "prepare_remedy.json"), info)
    print(f"[further-analyses] remedy: {json.dumps(info)}")


def redial_cells(ps, scored: dict, conds, cmps, B, seed) -> dict:
    out = {"pairs": len(ps), "phi": {}, "gamma": {}, "accuracy": {}, "accuracy_diff": {}}
    for m, sc in scored.items():
        it = {"phi": {}, "gamma": {}}
        for c in ("U", *conds):
            for g in ("S", "A"):
                out["accuracy"][f"{m}|{g}|{c}"] = RB.text_cell({p["pos"]: sc[(p["pos"], g, c)]["correct"] for p in ps if (p["pos"], g, c) in sc}, B, seed)
        for c in conds:
            ph, ga = {}, {}
            for p in ps:
                k = {(g, x): (p["pos"], g, x) for g in ("S", "A") for x in ("U", c)}
                if any(v not in sc for v in k.values()):
                    continue
                s = {x: sc[v] for x, v in k.items()}
                fl = {g: float(s[(g, c)]["answer"] != s[(g, "U")]["answer"]) for g in ("S", "A")}
                ph[p["pos"]] = fl["A"] - fl["S"]
                ga[p["pos"]] = (s[("S", c)]["correct"] - s[("A", c)]["correct"]) - (s[("S", "U")]["correct"] - s[("A", "U")]["correct"])
            it["phi"][c], it["gamma"][c] = ph, ga
            out["phi"][f"{m}|{c}"], out["gamma"][f"{m}|{c}"] = RB.text_cell(ph, B, seed), RB.text_cell(ga, B, seed)
        for x, y in cmps:
            for k in ("phi", "gamma"):
                out[k][f"{m}|{x}-{y}"] = RB.text_cell({i: it[k][x][i] - it[k][y][i] for i in set(it[k][x]) & set(it[k][y])}, B, seed)
            for g in ("S", "A"):
                out["accuracy_diff"][f"{m}|{g}|{x}-{y}"] = RB.text_cell({p["pos"]: sc[(p["pos"], g, x)]["correct"] - sc[(p["pos"], g, y)]["correct"] for p in ps
                                                                         if (p["pos"], g, x) in sc and (p["pos"], g, y) in sc}, B, seed)
    return out


def step_remedy_analyze(st, cfg) -> None:
    from dialect_compression import redial

    B, seed = RC.bs(cfg)
    models, items = cfg["generate"]["main_models"], st.items()
    qmap, qs = RC.qmap_of(items), primary(st, items)
    passage_only_r = read_json(st.p("passage_only", "results", "passage_only.json"))["primary"]["cells"]
    oracle = read_json(st.p(OUT, "results", "word_choice_SC.json"))["differences"]
    res = {"status": "exploratory, added on 8 December 2026", "primary": "QE-WE", "prompt": REWRITE_PROMPT, "rewriter": REWRITER,
           "prepare": read_json(st.p(OUT, "results", "prepare_remedy.json")),
           "oracle": {f"{k}|{m}": oracle[f"{k}|{m}|projected_rebuilt-rebuilt"] for k in ("phi", "gamma") for m in models}}
    ans = RC.saved_answers(st, models, own_length_random=False)
    for m in models:
        ans[m] = {**{k: v for k, v in ans[m].items() if k[2] in ("U", "SC")}, **RC.new_answers(st, OUT, "remedy", m)}
    res["squad"] = cells(qs, ans, (*remedy_C, "SC"), remedy_CMP, qmap, B, seed)
    for m in models:
        for k in ("phi", "gamma"):
            RA.check(f"remedy normal SC {k}|{m}", res["squad"][f"{k}|{m}|SC"]["estimate"], passage_only_r[f"{k}|{m}|SC"]["estimate"])
    text = {r["rid"]: r for r in read_jsonl(st.p(OUT, "compress", "remedy_texts.jsonl"))}
    retention = RC.load_retention(st, ("SC",), (0.5,))
    cols = [(g, c) for g in ("S", "A") for c in (*remedy_C, "SC")]
    lv, raw = RC.level_cells(qs, ans, cols, lambda q, g, c: retention[f"squad:{q['ppos']}:{g}:SC:0.5"]["compressed"] if c == "SC" else text[f"squad:{q['ppos']}:{g}"][c], qmap, B, seed)
    rw = {r["rid"]: r for r in read_jsonl(st.p(OUT, "compress", "remedy_rewrites.jsonl"))}
    byq = {q["pos"]: q for q in qs}
    lv["gold_in_rewrite"] = {g: RB.cell({k: float(answer_survives(byq[k]["answers"], rw[f"squad:{byq[k]['ppos']}:{g}"]["rewrite"])) for k in raw[("gold", "S", "SC")]}, qmap, B, seed) for g in ("S", "A")}
    lv["gold_diff"] = {f"{g}|{x}-{y}": RC.diff_cell(raw[("gold", g, x)], raw[("gold", g, y)], qmap, B, seed) for g in ("S", "A") for x, y in remedy_CMP}
    res["levels"], res["sides"] = lv, side_diffs(raw, models, remedy_CMP, qmap, B, seed)
    # ReDial
    pairs = redial.items(st)
    by_pos = {p["pos"]: p for p in pairs}
    acc = [p for p in pairs if p["task"] in cfg["redial"]["accuracy_tasks"]]
    want = {p["pid"] for p in read_jsonl(st.p(OUT, "prompts_remedy_rd.jsonl"))}
    scored = {}
    for m in cfg["redial"]["models"]:
        new = RB._rows(st, OUT, "gen", "remedy_rd", m)
        gone = sorted(want - {r["pid"] for r in new})
        if gone:
            raise SystemExit(f"remedy ReDial {m}: {len(gone)} answers missing, e.g. {gone[:3]}; re-run that task")
        scored[m] = redial.scored(RB._rows(st, "redial", "gen", m) + new, by_pos, cfg)
    cm = (("QE", "WE"), ("QE", "SC"))
    res["redial"] = {t: redial_cells([p for p in acc if t in ("all", p["task"])], scored, ("QE", "WE", "SC"), cm, B, seed) for t in ("all", *cfg["redial"]["accuracy_tasks"])}
    redial_r = read_json(st.p("redial", "results", "redial.json"))
    for m in scored:
        RA.check(f"remedy ReDial phi {m}", res["redial"]["all"]["phi"][f"{m}|SC"]["estimate"], redial_r["flips"][f"{m}|all|SC"]["estimate"])
        RA.check(f"remedy ReDial gamma {m}", res["redial"]["all"]["gamma"][f"{m}|SC"]["estimate"], redial_r["gap_change"][f"{m}|all|SC"]["estimate"])
    write_json(st.p(OUT, "results", "remedy.json"), res)
    report_remedy(st, cfg, res)


def report_remedy(st, cfg, res) -> None:
    models = cfg["generate"]["main_models"]
    sq, lv, pre = res["squad"], res["levels"], res["prepare"]
    xs = [*remedy_C, "SC", *(f"{x}-{y}" for x, y in remedy_CMP)]
    cols = [(g, c) for g in ("S", "A") for c in (*remedy_C, "SC")]
    L = [f"Rewriter {res['rewriter']}; one extra model call per text. {pre['prompts_per_model']} prompts per model. {pre['rewrites']}", "",
         "QE: practical remedy; WE: normal SC, rebuilt; the two have equal word counts per text. SRW: SC on the rewrite itself. SC: normal SC (saved).", "",
         "The rewriter may have memorised SQuAD, so it can recover SAE wording it was not given.", "",
         "## Primary comparison: practical remedy minus rebuilt normal SC (QE - WE), and the oracle (word_choice) beside it", ""]
    L += RC.table(["Model", "phi, practical", "phi, oracle", "gamma, practical", "gamma, oracle"],
                  [[m] + [RB.fmt(x) for k in ("phi", "gamma") for x in (sq[f"{k}|{m}|QE-WE"], res["oracle"][f"{k}|{m}"])] for m in models])
    L += ["## All conditions (secondary): flip difference (phi) and gap change (gamma)", ""] + pg_table(sq, models, xs)
    L += [f"## EM / F1 / flip rate on {lv['questions']} common questions", ""] + level_table(lv, models, cols)
    L += ["Per variety (does SAE accuracy suffer? see the SAE rows):", ""] + side_table(lv, res["sides"], models, remedy_CMP)
    L += ["Gold-answer survival: " + "; ".join(f"{RC.VN[g]} {c} {RC.f3(lv['gold_survival'][f'{g}|{c}'])}" for g, c in cols) + "; uncompressed rewrite "
          + ", ".join(f"{RC.VN[g]} {RC.f3(v)}" for g, v in lv["gold_in_rewrite"].items()), "",
          "Differences: " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in lv["gold_diff"].items()), "", "## Words kept, and closeness of the rewrites to the original SAE", ""]
    L += RC.table(["Text", *WORDS_KEPT], [[k, *(f"{v[x]:.3f}" for x in WORDS_KEPT)] for k, v in pre["words_kept"].items()])
    L += RC.table(["", "mean", "passages"], [[k, f"{v['mean']:.3f}", v["passages"]] for k, v in pre["closeness"].items()])
    for t, r in res["redial"].items():
        ys = ["QE", "WE", "SC", "QE-WE", "QE-SC"]
        L += [f"## ReDial, {t} ({r['pairs']} pairs; pairs resampled)", ""]
        L += RC.table(["Measure", "Model", *ys], [[k, m] + [RB.fmt(r[k][f"{m}|{x}"]) for x in ys] for k in ("phi", "gamma") for m in cfg["redial"]["models"]])
        L += RC.table(["Accuracy", "Form", "U", "QE", "WE", "SC", "QE-WE", "QE-SC"], [[m, n] + [RC.f3(r["accuracy"][f"{m}|{g}|{c}"]) for c in ("U", "QE", "WE", "SC")]
                      + [RB.fmt(r["accuracy_diff"][f"{m}|{g}|{x}"]) for x in ("QE-WE", "QE-SC")] for m in cfg["redial"]["models"] for g, n in (("S", "original"), ("A", "AAVE"))])
    RC.save_report(st, cfg, "robustness_remedy_report.md", "Robustness remedy: a practical remedy for Selective Context", L)


# ---------------------------------------------------------------- generation and main

def step_generate(st, cfg, which: str, model: str, n: int) -> None:
    from dialect_compression.generate import run

    if which not in SETS:
        raise SystemExit(f"set must be one of {SETS}")
    if which == "remedy_rd":
        cfg = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["redial"]["max_tokens"]}})
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    t0 = time.perf_counter()
    rows = run(shard(read_jsonl(st.p(OUT, f"prompts_{which}.jsonl")), i, n), model, cfg, out_path=st.p(OUT, "gen", which, model, f"shard_{i:03d}.jsonl"))
    print(f"[further-analyses] {which} {model} shard {i}/{n}: {len(rows) - 1} new answers in {time.perf_counter() - t0:.0f} s")


STEPS = {"longllmlingua_broken": step_longllmlingua_broken, "recomp-download": step_recomp_download, "recomp-jobs": step_recomp_jobs, "recomp-score": step_recomp_score, "recomp-prepare": step_recomp_prepare,
         "recomp-analyze": step_recomp_analyze, "remedy-jobs": step_remedy_jobs, "remedy-rewrite": step_remedy_rewrite, "remedy-collect": step_remedy_collect, "remedy-sc": step_remedy_sc,
         "remedy-prepare": step_remedy_prepare, "remedy-analyze": step_remedy_analyze}


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if len(a) == 1 and a[0] in STEPS:
        STEPS[a[0]](st, cfg)
    elif a[:1] == ["generate"] and len(a) == 4:
        step_generate(st, cfg, a[1], a[2], int(a[3]))
    else:
        raise SystemExit(f"usage: further_analyses_recomp_remedy.py {' | '.join(STEPS)} | generate <{'|'.join(SETS)}> <model> <nshards>")


if __name__ == "__main__":
    sys.exit(main())
