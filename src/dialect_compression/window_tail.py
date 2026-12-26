"""Where L1 compresses in retention: full windows versus the uncompressed tail (analysis only; retention is not changed).

llmlingua 0.2.2 compresses a text in windows of iterative_size Llama-2 tokens, the first window one token
short. Its loop (iterative_compress_prompt: while end <= length) stops before a window that would run past
the end of the text, so the tokens after the last full window are never compressed. With N tokens and
window W (N >= W) the compressed part is the first covered(N, W) = W * floor((N + 1) / W) - 1 tokens; the
rest is the tail. retention used W = min(200, N) (compress.LLMLinguaFamily.window): for N < 200 the tail is the
last token; for N >= 200, W = 200, the package's default, and the tail has up to 199 tokens.

The step reads retention's L1 outputs for SQuAD (S, A) and REAL-AAE (SAE, AAE) at every keep rate and reports:
  1. keep rate by position (words inside the compressed windows, in the tail, or straddling the boundary),
     SAE and dialect side separately;
  2. whether the tail's size differs between the two sides of a pair;
  3. Delta_s for L1 restricted to replace ops whose words lie inside the compressed windows on both sides,
     in the tail on both sides, or neither;
  4. a GPU re-run on a sample of SAE passages: (a) N >= 200 with the package's default call (no
     iterative_size given), compared with the retention output; (b) the same passages with one window of N tokens;
     (c) N < 200 with the package's default call, the case the window choice in retention was made for.
Outputs: runs/window_tail/results/window_tail.json and runs/window_tail/report/window_tail_report.md.
"""
from __future__ import annotations

import numpy as np

from . import stats as S
from . import survival as sv
from .config import read_jsonl, write_json

REGIONS = ("window", "tail", "straddle")
SAMPLE = 30


def covered(n: int, w: int) -> int:
    """Llama-2 tokens llmlingua 0.2.2 compresses in a text of n tokens with window w (n >= w)."""
    return max(0, min(n, w * ((n + 1) // w) - 1))


def word_regions(text: str, offsets: list[tuple[int, int]], cov: int) -> list[str]:
    """Region of every survival word of `text`: its Llama-2 tokens all compressed (window), none (tail), or both."""
    out, k0 = [], 0
    spans = [(a, b) for a, b in offsets]
    for t in sv.tokens(text):
        while k0 < len(spans) and spans[k0][1] <= t.start:       # tokens wholly before this word
            k0 += 1
        idx, k = [], k0
        while k < len(spans) and spans[k][0] < t.end:
            a, b = spans[k]
            if b > a and a < t.end and t.start < b:
                idx.append(k)
            k += 1
        if not idx or max(idx) < cov:
            out.append("window")
        elif min(idx) >= cov:
            out.append("tail")
        else:
            out.append("straddle")
    return out


def _ci(values, B, seed) -> dict:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return {"n": int(len(v)), "estimate": float(v.mean()) if len(v) else None, "ci95": None}
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"n": int(len(v)), "estimate": est, "ci95": S.percentile_ci(draws, 0.95)}


def op_region(regions: list[str], i1: int, i2: int) -> str:
    rs = set(regions[i1:i2])
    return "window" if rs == {"window"} else "tail" if rs == {"tail"} else "mixed"


def analyze(texts: dict, regions: dict, records: dict, rates, B: int, seed: int) -> dict:
    """texts / regions: (corpus, pos, g) -> text / word regions; records: (corpus, pos, g, rho) -> retention L1 record."""
    res: dict = {"keep_by_region": {}, "tail_size": {}, "delta_s": {}}
    sides = {"squad": ("S", "A"), "tweets": ("SAE", "AAE")}
    for corpus, (gS, gD) in sides.items():
        pairs = sorted({k[1] for k in texts if k[0] == corpus and (corpus, k[1], gS) in texts and (corpus, k[1], gD) in texts})
        # 2. tail size, per pair (independent of the keep rate)
        tw = {g: [sum(r == "tail" for r in regions[(corpus, p, g)]) for p in pairs] for g in (gS, gD)}
        ts = {g: [tw[g][k] / max(1, len(regions[(corpus, p, g)])) for k, p in enumerate(pairs)] for g in (gS, gD)}
        res["tail_size"][corpus] = {
            "pairs": len(pairs),
            "pairs_with_tail_words": {g: int(sum(x > 0 for x in tw[g])) for g in (gS, gD)},
            "mean_tail_words": {g: float(np.mean(tw[g])) if pairs else None for g in (gS, gD)},
            "mean_tail_share": {g: float(np.mean(ts[g])) if pairs else None for g in (gS, gD)},
            "dialect_minus_sae_tail_words": _ci(np.subtract(tw[gD], tw[gS]), B, seed),
            "dialect_minus_sae_tail_share": _ci(np.subtract(ts[gD], ts[gS]), B, seed),
        }
        for rho in rates:
            # 1. keep rate by region
            for g in (gS, gD):
                pooled = {r: [0, 0] for r in REGIONS}
                per_text = {r: [] for r in REGIONS}
                for p in pairs:
                    rec = records.get((corpus, p, g, rho))
                    if not rec or rec.get("compressed") is None:
                        continue
                    kept = sv.survived(sv.word_survival(sv.tokens(texts[(corpus, p, g)]), sv.tokens(rec["compressed"])))
                    reg = regions[(corpus, p, g)]
                    for r in REGIONS:
                        m = [k for k, x in enumerate(reg) if x == r]
                        if m:
                            pooled[r][0] += float(kept[m].sum())
                            pooled[r][1] += len(m)
                            per_text[r].append(float(kept[m].mean()))
                res["keep_by_region"][f"{corpus}|{g}|{rho}"] = {
                    r: {"words": pooled[r][1], "texts": len(per_text[r]),
                        "keep_rate_words": pooled[r][0] / pooled[r][1] if pooled[r][1] else None,
                        "keep_rate_mean_over_texts": float(np.mean(per_text[r])) if per_text[r] else None}
                    for r in REGIONS}
            # 3. Delta_s by op region
            cats = {"all": [], "window": [], "tail": [], "mixed": []}
            for p in pairs:
                rs_, rd_ = records.get((corpus, p, gS, rho)), records.get((corpus, p, gD, rho))
                if not rs_ or not rd_ or rs_.get("compressed") is None or rd_.get("compressed") is None:
                    continue
                st_, dt_ = sv.tokens(texts[(corpus, p, gS)]), sv.tokens(texts[(corpus, p, gD)])
                ops = [o for o in sv.diff_ops(st_, dt_) if o.tag == "replace"]
                if not ops:
                    continue
                s_s = sv.survived(sv.word_survival(st_, sv.tokens(rs_["compressed"])))
                s_d = sv.survived(sv.word_survival(dt_, sv.tokens(rd_["compressed"])))
                by: dict = {"all": [], "window": [], "tail": [], "mixed": []}
                for o in ops:
                    d = float(s_d[o.j1:o.j2].mean() - s_s[o.i1:o.i2].mean())
                    a, b = op_region(regions[(corpus, p, gS)], o.i1, o.i2), op_region(regions[(corpus, p, gD)], o.j1, o.j2)
                    by["all"].append(d)
                    by[a if a == b and a != "mixed" else "mixed"].append(d)
                for k, v in by.items():
                    if v:
                        cats[k].append(float(np.mean(v)))
            res["delta_s"][f"{corpus}|{rho}"] = {k: _ci(v, B, seed) for k, v in cats.items()}
    return res


# ---------------------------------------------------------------- GPU step

def _sample(rng, keys, n):
    keys = sorted(keys)
    return [keys[i] for i in sorted(rng.choice(len(keys), size=min(n, len(keys)), replace=False))] if keys else []


def repeat(fam, texts: dict, ntok: dict, records: dict, rho: float) -> dict:
    """4. The package's default call versus retention (N >= 200), one window of N tokens (same texts), and the default
    call for N < 200, on SAE SQuAD passages drawn with default_rng(86)."""
    rng = np.random.default_rng(86)
    sae = [k for k in texts if k[0] == "squad" and k[2] == "S" and (k[0], k[1], k[2], rho) in records]
    long_ = _sample(rng, [k for k in sae if ntok[k] >= 200], SAMPLE)
    short = _sample(rng, [k for k in sae if ntok[k] < 200], SAMPLE)
    call = dict(rate=rho, use_context_level_filter=False, use_token_level_filter=True, condition_in_question="none")
    out: dict = {"long_default": [], "long_one_window": [], "short_default": []}
    for k in long_:
        t, retention = texts[k], records[(*k, rho)]["compressed"]
        d = fam.llama.compress_prompt([t], **call)["compressed_prompt"]
        one = fam.llama.compress_prompt([t], iterative_size=ntok[k], **call)["compressed_prompt"]
        out["long_default"].append({"pos": k[1], "tokens": ntok[k], "identical_to_retention": d == retention,
                                    "keep": sv.achieved_keep_rate(t, d), "keep_retention": sv.achieved_keep_rate(t, retention)})
        out["long_one_window"].append({"pos": k[1], "tokens": ntok[k], "keep": sv.achieved_keep_rate(t, one)})
    for k in short:
        t, retention = texts[k], records[(*k, rho)]["compressed"]
        d = fam.llama.compress_prompt([t], **call)["compressed_prompt"]
        out["short_default"].append({"pos": k[1], "tokens": ntok[k], "keep": sv.achieved_keep_rate(t, d),
                                     "keep_retention": sv.achieved_keep_rate(t, retention)})
    return out


def step_window_tail(st) -> dict:
    from .compress import LLMLinguaFamily, _path
    from .study import pair_texts

    cfg = st.cfg
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    rates = cfg["compress"]["rates"]
    items, rendered = st.items(), st.rendered()
    texts = {}
    for corpus, (gS, gD) in (("squad", ("S", "A")), ("tweets", ("SAE", "AAE"))):
        for pos, s, d in pair_texts(items, rendered, corpus):
            texts[(corpus, pos, gS)], texts[(corpus, pos, gD)] = s, d
    records = {}
    for r in read_jsonl(st.p("retention", "compress", "L1.jsonl")):
        records[(r["corpus"], r["pos"], r["rendering"], r["rho"])] = r
    fam = LLMLinguaFamily(_path(cfg, "llama2"))
    tok = fam.llama.tokenizer
    regions, ntok, window_mismatch = {}, {}, 0
    for k, t in texts.items():
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        n = len(enc["input_ids"])
        w = min(200, n)
        rec = next((records[(*k, rho)] for rho in rates if (*k, rho) in records), None)
        if rec is not None and rec.get("iterative_size") is not None and rec["iterative_size"] != w:
            window_mismatch += 1
        ntok[k] = n
        regions[k] = word_regions(t, enc["offset_mapping"], covered(n, w))
    res = analyze(texts, regions, records, rates, B, seed)
    res["texts"] = len(texts)
    res["window_mismatch_with_retention_records"] = window_mismatch
    res["texts_with_200_tokens_or_more"] = {c: sum(1 for k in ntok if k[0] == c and ntok[k] >= 200) for c in ("squad", "tweets")}
    res["repeat"] = repeat(fam, texts, ntok, records, cfg["compress"]["confirmatory_rate"])
    write_json(st.p("window_tail", "results", "window_tail.json"), res)
    write_report(st, res, rates)
    print(f"[l1-tail] report -> {st.p('window_tail', 'report', 'window_tail_report.md')}")
    return res


def _f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def _c(c: dict) -> str:
    if c.get("estimate") is None:
        return f"n/a (n={c['n']})"
    ci = c.get("ci95")
    return f"{c['estimate']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] (n={c['n']})" if ci else f"{c['estimate']:+.4f} (n={c['n']})"


def write_report(st, res: dict, rates) -> None:
    L = ["# L1 in retention: compressed windows versus the uncompressed tail (analysis only)", "",
         "llmlingua 0.2.2 compresses in windows of W Llama-2 tokens and never compresses the tokens after the last "
         "full window. With N tokens the compressed part is W * floor((N + 1) / W) - 1 tokens. retention used W = min(200, N). "
         "retention is not changed by this step.", "",
         f"Texts: {res['texts']}; with 200 Llama-2 tokens or more: SQuAD {res['texts_with_200_tokens_or_more']['squad']}, "
         f"REAL-AAE {res['texts_with_200_tokens_or_more']['tweets']}. retention records whose window differs from min(200, N) "
         f"under this tokenization: {res['window_mismatch_with_retention_records']}.", "",
         "## 1. Keep rate by position", "",
         "| Corpus | Side | Rate | Words in windows | Keep (windows) | Words in tail | Keep (tail) | Words straddling | Keep (straddling) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, v in res["keep_by_region"].items():
        c, g, rho = key.split("|")
        L.append(f"| {c} | {g} | {rho} | {v['window']['words']} | {_f(v['window']['keep_rate_words'])} | {v['tail']['words']} | "
                 f"{_f(v['tail']['keep_rate_words'])} | {v['straddle']['words']} | {_f(v['straddle']['keep_rate_words'])} |")
    L += ["", "Keep = share of words kept as separate words under the Delta_s word alignment, pooled over words.", "",
          "## 2. Tail size, dialect side minus SAE side (per pair)", ""]
    for c, v in res["tail_size"].items():
        gs = list(v["mean_tail_words"])
        L.append(f"- {c}: {v['pairs']} pairs; pairs with tail words {v['pairs_with_tail_words']}; mean tail words "
                 f"{ {g: round(v['mean_tail_words'][g], 2) for g in gs} }; mean tail share "
                 f"{ {g: round(v['mean_tail_share'][g], 4) for g in gs} }; difference in tail words "
                 f"{_c(v['dialect_minus_sae_tail_words'])}; in tail share {_c(v['dialect_minus_sae_tail_share'])}.")
    L += ["", "## 3. Delta_s for L1 by where the replace op lies (both sides in windows, both in the tail, or neither)", "",
          "| Corpus | Rate | All ops (as retention) | Windows | Tail | Mixed |", "|---|---|---|---|---|---|"]
    for key, v in res["delta_s"].items():
        c, rho = key.split("|")
        L.append(f"| {c} | {rho} | {_c(v['all'])} | {_c(v['window'])} | {_c(v['tail'])} | {_c(v['mixed'])} |")
    rr = res["repeat"]
    ld, lo, sd = rr["long_default"], rr["long_one_window"], rr["short_default"]
    L += ["", "## 4. Re-run on SAE SQuAD passages at the confirmatory rate (default_rng(86) sample)", "",
          f"- N >= 200, the package's default call (no iterative_size): {sum(x['identical_to_retention'] for x in ld)} of {len(ld)} "
          f"outputs identical to retention; mean keep rate {_f(np.mean([x['keep'] for x in ld]) if ld else None)} "
          f"(retention {_f(np.mean([x['keep_retention'] for x in ld]) if ld else None)}).",
          f"- Same passages, one window of N tokens: mean keep rate {_f(np.mean([x['keep'] for x in lo]) if lo else None)}.",
          f"- N < 200, the package's default call: mean keep rate {_f(np.mean([x['keep'] for x in sd]) if sd else None)} "
          f"(retention with W = N: {_f(np.mean([x['keep_retention'] for x in sd]) if sd else None)}).", ""]
    p = st.p("window_tail", "report", "window_tail_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
