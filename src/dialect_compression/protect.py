"""protection mitigation: compression with dialect-marker words force-kept.

Kept apart from compress.py on purpose: compress.py is one of the modules fixed by the first
plan record (retention and scorer_analysis ran with it) and stays byte-identical. This module only wraps it:

  L1  the same compress_prompt call as unprotected L1 (compress.LLMLinguaFamily.l1), with the
      token-level loss of every Llama-2 token that overlaps a marker set above all others before the
      package's own percentile threshold, so the same share of tokens is kept and others are dropped
      instead.
  L2  llmlingua-2's own word probabilities, with every word that overlaps a marker set to 1.0 before
      the package's percentile threshold; the same share of tokens is kept, others are dropped.
  SC  Selective Context's own lexical units, with every unit that overlaps a marker given a
      self-information above all others before the package's percentile threshold.

For all three the package's own keep decisions are read back (L1: recomputed from its threshold and checked
against its output; L2: its word labels; SC: recomputed and checked against the units it reports as masked):
dropped_protected counts protected tokens, words or units the package did not keep, and unmatched_spans the
protected words that no token, word or unit covered.

`protect` in a job is a list of word-token indices into survival.tokens(text).
"""
from __future__ import annotations

import inspect
import re
import time
import types

from .compress import LLMLinguaFamily, _path, achieved_keep_rate, make_selective_context, record, sc_compress
from .survival import tokens

FORCED_INFO = 1e9
FORCED_LOSS = 1e5      # above any token loss (capped at the dtype's largest value); llmlingua drops entries equal to 10000


def protect_spans(text: str, protect: list[int]) -> list[tuple[int, int]]:
    """Character spans of the protected word tokens, adjacent ones (separated only by spaces) merged."""
    toks = tokens(text)
    spans = sorted((toks[i].start, toks[i].end) for i in set(protect) if 0 <= i < len(toks))
    out: list[list[int]] = []
    for a, b in spans:
        if out and not text[out[-1][1]:a].strip():
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def force_words(words: list[str], probs: list[list[float]], st: dict) -> None:
    """Set to 1.0 the probabilities of llmlingua-2 words (in text order) that overlap a protected span;
    each word is located in the original text from a moving cursor."""
    text, spans = st["text"], st["spans"]
    flags = st.setdefault("flags", [])
    hit = st.setdefault("spans_hit", set())
    for i, w in enumerate(words):
        pure = w.replace("▁", "").strip()
        k = text.find(pure, st["cursor"]) if pure else -1
        if not pure or k < 0:
            st["misaligned"] += bool(pure)
            flags.append(False)
            continue
        e = k + len(pure)
        st["cursor"] = e
        on = [n for n, (a, b) in enumerate(spans) if a < e and k < b]
        if on:
            probs[i] = [1.0] * len(probs[i])
            st["forced"] += 1
            hit.update(on)
        flags.append(bool(on))


def install_l2_hook(PC) -> None:
    """Wrap llmlingua 0.2.2's private word-merging step (called once per chunk in __compress) so that,
    while a protected text is compressed, its marker words get probability 1.0; and wrap __compress itself
    to read the package's own keep label of every word (its word_label_list, in the same word order) and
    count the forced words it did not keep (dropped_protected)."""
    name = "_PromptCompressor__merge_token_to_word"
    orig = getattr(PC, name)
    if getattr(orig, "_dialect_compression_protect", False):
        return
    cname = "_PromptCompressor__compress"
    corig = getattr(PC, cname)

    def compress(self, *args, **kwargs):
        out = corig(self, *args, **kwargs)
        st = getattr(self, "_dialect_compression_protect", None)
        if st:
            labels = [x for ctx in out[2] for x in ctx]
            flags = st.get("flags", [])
            if len(labels) != len(flags):
                raise RuntimeError(f"L2 protection: {len(labels)} word labels for {len(flags)} merged words")
            st["dropped"] = st.get("dropped", 0) + sum(1 for f, lab in zip(flags, labels) if f and lab != 1)
            st["words_labelled"] = len(labels)
        return out
    setattr(PC, cname, compress)

    def merged(self, *args, **kwargs):
        words, probs, probs_nf = orig(self, *args, **kwargs)
        st = getattr(self, "_dialect_compression_protect", None)
        if st:
            force_words(words, probs, st)
        return words, probs, probs_nf
    merged._dialect_compression_protect = True
    setattr(PC, name, merged)


def l1_token_mask(tokenizer, context: str, spans: list[tuple[int, int]]):
    """Boolean mask over the Llama-2 tokens of `context` (tokenized as llmlingua does, without special
    tokens): True for a token whose characters overlap a protected span."""
    import torch

    enc = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)
    ref = tokenizer(context, add_special_tokens=False)["input_ids"]
    if list(enc["input_ids"]) != list(ref) or "offset_mapping" not in enc:
        raise RuntimeError("L1 protection needs a fast Llama-2 tokenizer with offsets matching llmlingua's tokens")
    return torch.tensor([any(a < e and s_ < b for a, b in spans) and e > s_ for s_, e in enc["offset_mapping"]],
                        dtype=torch.bool)


def install_l1_hook(PC) -> None:
    """Wrap three steps of llmlingua 0.2.2's token-level compression (iterative_compress_prompt and the two
    calls it makes per piece) so that, while a protected text is compressed with L1:
      - the protected tokens are located once, from the tokenized text (l1_token_mask);
      - before the package estimates its threshold, the loss of every protected token is set to FORCED_LOSS,
        in place, so the same tensor then decides which tokens are kept;
      - after each piece, the package's keep decision is recomputed exactly as the package computes it,
        checked against its output, and used to follow the protected tokens as the sequence shrinks; a
        protected token that is dropped anyway is counted (dropped_protected)."""
    if getattr(PC.iterative_compress_prompt, "_dialect_compression_l1", False):
        return
    import torch

    orig_iter, orig_thr, orig_cut = PC.iterative_compress_prompt, PC.get_estimate_threshold_base_distribution, PC.get_compressed_input
    cut_sig = inspect.signature(orig_cut)

    def iterative_compress_prompt(self, context, *args, **kwargs):
        st = getattr(self, "_dialect_compression_l1", None)
        if st:
            if len(context) != 1 or kwargs.get("condition_compare") or kwargs.get("keep_split") or kwargs.get("segments_info"):
                raise RuntimeError("L1 protection supports one context without condition, split or segments")
            st["mask"] = l1_token_mask(self.tokenizer, context[0], st["spans"])
            st["protected_tokens"] = int(st["mask"].sum())
            enc = self.tokenizer(context[0], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            st["unmatched_spans"] = sum(1 for a, b in st["spans"] if not any(s_ < b and a < e and e > s_ for s_, e in enc))
        return orig_iter(self, context, *args, **kwargs)

    def get_estimate_threshold_base_distribution(self, ppl, ratio, condition_flag=False):
        st = getattr(self, "_dialect_compression_l1", None)
        if st and ratio != 1.0:
            m = st["mask"][: ppl.shape[0]].to(ppl.device)
            big = FORCED_LOSS if ppl.is_floating_point() and torch.finfo(ppl.dtype).max > FORCED_LOSS else torch.finfo(ppl.dtype).max
            ppl[: m.shape[0]][m] = big          # in half precision the largest finite value, 65504
        return orig_thr(self, ppl, ratio, condition_flag)

    def get_compressed_input(self, *args, **kwargs):
        st = getattr(self, "_dialect_compression_l1", None)
        if not st:
            return orig_cut(self, *args, **kwargs)
        b = cut_sig.bind(self, *args, **kwargs)
        b.apply_defaults()
        p = b.arguments
        if p["self_loss"] is not None or p["keep_flag"] is not None:
            raise RuntimeError("L1 protection does not support condition_compare or keep_split")
        loss, input_ids, end, size = p["loss"], p["input_ids"], p["end"], p["iterative_size"]
        n = input_ids.shape[1]
        if st["mask"].shape[0] != n:
            raise RuntimeError("L1 protection lost track of the tokens (KV-cache compression is not supported)")
        need = torch.concat([loss > p["threshold"], loss[:1] > 0])     # as in llmlingua 0.2.2
        need[end:] = 1
        need[: end - size] = 1
        need = torch.cat([need, torch.ones(n - need.shape[0], dtype=torch.bool, device=need.device)]) if need.shape[0] < n else need[:n]
        out = orig_cut(self, *args, **kwargs)
        if not torch.equal(out[0][0].cpu(), input_ids[0].cpu()[need.cpu()]):
            raise RuntimeError("L1 protection: recomputed keep decision differs from llmlingua's")
        keep = need.cpu()
        st["dropped_protected"] += int((st["mask"] & ~keep).sum())
        st["mask"] = st["mask"][keep]
        return out

    iterative_compress_prompt._dialect_compression_l1 = True
    PC.iterative_compress_prompt = iterative_compress_prompt
    PC.get_estimate_threshold_base_distribution = get_estimate_threshold_base_distribution
    PC.get_compressed_input = get_compressed_input


def unit_spans(context: str, units: list[str]) -> list[tuple[int, int] | None]:
    """Character span in `context` of each Selective Context unit, in order; a run of U+FFFD stands for
    the non-ASCII character(s) it replaced; a unit of only U+FFFD or spaces gets None (as in the scorer_analysis
    fix; repeated here because mechanism.py is fixed)."""
    repl, nonascii = "�", r"[^\x00-\x7f]*?"
    out, pos = [], 0
    for u in units:
        s_ = u.strip()
        if not s_ or not s_.strip(repl):
            out.append(None)
            continue
        if repl in s_:
            pat = "".join(nonascii if part.startswith(repl) else re.escape(part)
                          for part in re.split(f"({repl}+)", s_) if part)
            m = re.compile(pat).search(context, pos)
            if m is None:
                raise ValueError(f"unit {s_!r} not found in the cleaned text")
            i, j = m.start(), m.end()
        else:
            i = context.find(s_, pos)
            if i < 0:
                raise ValueError(f"unit {s_!r} not found in the cleaned text")
            j = i + len(s_)
        out.append((i, j))
        pos = j
    return out


def forced_info(units: list[str], info: list[float], st: dict) -> list[float]:
    spans = unit_spans(st["context"], list(units))
    out, hit, flags = [], set(), []
    for sp, v in zip(spans, info):
        on = [n for n, (a, b) in enumerate(st["spans"]) if sp and a < sp[1] and sp[0] < b]
        hit.update(on)
        flags.append(bool(on))
        out.append(FORCED_INFO if on else v)
    st["forced"], st["spans_hit"], st["flags"] = sum(flags), hit, flags
    return out


def sc_decisions(sents, info, mask_ratio: float, masked_sents) -> list[bool]:
    """Selective Context 0.1.4's keep decision per unit (self_info_mask: masked if info < the nanpercentile
    threshold), recomputed and checked against the units the package reports as masked."""
    import numpy as np

    thr = np.nanpercentile(info, mask_ratio * 100)
    keep = [not (v < thr) for v in info]
    if [u for u, k in zip(sents, keep) if not k] != list(masked_sents):
        raise RuntimeError("SC protection: recomputed keep decision differs from Selective Context's")
    return keep


# ---------------------------------------------------------------- per compressor

def l1_protected(fam: LLMLinguaFamily, text: str, protect: list[int], rho: float) -> dict:
    install_l1_hook(fam._PC)
    spans = protect_spans(text, protect)
    if not spans:
        return fam.l1(text, rho)
    st = {"text": text, "spans": spans, "mask": None, "protected_tokens": 0, "dropped_protected": 0, "unmatched_spans": None}
    fam.llama._dialect_compression_l1 = st
    try:
        res = fam.l1(text, rho)
    finally:
        fam.llama._dialect_compression_l1 = None
    if st["mask"] is None:
        raise RuntimeError("L1 protection: the token-level step did not run")
    return {**res, "protected_tokens": st["protected_tokens"], "dropped_protected": st["dropped_protected"],
            "unmatched_spans": st["unmatched_spans"]}


def l2_protected(fam: LLMLinguaFamily, text: str, protect: list[int], rho: float) -> dict:
    install_l2_hook(fam._PC)
    st = {"text": text, "spans": protect_spans(text, protect), "cursor": 0, "misaligned": 0, "forced": 0}
    fam.xlmr._dialect_compression_protect = st if st["spans"] else None
    try:
        res = fam.l2(text, rho)
    finally:
        fam.xlmr._dialect_compression_protect = None
    if not st["spans"]:
        return res
    return {**res, "forced_words": st["forced"], "misaligned_words": st["misaligned"],
            "dropped_protected": st.get("dropped") if "words_labelled" in st else None,
            "unmatched_spans": len(st["spans"]) - len(st.get("spans_hit", set()))}


def make_protected_sc(path_gpt2: str):
    sc = make_selective_context(path_gpt2)
    base = sc.self_info_mask

    def self_info_mask(self, sents, self_info, mask_level):
        st = getattr(self, "_dialect_compression_protect", None)
        if st and mask_level == "phrase":
            self_info = forced_info(sents, self_info, st)
            out = base(sents, self_info, mask_level)
            keep = sc_decisions(list(sents), list(self_info), self.mask_ratio, out[1])
            st["dropped"] = sum(1 for f, k in zip(st["flags"], keep) if f and not k)
            return out
        return base(sents, self_info, mask_level)
    sc.self_info_mask = types.MethodType(self_info_mask, sc)
    sc._dialect_compression_protect = None
    return sc


def sc_protected(sc, text: str, protect: list[int], rho: float, level: str, max_tokens: int) -> dict:
    if not protect:
        return sc_compress(sc, text, rho, level, max_tokens)
    n_gpt2 = len(sc.tokenizer(text, add_special_tokens=False)["input_ids"]) + 1
    if n_gpt2 > max_tokens:
        return {"compressed_prompt": None, "excluded": "over_gpt2_window", "gpt2_tokens": n_gpt2}
    context = sc.beautify_context(text)
    ct, tt = tokens(context), tokens(text)
    if [t.norm for t in ct] != [t.norm for t in tt]:
        return {"compressed_prompt": None, "excluded": "cleaning_changed_words"}
    st = {"context": context, "spans": [(ct[i].start, ct[i].end) for i in sorted(set(protect)) if i < len(ct)], "forced": 0}
    sc._dialect_compression_protect = st
    try:
        out, _ = sc(text, reduce_ratio=1 - rho, reduce_level=level)
    finally:
        sc._dialect_compression_protect = None
    return {"compressed_prompt": out, "gpt2_tokens": n_gpt2, "forced_units": st["forced"],
            "dropped_protected": st.get("dropped") if "flags" in st else None,
            "unmatched_spans": len(st["spans"]) - len(st.get("spans_hit", set()))}


def run_protected_jobs(jobs: list[dict], compressor: str, cfg) -> list[dict]:
    if compressor in ("L1", "L2"):
        fam = LLMLinguaFamily(_path(cfg, "llama2") if compressor == "L1" else None,
                              _path(cfg, "xlmr") if compressor == "L2" else None)
        fn = (lambda j: l1_protected(fam, j["text"], j["protect"], j["rho"])) if compressor == "L1" else \
             (lambda j: l2_protected(fam, j["text"], j["protect"], j["rho"]))
    elif compressor == "SC":
        sc = make_protected_sc(_path(cfg, "gpt2"))
        fn = lambda j: sc_protected(sc, j["text"], j["protect"], j["rho"],  # noqa: E731
                                    cfg["compress"]["sc_reduce_level"], cfg["compress"]["sc_max_gpt2_tokens"])
    else:
        raise SystemExit(f"protection protects L1, L2 and SC only, not {compressor}")
    out = []
    for j in jobs:
        t0 = time.perf_counter()
        res = fn(j)
        rec = record({k: v for k, v in j.items() if k != "protect"}, res, time.perf_counter() - t0)
        rec["protected_words"] = len(set(j["protect"]))
        for k in ("forced_words", "forced_units", "misaligned_words", "protected_tokens", "dropped_protected", "unmatched_spans"):
            if k in res:
                rec[k] = res[k]
        out.append(rec)
    return out


__all__ = ["run_protected_jobs", "protect_spans", "force_words", "unit_spans", "forced_info", "l1_token_mask",
           "install_l1_hook", "achieved_keep_rate"]
