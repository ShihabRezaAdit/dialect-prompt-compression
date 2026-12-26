"""random_protection: matched-protection control for protection.

For every text protection protected with rule-log markers (SQuAD AAVE passages), the same number of word tokens is
protected instead, chosen at random among the passage's non-marker words (numpy default_rng([seed, pos]),
seed 86; the same words for L1, L2 and SC), with the same protection code (protect.py) and the same budget
(rate 0.5). The four models answer the questions on those passages. The random_protection change (random protection minus
no protection) is compared with the protection rule-log change, question by question:

  Delta_gamma and Delta_phi for random protection minus unprotected, and the difference
  (rule-log minus random) in the protected-minus-unprotected change, per model and compressor.

If protecting markers widens the gap only because the budget they take is lost from content words, random
protection of as many words should widen it as much; if dialect retention itself matters, the two differ.
Retention (Delta_s and own position) under random protection is reported for completeness.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M
from . import survival as sv
from .config import read_json, read_jsonl, write_json, write_jsonl
from .gen import RENDER, RHO, _fmt, _load, _merge_shards, answer_map, answers_of, comp_text, paired_diff, passage_text, question_text
from .generate import squad_prompt
from .protection import _retention_cell, delta_s_own_position, rule_markers, protection_answer_map


def random_protection_answer_map(ans: dict[str, str]) -> dict[tuple, str]:
    """pid random_protection:<qpos>:<rendering>:<compressor>:random -> (qpos, rendering, compressor, source)."""
    out = {}
    for pid, a in ans.items():
        parts = pid.split(":")
        if parts[0] == "random_protection":
            out[(int(parts[1]), parts[2], parts[3], parts[4])] = a
    return out

SOURCE = "random"


def random_protect(text: str, markers: list[int], seed: int, pos: int) -> list[int]:
    """As many word positions as there are markers, drawn without replacement among the non-marker words."""
    k = len(set(markers))
    cands = [i for i in range(len(sv.tokens(text))) if i not in set(markers)]
    if not cands or not k:
        return []
    pick = np.random.default_rng([seed, pos]).choice(len(cands), size=min(k, len(cands)), replace=False)
    return sorted(cands[i] for i in pick.tolist())


def jobs(items, rendered, cfg) -> list[dict]:
    xc = cfg["random_protection"]
    out = []
    for p in items["passages"]:
        dia = passage_text(items, rendered, p["pos"], "A")
        if dia is None:
            continue
        mk = rule_markers(p["context"], dia, rendered[f"passage:{p['pos']}:A"].get("rules") or [])
        prot = random_protect(dia, mk, xc["seed"], p["pos"])
        if not prot:
            continue
        for c in xc["compressors"]:
            out.append({"job_id": f"squad:{p['pos']}:A:{c}:{xc['rate']}:{SOURCE}", "corpus": "squad", "pos": p["pos"],
                        "rendering": "A", "compressor": c, "rho": xc["rate"], "source": SOURCE, "text": dia,
                        "protect": prot, "markers": len(set(mk)), "short_of_markers": len(set(mk)) - len(prot)})
    return out


def step_jobs(st) -> None:
    js = jobs(st.items(), st.rendered(), st.cfg)
    for c in st.cfg["random_protection"]["compressors"]:
        jc = [j for j in js if j["compressor"] == c]
        write_jsonl(st.p("random_protection", "compress", f"jobs_{c}.jsonl"), jc)
        short = sum(j["short_of_markers"] > 0 for j in jc)
        print(f"random_protection {c}: {len(jc)} texts with random protection ({sum(len(j['protect']) for j in jc)} words; "
              f"{short} texts had fewer non-marker words than markers)")


def prompts(items, rendered, random_protection: dict) -> list[dict]:
    out = []
    for q in items["questions"]:
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for key, r in ((k, random_protection.get(k)) for k in [f"squad:{q['ppos']}:{g}:{c}:{RHO}:{SOURCE}" for c in ("L1", "L2", "SC")]):
                if r is None or r.get("compressed") is None:
                    continue
                c = r["compressor"]
                out.append({"pid": f"random_protection:{q['pos']}:{g}:{c}:{SOURCE}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g,
                            "condition": c, "source": SOURCE, "prompt": squad_prompt(r["compressed"], qt)})
    return out


def load(st) -> dict:
    out = {}
    for c in st.cfg["random_protection"]["compressors"]:
        for r in read_jsonl(st.p("random_protection", "compress", f"{c}.jsonl")):
            out[r["job_id"]] = r
    return out


def step_collect(st) -> None:
    x = {}
    for c in st.cfg["random_protection"]["compressors"]:
        for r in _merge_shards(st, "random_protection", c):
            x[r["job_id"]] = r
    pr = prompts(st.items(), st.rendered(), x)
    write_jsonl(st.p("random_protection", "prompts.jsonl"), pr)
    dropped = sum(1 for r in x.values() if r.get("dropped_protected"))
    print(f"random_protection: {len(x)} protected compressions ({dropped} with a protected token dropped by the package); "
          f"{len(pr)} prompts per model")


def analysis(items, rendered, retention, protection, random_protection, passage_only_ans, protection_ans, random_protection_ans, qset, cfg) -> dict:
    from .study import pair_texts

    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    res = {"retention": {}, "accuracy": {}, "budget": {}}
    for c in cfg["random_protection"]["compressors"]:
        base, prot, base_o, prot_o = {}, {}, {}, {}
        for pos, sae, dia in pair_texts(items, rendered, "squad"):
            r = random_protection.get(f"squad:{pos}:A:{c}:{RHO}:{SOURCE}")
            if r is None or r.get("compressed") is None:
                continue
            cs, cd = comp_text(retention, f"squad:{pos}:S:{c}:{RHO}"), comp_text(retention, f"squad:{pos}:A:{c}:{RHO}")
            if cs is None or cd is None:
                continue
            v0, v1 = M.delta_s_text(sae, dia, cs, cd), M.delta_s_text(sae, dia, cs, r["compressed"])
            if v0 is not None and v1 is not None:
                base[pos], prot[pos] = v0, v1
            o0, o1 = delta_s_own_position(sae, dia, cs, cd), delta_s_own_position(sae, dia, cs, r["compressed"])
            if o0 is not None and o1 is not None:
                base_o[pos], prot_o[pos] = o0, o1
        res["retention"][c] = _retention_cell(base, prot, base_o, prot_o, None, B, seed)
        rs = [r for r in random_protection.values() if r["compressor"] == c and r.get("achieved_keep_rate") is not None]
        rl = [r for r in protection.values() if r["compressor"] == c and r.get("source") == "rule" and r.get("achieved_keep_rate") is not None]
        res["budget"][c] = {"texts": len(rs), "protected_words": int(sum(r.get("protected_words", 0) for r in rs)),
                            "dropped_protected": int(sum(r.get("dropped_protected") or 0 for r in rs)),
                            "keep_rate_random": float(np.mean([r["achieved_keep_rate"] for r in rs])) if rs else None,
                            "keep_rate_rule": float(np.mean([r["achieved_keep_rate"] for r in rl])) if rl else None}
    qs = [items["questions"][i] for i in qset]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    for m, a0 in passage_only_ans.items():
        a_rule, a_rand = dict(a0), dict(a0)
        for (qp, g, cnd, s_), v in protection_ans.get(m, {}).items():
            if s_ == "rule":
                a_rule[(qp, g, cnd)] = v
        for (qp, g, cnd, s_), v in random_protection_ans.get(m, {}).items():
            if s_ == SOURCE:
                a_rand[(qp, g, cnd)] = v
        for c in cfg["random_protection"]["compressors"]:
            # only questions on passages that both protections re-compressed
            both = {q["ppos"] for q in qs if f"squad:{q['ppos']}:A:{c}:{RHO}:{SOURCE}" in random_protection
                    and f"squad:{q['ppos']}:A:{c}:{RHO}:rule" in protection}
            sub = [q for q in qs if q["ppos"] in both]
            for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
                d0, dr, dx = fn(sub, a0, "A", c), fn(sub, a_rule, "A", c), fn(sub, a_rand, "A", c)
                res["accuracy"][f"{name}|{m}|{c}"] = {
                    "random_minus_unprotected": paired_diff(d0, dx, qmap, B, seed),
                    "rule_minus_unprotected": paired_diff(d0, dr, qmap, B, seed),
                    "rule_minus_random": paired_diff(dx, dr, qmap, B, seed), "questions": len(sub)}
    return res


def step_analyze(st) -> None:
    from .study import load_compressed

    cfg = st.cfg
    sets = read_json(st.p("passage_only", "sets.json"))
    protection = _load(st, "protection", cfg["protection"]["compressors"])
    random_protection = load(st)
    models = cfg["generate"]["main_models"]
    passage_only_a = {m: answer_map(answers_of(st, "passage_only", m), "passage_only") for m in models}
    protection_a = {m: protection_answer_map(answers_of(st, "protection", m)) for m in models}
    random_protection_a = {m: random_protection_answer_map(answers_of(st, "random_protection", m)) for m in models}
    res = analysis(st.items(), st.rendered(), load_compressed(st), protection, random_protection, passage_only_a, protection_a, random_protection_a, sets["primary"], cfg)
    write_json(st.p("random_protection", "results", "random_protection.json"), res)
    L = ["# random_protection matched-protection control (exploratory)", "", f"Config SHA-256: `{cfg.hash}`.", "",
         "For every passage protection protected with rule-log markers, the same number of randomly chosen non-marker words "
         "(seed 86) is protected instead, at the same budget. Changes are protected minus unprotected.", "",
         "## Budget", "", "| Compressor | Texts | Protected words | Dropped by the package | Keep rate, random | Keep rate, rule |",
         "|---|---|---|---|---|---|"]
    for c, b in res["budget"].items():
        fk = (lambda x: "n/a" if x is None else f"{x:.3f}")
        L.append(f"| {c} | {b['texts']} | {b['protected_words']} | {b['dropped_protected']} | {fk(b['keep_rate_random'])} | {fk(b['keep_rate_rule'])} |")
    L += ["", "## Retention under random protection (Delta_s and own position, change from unprotected)", "",
          "| Compressor | Delta_s change | Own position change |", "|---|---|---|"]
    for c, cell in res["retention"].items():
        L.append(f"| {c} | {_fmt(cell)} | {_fmt(cell.get('own_position'))} |")
    L += ["", "## Accuracy: protected minus unprotected (primary-set questions on passages both protections re-compressed)", "",
          "| Measure | Model | Compressor | Questions | Random | Rule-log (protection) | Rule-log minus random |", "|---|---|---|---|---|---|---|"]
    for k, c in sorted(res["accuracy"].items()):
        name, m, comp = k.split("|")
        L.append(f"| {name} | {m} | {comp} | {c['questions']} | {_fmt(c['random_minus_unprotected'])} | "
                 f"{_fmt(c['rule_minus_unprotected'])} | {_fmt(c['rule_minus_random'])} |")
    p = st.p("random_protection", "report", "random_protection_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[analyze-random_protection] report -> {p}")
