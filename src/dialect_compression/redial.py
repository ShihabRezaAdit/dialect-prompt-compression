"""redial: the human-written dialect check on ReDial.

Items. The four vanilla tasks of fangrulin/redial at the pinned revision, original and AAVE splits
(math 300, logic 362, comprehensive 240, algorithm 314 = 1,216 pairs; the loader stops on other sizes).
Row i of an original split and row i of the matching AAVE split form a pair; the loader stops if their
answers differ. Internally the original form is rendering "S" and the AAVE form rendering "A".

Problem text and template. Every
ReDial question field is fixed template text (the task instruction and the answer-format line, worded once per
task and form) around the problem. Only the problem text is compressed; the template is kept as it is
(TEMPLATES; the run stops if a question does not match). A problem may have two segments (logic premises and
the sentence to judge; logic context and its options), each compressed separately at the same rate.

Retention. The problem text of every pair, in both forms, is compressed with L1, L2 and SC at 0.75, 0.5 and
0.33, and R matched to L2 per segment (compress.random_control). Delta_s, r and keep rates are computed on the
problem text by the word diff exactly as in retention (ReDial rewrites are written by people, so a diff op may contain
a paraphrase), clustered by pair, per compressor, rate and task.

Accuracy. The 662 math and logic pairs, both forms, uncompressed and compressed at 0.5 by L1, L2, SC and
R, answered by llama8b to gemma9b with the redial prompt: the question field (its problem text compressed, its template
kept), a blank line, and the never-compressed instruction; temperature 0, max_tokens 1024, seed 86. The
answer is the text inside the last <answer> tags, else (flagged) the last number (math) or the last answer
from the item's own answer set (logic: the three labels, yes/no, or a-d; redial.logic_answer_sets); an item with
no answer is wrong (extract, score.redial_correct).

The first redial run (whole question field compressed, three-label fallback) is kept on record as runs/redial_v1.

Reported with 95% intervals, clustered by pair, outside every Holm family: accuracy per model, form and
condition; the gap change [Acc_O(C) - Acc_V(C)] - [Acc_O(U) - Acc_V(U)]; flips (the extracted answer
under C differs from that under U), AAVE minus original; format failures (no tags; no answer) and
length stops per model, form and condition.
"""
from __future__ import annotations

import re

import numpy as np

from . import metrics as M
from . import score as SC
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, sha256_text, write_json, write_jsonl

FORMS = ("S", "A")                 # S: original form, A: AAVE form
FORM_NAME = {"S": "original", "A": "AAVE"}


# ---------------------------------------------------------------- items

def load_redial(cfg) -> list[dict]:
    from datasets import load_dataset   # login node, env-gen

    c = cfg["redial"]
    pairs = []
    for task, size in c["tasks"].items():
        o = load_dataset(c["repo"], revision=c["revision"], split=f"{task}_vanilla_original")
        v = load_dataset(c["repo"], revision=c["revision"], split=f"{task}_vanilla_aave")
        if len(o) != size or len(v) != size:
            raise SystemExit(f"ReDial {task}: {len(o)} original and {len(v)} AAVE rows, expected {size} each")
        for i in range(size):
            if str(o[i]["answer"]).strip() != str(v[i]["answer"]).strip():
                raise SystemExit(f"ReDial {task} row {i}: answers differ between the original and AAVE splits")
            pairs.append({"task": task, "row": i, "S": o[i]["question"], "A": v[i]["question"],
                          "answer": str(o[i]["answer"]).strip()})
    for k, p in enumerate(pairs):
        p["pos"] = k
    return pairs


def items_checksum(pairs: list[dict]) -> str:
    return sha256_text("\n".join(f"{p['task']}|{p['row']}|{p['S']}|{p['A']}|{p['answer']}" for p in pairs))


def step_items(st) -> None:
    pairs = load_redial(st.cfg)
    by = {t: sum(p["task"] == t for p in pairs) for t in st.cfg["redial"]["tasks"]}
    write_json(st.p("redial", "items.json"), {"pairs": pairs, "checksum": items_checksum(pairs),
                                          "repo": st.cfg["redial"]["repo"], "revision": st.cfg["redial"]["revision"]})
    acc = sum(p["task"] in st.cfg["redial"]["accuracy_tasks"] for p in pairs)
    print(f"redial: {len(pairs)} ReDial pairs {by}; {acc} for accuracy")


def items(st) -> list[dict]:
    f = st.p("redial", "items.json")
    if not f.exists():
        raise SystemExit("runs/redial/items.json missing: run ./run_main.sh redial-items")
    return read_json(f)["pairs"]


# ---------------------------------------------------------------- problem text and template

# ReDial wraps every problem in fixed template text: a task instruction and an answer-format line, written
# once per task and form (the AAVE form has its own AAVE wording). Only the problem text is compressed; the
# template stays as it is. Each pattern must match the whole question field; groups named p<i> are the
# problem segments (compressed separately, in order), every other group is template text kept verbatim.
# Logic has two templates: the three-label items (premises and the sentence to judge, both problem text)
# and the yes/no and option items (context and question before the answer-format line, options after it).
# Algorithm items have no fixed opening (it names the function), so only their closing line is template.
_LOGIC_LABELS = ("necessarily true", "necessarily false", "neither")
TEMPLATES = {
    ("math", "S"): r"(?P<h>Given a mathematics problem, determine the answer\. Simplify your answer as much as possible "
                   r"and encode the final answer in <answer></answer> \(e\.g\., <answer>1</answer>\)\.\nQuestion: )"
                   r"(?P<p1>.*)(?P<t>\nAnswer:)",
    ("math", "A"): r"(?P<h>Bet, so here's whatsup\. Youn finna get a math problem, .*?\nQuestion: )(?P<p1>.*)(?P<t>\nAnswer:)",
    ("comprehensive", "S"): r"(?P<p1>.*?)(?P<t>\s*Question: Assume that you need to execute all the steps to complete the task "
                            r"and that infinite resources are available\. .*\nAnswer:)",
    ("comprehensive", "A"): r"(?P<p1>.*?)(?P<t>\s*Question: Assumin' you outta do all 'em steps to finish up the task, .*\nAnswer:)",
    ("logic_labels", "S"): r'(?P<h>Consider the following premises: ")(?P<p1>.*)'
                           r'(?P<m>"\s*Assuming no other commonsense or world knowledge, is the sentence ")(?P<p2>.*)'
                           r'(?P<t>" necessarily true, necessarily false, or neither\? Answer either "necessarily true", '
                           r'"necessarily false", or "neither"\. Encode the final answer in <answer></answer> '
                           r'\(e\.g\., <answer>necessarily true</answer>\)\.)',
    ("logic_labels", "A"): r'(?P<h>Aight, check this\. You got \'em premises right here: ")(?P<p1>.*)'
                           r'(?P<m>"\s*Ain\'t no using no other commonsense or world knowledge, you gon\' try find out if the sentence ")'
                           r'(?P<p2>.*)(?P<t>" necessarily true, necessarily false, or neither\? Pick either "necessarily true", '
                           r'"necessarily false", or "neither"\. Then wrap that answer up in <answer></answer> '
                           r'\(e\.g\., <answer>necessarily true</answer>\)\.)',
    ("logic_other", "S"): r"(?P<p1>.*?)(?P<m>\s*Encode the final answer in <answer></answer> \(e\.g\.,? <answer>[^<]*</answer>\)\.\s*)(?P<p2>.*)",
    ("logic_other", "A"): r"(?P<p1>.*?)(?P<m>\s*(?:Then )?[Ww]rap that answer up in <answer></answer> \(e\.g\.,? <answer>[^<]*</answer>\)\.?\s*)(?P<p2>.*)",
    ("algorithm", "S"): r"(?P<p1>.*?)(?P<t>\s*Generate a Python function to solve this problem\. Ensure the generated function "
                        r"is named as python_function\.\s*)",
    ("algorithm", "A"): r"(?P<p1>.*?)(?P<t>\s*You gotta whip up a Python function to handle this problem\. You gon' make sure "
                        r"the function name right, which gotta python[_ ]function\.\s*)",
}
_COMPILED = {k: re.compile(v, re.S) for k, v in TEMPLATES.items()}


def template_kind(p: dict) -> str:
    if p["task"] == "logic":
        return "logic_labels" if p["answer"].strip().lower() in _LOGIC_LABELS else "logic_other"
    return p["task"]


def split(p: dict, g: str) -> list[tuple[str, bool]]:
    """The question field of pair p in form g as consecutive (text, is_problem) parts; their concatenation
    is the field. Empty problem segments (a yes/no item has no options) are left out. Stops on no match."""
    text = p[g]
    m = _COMPILED[(template_kind(p), g)].fullmatch(text)
    if m is None:
        raise SystemExit(f"ReDial pair {p['pos']} ({p['task']}, form {g}): the question does not match its template")
    names = sorted(m.re.groupindex, key=lambda n: m.start(n))
    parts = [(m.group(n), n.startswith("p")) for n in names if m.group(n)]
    if "".join(t for t, _ in parts) != text:
        raise SystemExit(f"ReDial pair {p['pos']} form {g}: the parts do not rebuild the question")
    return parts


def problem_segments(p: dict, g: str) -> list[str]:
    return [t for t, prob in split(p, g) if prob]


def problem_text(p: dict, g: str) -> str:
    return "\n".join(problem_segments(p, g))


def check_split(pairs: list[dict]) -> dict:
    """Every question splits, both forms of a pair have the same number of problem segments, and the template
    text is the same for every item of a task and form (logic_other: apart from the example answer)."""
    seen: dict = {}
    for p in pairs:
        n = {g: len(problem_segments(p, g)) for g in FORMS}
        if n["S"] != n["A"] or not n["S"]:
            raise SystemExit(f"ReDial pair {p['pos']}: {n['S']} original and {n['A']} AAVE problem segments")
        for g in FORMS:
            tmpl = tuple(re.sub(r"<answer>[^<]*</answer>\)", "<answer>X</answer>)", t.strip()) for t, prob in split(p, g) if not prob)
            seen.setdefault((template_kind(p), g), set()).add(tmpl)
    return {f"{k}|{g}": len(v) for (k, g), v in sorted(seen.items())}


# ---------------------------------------------------------------- compression

def job_key(pos: int, g: str, comp: str, rho, seg: int) -> str:
    return f"redial:{pos}:{g}:{comp}:{rho}:{seg}"


def compress_jobs(pairs: list[dict], cfg) -> list[dict]:
    """One job per problem segment, form, compressor and rate. R's seed: k_text = offset + 10 * pair + segment."""
    c = cfg["redial"]
    out = []
    for p in pairs:
        for g in FORMS:
            for i, seg in enumerate(problem_segments(p, g)):
                for comp in c["compressors"]:
                    for rho in c["rates"]:
                        out.append({"job_id": job_key(p["pos"], g, comp, rho, i), "corpus": "redial", "pos": p["pos"],
                                    "rendering": g, "segment": i, "compressor": comp, "rho": rho, "text": seg,
                                    "k_text": c["k_text_offset"] + 10 * p["pos"] + i, "task": p["task"]})
    return out


def step_jobs(st) -> None:
    pairs = items(st)
    tmpl = check_split(pairs)
    print(f"redial: all {2 * len(pairs)} questions split into template and problem text; distinct templates per task and form: {tmpl}")
    jobs = compress_jobs(pairs, st.cfg)
    for comp in st.cfg["redial"]["compressors"]:
        js = [j for j in jobs if j["compressor"] == comp]
        write_jsonl(st.p("redial", "compress", f"jobs_{comp}.jsonl"), js)
        print(f"redial {comp}: {len(js)} compressions (problem segments x forms x rates)")


def compressed_question(p: dict, g: str, cond: str, rho, comp: dict) -> str | None:
    """The question field with each problem segment replaced by its compression and the template kept."""
    out, i = [], 0
    for t, prob in split(p, g):
        if not prob:
            out.append(t)
            continue
        r = comp.get(job_key(p["pos"], g, cond, rho, i))
        if not r or r.get("compressed") is None:
            return None
        out.append(r["compressed"])
        i += 1
    return "".join(out)


def compressed_problem(p: dict, g: str, cond: str, rho, comp: dict) -> str | None:
    segs = []
    for i in range(len(problem_segments(p, g))):
        r = comp.get(job_key(p["pos"], g, cond, rho, i))
        if not r or r.get("compressed") is None:
            return None
        segs.append(r["compressed"])
    return "\n".join(segs)


def keep_rate(p: dict, g: str, cond: str, rho, comp: dict) -> float | None:
    """Word keep rate of the problem text: kept words over words, summed over its segments."""
    kept = n = 0
    for i in range(len(problem_segments(p, g))):
        r = comp.get(job_key(p["pos"], g, cond, rho, i))
        if not r or r.get("achieved_keep_rate") is None or not r.get("n_words") or r["achieved_keep_rate"] != r["achieved_keep_rate"]:
            return None
        kept += r["achieved_keep_rate"] * r["n_words"]
        n += r["n_words"]
    return kept / n if n else None


def prompt(question: str, cfg) -> str:
    return f"{question}\n\n{cfg['redial']['instruction']}"


def prompts(pairs: list[dict], comp: dict, cfg) -> list[dict]:
    c = cfg["redial"]
    out = []
    for p in pairs:
        if p["task"] not in c["accuracy_tasks"]:
            continue
        for g in FORMS:
            for cond in ("U",) + tuple(c["compressors"]) + ("R",):
                q = p[g] if cond == "U" else compressed_question(p, g, cond, c["gen_rate"], comp)
                if q is None:
                    continue
                out.append({"pid": f"redial:{p['pos']}:{g}:{cond}", "pos": p["pos"], "task": p["task"], "rendering": g,
                            "condition": cond, "prompt": prompt(q, cfg)})
    return out


def load_comp(st) -> dict:
    out = {}
    for comp in tuple(st.cfg["redial"]["compressors"]) + ("R",):
        for r in read_jsonl(st.p("redial", "compress", f"{comp}.jsonl")):
            out[r["job_id"]] = r
    return out


def step_collect(st) -> None:
    from .compress import random_control
    from .gen import _merge_shards

    rows = {comp: _merge_shards(st, "redial", comp) for comp in st.cfg["redial"]["compressors"]}
    l2 = {r["job_id"]: r for r in rows["L2"]}
    jobs = [{**j, "job_id": j["job_id"].replace(":L2:", ":R:"), "compressor": "R", "match_key": j["job_id"]}
            for j in read_jsonl(st.p("redial", "compress", "jobs_L2.jsonl"))]
    write_jsonl(st.p("redial", "compress", "R.jsonl"), random_control(jobs, l2))
    pr = prompts(items(st), load_comp(st), st.cfg)
    write_jsonl(st.p("redial", "prompts.jsonl"), pr)
    failed = {comp: sum(r.get("compressed") is None for r in rs) for comp, rs in rows.items()}
    print(f"redial: {sum(len(v) for v in rows.values())} compressions (failed: {failed}), {len(jobs)} R; "
          f"{len(pr)} prompts per model")


# ---------------------------------------------------------------- generation

def step_generate(st, model: str, i: int, n: int) -> None:
    """As gen.step_generate, with ReDial's own token budget (max_tokens 1024)."""
    from .config import Config
    from .generate import run
    from .study import shard

    cfg = Config({**st.cfg, "generate": {**st.cfg["generate"], "max_tokens": st.cfg["redial"]["max_tokens"]}})
    pr = shard(read_jsonl(st.p("redial", "prompts.jsonl")), i, n)
    rows = run(pr, model, cfg, out_path=st.p("redial", "gen", model, f"shard_{i:03d}.jsonl"))
    print(f"[generate] redial {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- analysis

def _ci(values, B: int, seed: int) -> dict:
    v = np.asarray(list(values), dtype=float)
    if len(v) < 2:
        return {"estimate": float(v.mean()) if len(v) else None, "ci95": None, "n": int(len(v))}
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": int(len(v))}


def retention(pairs, comp, cfg) -> dict:
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    fs = sv.FreqStrata([problem_text(p, "S") for p in pairs])
    out = {}
    for c in tuple(cfg["redial"]["compressors"]) + ("R",):
        for rho in cfg["redial"]["rates"]:
            for task in ("all",) + tuple(cfg["redial"]["tasks"]):
                vals, cnts = [], []
                for p in pairs:
                    if task != "all" and p["task"] != task:
                        continue
                    cs, cd = compressed_problem(p, "S", c, rho, comp), compressed_problem(p, "A", c, rho, comp)
                    if cs is None or cd is None:
                        continue
                    ps_, pa_ = problem_text(p, "S"), problem_text(p, "A")
                    v = M.delta_s_text(ps_, pa_, cs, cd)
                    if v is not None:
                        vals.append(v)
                    cnts.append(M.ratio_counts_text(ps_, pa_, cd, fs))
                cell = {"delta_s": _ci(vals, B, seed)}
                if cnts:
                    est, draws = S.bootstrap(M.ratio_stat(np.array(cnts)), len(cnts), B, seed)
                    cell["r"] = {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(cnts)}
                kr = [k for p in pairs if task in ("all", p["task"])
                      for g in FORMS for k in [keep_rate(p, g, c, rho, comp)] if k is not None]
                cell["keep_rate"] = float(np.mean(kr)) if kr else None
                out[f"{c}|{rho}|{task}"] = cell
    return out


def norm_answer(a: str | None, task: str) -> str | None:
    """Comparable form of an extracted answer (flips): math as a number, logic as a lower-case label."""
    if a is None:
        return None
    if task == "math":
        m = SC._NUM.findall(a)
        return f"{float(m[-1].replace(',', '')):g}" if m else None
    return a.strip().lower()


def answer_set(p: dict, cfg) -> tuple | None:
    """The answer set of a logic item, found from its gold answer: the three labels, yes/no, or a-d
    (redial.logic_answer_sets). The set only tells the fallback which answers to look for."""
    if p["task"] != "logic":
        return None
    g = p["answer"].strip().lower()
    for opts in cfg["redial"]["logic_answer_sets"].values():
        if g in [o.lower() for o in opts]:
            return tuple(o.lower() for o in opts)
    raise SystemExit(f"ReDial logic pair {p['pos']}: gold answer {p['answer']!r} is in none of redial.logic_answer_sets")


_LETTER_KEY = re.compile(r"\b(?:answer|option|choice)(?:\s+is)?\s*[:\-]?\s*(?:\(([a-d])\)|([a-d])(?=\s*(?:$|[.,;:!\n])))", re.M)
_LETTER_LINE = re.compile(r"(?m)^\s*\(?([a-d])\)?[.):]?\s*$")


def extract(output: str, task: str, opts: tuple | None) -> tuple[str | None, str]:
    """(answer, how): the text inside the last <answer> tags ("tag"); without tags, math falls back to the
    last number (score.extract_redial) and logic to the last answer of the item's own set ("fallback"):
    for the three labels the last occurrence of a label (as before), for yes/no the last whole word yes
    or no, for a-d the last letter given as 'answer/option/choice (is) X' or alone on a line."""
    tags = SC._TAG.findall(output)
    if tags:
        return tags[-1].strip(), "tag"
    if task != "logic" or not opts:
        return SC.extract_redial(output, task)
    low = output.lower()
    best, pos = None, -1
    if set(opts) <= set("abcd"):
        for rx in (_LETTER_KEY, _LETTER_LINE):
            for m in rx.finditer(low):
                g = m.lastindex
                if m.start(g) > pos:
                    best, pos = m.group(g), m.start(g)
    elif set(opts) == {"yes", "no"}:
        for m in re.finditer(r"\b(yes|no)\b", low):
            best, pos = m.group(1), m.start(1)
    else:
        for lab in opts:
            i = low.rfind(lab)
            if i > pos:
                best, pos = lab, i
    return (best, "fallback") if best is not None else (None, "none")


def scored(rows: list[dict], pairs: dict, cfg) -> dict:
    """(pos, rendering, condition) -> {correct, answer, how, length_stop}."""
    out = {}
    for r in rows:
        if r.get("_meta"):
            continue
        p = pairs[r["pos"]]
        a, how = extract(r["output"], p["task"], answer_set(p, cfg))
        out[(r["pos"], r["rendering"], r["condition"])] = {
            "correct": float(SC.redial_correct(a, p["answer"], p["task"])), "answer": norm_answer(a, p["task"]),
            "how": how, "length_stop": bool(r.get("length_stop"))}
    return out


def accuracy(pairs_acc: list[dict], sc_by_model: dict, cfg) -> dict:
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    conds = ("U",) + tuple(cfg["redial"]["compressors"]) + ("R",)
    res = {"accuracy": {}, "gap_change": {}, "flips": {}, "format": {}}
    for m, sc in sc_by_model.items():
        for task in ("all",) + tuple(cfg["redial"]["accuracy_tasks"]):
            ps = [p for p in pairs_acc if task in ("all", p["task"])]
            for g in FORMS:
                for c in conds:
                    v = [sc[(p["pos"], g, c)]["correct"] for p in ps if (p["pos"], g, c) in sc]
                    res["accuracy"][f"{m}|{task}|{g}|{c}"] = _ci(v, B, seed)
            for c in conds[1:]:
                d, f = [], []
                for p in ps:
                    k = {(g, x): (p["pos"], g, x) for g in FORMS for x in ("U", c)}
                    if any(v not in sc for v in k.values()):
                        continue
                    a = {gx: sc[v] for gx, v in k.items()}
                    d.append((a[("S", c)]["correct"] - a[("A", c)]["correct"]) - (a[("S", "U")]["correct"] - a[("A", "U")]["correct"]))
                    flip = {g: float(a[(g, c)]["answer"] != a[(g, "U")]["answer"]) for g in FORMS}
                    f.append(flip["A"] - flip["S"])
                res["gap_change"][f"{m}|{task}|{c}"] = _ci(d, B, seed)
                res["flips"][f"{m}|{task}|{c}"] = _ci(f, B, seed)
        for g in FORMS:
            for c in conds:
                vs = [v for (pos, gg, cc), v in sc.items() if gg == g and cc == c]
                n = len(vs)
                res["format"][f"{m}|{g}|{c}"] = {
                    "answers": n, "no_tags": sum(v["how"] != "tag" for v in vs) / n if n else None,
                    "no_answer": sum(v["how"] == "none" for v in vs) / n if n else None,
                    "length_stops": sum(v["length_stop"] for v in vs) / n if n else None}
    return res


def step_analyze(st) -> None:
    cfg = st.cfg
    pairs = items(st)
    comp = load_comp(st)
    res = {"pairs": len(pairs), "retention": retention(pairs, comp, cfg)}
    by_pos = {p["pos"]: p for p in pairs}
    acc_pairs = [p for p in pairs if p["task"] in cfg["redial"]["accuracy_tasks"]]
    sc_by_model = {}
    for m in cfg["redial"]["models"]:
        rows = [r for f in sorted(st.p("redial", "gen", m).glob("shard_*.jsonl")) for r in read_jsonl(f)]
        if rows:
            sc_by_model[m] = scored(rows, by_pos, cfg)
    res.update(accuracy(acc_pairs, sc_by_model, cfg))
    res["accuracy_pairs"] = len(acc_pairs)
    write_json(st.p("redial", "results", "redial.json"), res)
    write_report(st, res, cfg)
    print(f"[analyze-redial] report -> {st.p('redial', 'report', 'redial_report.md')}")


def _f(c: dict | None) -> str:
    if not c or c.get("estimate") is None:
        return "n/a"
    if not c.get("ci95"):
        return f"{c['estimate']:+.4f} (n={c.get('n')})"
    lo, hi = c["ci95"]
    return f"{c['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={c.get('n')})"


def write_report(st, res: dict, cfg) -> None:
    L = ["# redial ReDial: human-written AAVE (check, not confirmatory)", "",
         f"Config SHA-256: `{cfg.hash}`. Pairs: {res['pairs']} for retention, {res['accuracy_pairs']} (math and logic) "
         "for accuracy. 95% intervals clustered by pair; outside every Holm family.", "",
         "## Retention on the problem text (Delta_s and r by word diff; a diff op may contain a paraphrase; template not compressed)", "",
         "| Compressor | Rate | Task | Delta_s | r | Keep rate |", "|---|---|---|---|---|---|"]
    for k, c in res["retention"].items():
        comp, rho, task = k.split("|")
        kr = "n/a" if c["keep_rate"] is None else f"{c['keep_rate']:.3f}"
        L.append(f"| {comp} | {rho} | {task} | {_f(c['delta_s'])} | {_f(c.get('r'))} | {kr} |")
    L += ["", "## Accuracy gap change, original minus AAVE, compressed minus uncompressed (positive: the gap widens)", "",
          "| Model | Task | Condition | Gap change | Flips, AAVE minus original |", "|---|---|---|---|---|"]
    for k, c in res["gap_change"].items():
        m, task, cond = k.split("|")
        L.append(f"| {m} | {task} | {cond} | {_f(c)} | {_f(res['flips'][k])} |")
    L += ["", "## Accuracy by model, form and condition (all accuracy tasks)", "",
          "| Model | Form | " + " | ".join(("U",) + tuple(cfg["redial"]["compressors"]) + ("R",)) + " |",
          "|---|---|" + "---|" * (1 + len(cfg["redial"]["compressors"]) + 1)]
    for m in cfg["redial"]["models"]:
        for g in FORMS:
            cells = [res["accuracy"].get(f"{m}|all|{g}|{c}", {}) for c in ("U",) + tuple(cfg["redial"]["compressors"]) + ("R",)]
            L.append(f"| {m} | {FORM_NAME[g]} | " + " | ".join("n/a" if not c or c.get("estimate") is None
                                                                else f"{c['estimate']:.3f}" for c in cells) + " |")
    L += ["", "## Format failures and length stops (share of answers)", "",
          "| Model | Form | Condition | Answers | No tags | No answer | Length stops |", "|---|---|---|---|---|---|---|"]
    for k, v in res["format"].items():
        m, g, c = k.split("|")
        fm = (lambda x: "n/a" if x is None else f"{x:.2%}")
        L.append(f"| {m} | {FORM_NAME[g]} | {c} | {v['answers']} | {fm(v['no_tags'])} | {fm(v['no_answer'])} | {fm(v['length_stops'])} |")
    p = st.p("redial", "report", "redial_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
