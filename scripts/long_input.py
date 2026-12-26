"""Long inputs: HotpotQA, distractor setting.

Data: HotpotQA distractor validation (HF hotpotqa/hotpot_qa, pinned revision), yes/no answers dropped, questions over any length
limit excluded (both before the draw), 2,000 drawn with default_rng(86). Each of the 10 paragraphs ("Title: sentences") and the
question are rendered into AAVE with rendering_audit's rules (titles and the gold answer unchanged). The prompt is passage_only's SQuAD prompt with the
10 paragraphs in dataset order, separated by blank lines.

Compression (saved code, unchanged): SC on each paragraph separately (sc_compress), RSC matched paragraph by paragraph; L1 and
L2 on the joined context, RL1 and R matched on the joined context; at 0.75, 0.5 and 0.33. LL (main-study settings, one joined
string, with the question) and RLL, RECOMP (recomp's rule) with RW and RS: 0.5 only. Models llama8b to gemma9b, 64 output tokens, greedy.

Confirmatory family (8 tests): SC minus RSC at 0.5, flip difference and gap change, llama8b to gemma9b; two-sided, Holm at 0.05, predicted
above zero; rule as in plan_record_heldout.md. Everything else exploratory.

Steps (run_main.sh long_input-*), each writing only under runs/long_input/ (runs/long_input_TRIAL/ with long_input_TRIAL=1, the
first 20 drawn questions):
  download           (env-gen, login node, internet)  the pinned parquet file into the HF cache
  measure            (env-gen, login node)  read-only: lengths and limits on the candidate set; writes nothing
  prepare            (env-gen, login node)  filter, exclusions, the draw and the render jobs (runs once; the plan must be committed)
  render <N> [task]  (env-render, CPU)       resumes
  render-collect     (env-gen)               usable rule (including the limits on the AAVE side) and the compression jobs
  compress <SC|L1|L2|LL|RE>[@rate] [n]  (GPU array of n; env-sc for SC, env-compress otherwise)  resumes
  prompts <s1|s2|s3> (env-stats)             random controls and prompts of one set (runs once per set)
  generate <set> <M> (env-gen, GPU)          resumes
  analyze            (env-stats)             whatever sets have answers
"""
import bisect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exploratory"))
import heldout as H  # noqa: E402
import length_matched_controls as RB  # noqa: E402
import further_analyses as RC  # noqa: E402

from dialect_compression import config as C  # noqa: E402
from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import stats as S  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.config import load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from dialect_compression.isolation import install_guard  # noqa: E402
from dialect_compression.score import answer_survives  # noqa: E402
from dialect_compression.study import Study, shard  # noqa: E402

DATA = {"repo": "hotpotqa/hotpot_qa", "revision": "1908d6afbbead072334abe2965f91bd2709910ab",
        "file": "distractor/validation-00000-of-00001.parquet"}
TRIAL = os.environ.get("long_input_TRIAL") == "1"
EXP = "long_input_TRIAL" if TRIAL else "long_input"
N_DRAW, N_TRIAL = 2000, 20
RATES = (0.75, 0.5, 0.33)
OUT_TOKENS = 64
MARGIN = 0.03                   # equivalence margin, +/-3 pp (flips) and +/-3 F1 points (gap), as in the main study
MAX_MODEL_LEN = 4096            # configs/main.yaml generate.max_model_len (checked at run time)
GPT2_WINDOW = 1024              # configs/main.yaml compress.sc_max_gpt2_tokens (checked at run time)
K_PARA, K_QUESTION, K_CONTEXT = 3_000_000, 3_500_000, 3_800_000   # rendering and random-deletion seeds (used by nothing else)
G_IDX = {"S": 0, "A": 1}
SETS = {   # condition -> (compressor output it is, or matched to; rate)
    "s1": [("SC", 0.5), ("RSC", 0.5)],
    "s2": [(c, r) for r in (0.75, 0.33) for c in ("SC", "RSC")],
    "s3": [(c, r) for r in RATES for c in ("L1", "RL1", "L2", "R")] + [("LL", 0.5), ("RLL", 0.5), ("RE", 0.5), ("RW", 0.5), ("RS", 0.5)],
}
CMPS = (("SC", "RSC"), ("L1", "RL1"), ("L2", "R"), ("LL", "RLL"), ("RE", "RW"), ("RE", "RS"))
FIXED = ("scripts/long_input.py", "scripts/heldout.py", "scripts/exploratory/saved_output_checks.py", "scripts/exploratory/length_matched_controls.py",
          "scripts/exploratory/further_analyses.py", "scripts/exploratory/further_analyses_recomp_remedy.py")
PLAN = "plan_record_long_input.md"
SECTIONS = H.SECTIONS


# ---------------------------------------------------------------- the plan is fixed

def state(cfg) -> dict:
    return {"scripts": {f: C.sha256_text((C.ROOT / f).read_text(encoding="utf-8").replace("\r\n", "\n")) for f in FIXED},
            "package": {p.name: C.sha256_text(p.read_text(encoding="utf-8").replace("\r\n", "\n")) for p in sorted(C.PKG_DIR.glob("*.py"))},
            "config": {k: C.stable_hash(cfg[k]) for k in SECTIONS}}


def verify(cfg, committed: bool = False) -> None:
    f = cfg.path("plan_record_dir", PLAN)
    if not f.exists():
        raise SystemExit(f"{f} missing")
    a, b = H.recorded(f), json.loads(json.dumps(state(cfg)))
    if a != b:
        bad = [f"{k}:{x}" for k in b for x in set(a.get(k, {})) | set(b[k]) if a.get(k, {}).get(x) != b[k].get(x)]
        raise SystemExit(f"the long-input plan is fixed, but these differ from {PLAN}: {bad}")
    if cfg["generate"]["max_model_len"] != MAX_MODEL_LEN or cfg["compress"]["sc_max_gpt2_tokens"] != GPT2_WINDOW:
        raise SystemExit("configs/main.yaml limits differ from the plan's")
    if committed:
        for cmd in (["git", "ls-files", "--error-unmatch", str(f)], ["git", "diff", "--quiet", "HEAD", "--", str(f)]):
            if subprocess.run(cmd, cwd=C.ROOT, capture_output=True).returncode != 0:
                raise SystemExit(f"plan_record/{PLAN} must be committed, without later edits, before the long-input experiment starts")


# ---------------------------------------------------------------- data

def data_file(revision: str = DATA["revision"]) -> Path:
    """The pinned parquet file from the HF cache; stops on any other revision or a missing file."""
    if revision != DATA["revision"]:
        raise SystemExit(f"HotpotQA revision {revision} is not the pinned {DATA['revision']}")
    from huggingface_hub import hf_hub_download

    try:
        p = Path(hf_hub_download(DATA["repo"], DATA["file"], repo_type="dataset", revision=revision))
    except Exception as e:  # noqa: BLE001 - offline and not cached, or not found
        raise SystemExit(f"HotpotQA file missing ({type(e).__name__}: {e}); run ./run_main.sh long_input-download on the login node")
    if revision not in str(p) or not p.exists():
        raise SystemExit(f"{p} is not the pinned revision {revision}")
    return p


def load_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=["id", "question", "answer", "type", "level", "supporting_facts", "context"]).to_pylist()


def is_yes_no(answer: str) -> bool:
    return answer.strip().lower() in ("yes", "no")


def paragraphs(row: dict) -> list[dict]:
    ctx = row["context"]
    return [{"title": t, "text": " ".join(s.strip() for s in sents if s.strip())} for t, sents in zip(ctx["title"], ctx["sentences"])]


def unit(title: str, text: str) -> str:
    return f"{title}: {text}"


def context(units: list[str]) -> str:
    return "\n\n".join(units)


def prompt(units: list[str], question: str) -> str:
    from dialect_compression.generate import squad_prompt

    return squad_prompt(context(units), question)


def draw(eligible: list[dict], n: int) -> list[dict]:
    """n of the eligible rows (split order), drawn without replacement with default_rng(86), kept in split order."""
    if len(eligible) < n:
        raise SystemExit(f"only {len(eligible)} eligible questions, the plan draws {n}")
    idx = sorted(np.random.default_rng(86).choice(len(eligible), size=n, replace=False).tolist())
    return [eligible[i] for i in idx]


def chat_tokens(tok, text: str) -> int:
    """Tokens of the chat prompt the model receives (one user message, generation prompt added). The template is rendered as
    text and then tokenized, because apply_chat_template(tokenize=True) returns a dict of two lists in some transformers versions
    (correction, 12 December 2026: counting its keys gave 2 for every prompt)."""
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    n = len(tok(s, add_special_tokens=False)["input_ids"])
    if n < len(text.split()) // 4:
        raise SystemExit(f"chat prompt of {len(text.split())} words counted as {n} tokens; check the tokenizer")
    return n


class Limits:
    """Token counts against every limit of the plan: each model's chat prompt + 64 output tokens <= max_model_len, each paragraph
    <= GPT-2's window (+1 as sc_compress counts), the context (and, for LongLLMLingua, the question) <= Llama-2's window."""

    def __init__(self, cfg):
        from transformers import AutoConfig, AutoTokenizer

        mp = lambda d: C.model_path(d["repo"], d["revision"])   # noqa: E731
        self.models = {m: AutoTokenizer.from_pretrained(mp(cfg["generate"]["models"][m])) for m in cfg["generate"]["main_models"]}
        self.gpt2 = AutoTokenizer.from_pretrained(mp(cfg["compress"]["models"]["gpt2"]))
        lp = mp(cfg["compress"]["models"]["llama2"])
        self.llama2, self.llama2_window = AutoTokenizer.from_pretrained(lp), AutoConfig.from_pretrained(lp).max_position_embeddings

    def measure(self, units: list[str], question: str) -> dict:
        p = prompt(units, question)
        out = {f"prompt_{m}": chat_tokens(t, p) for m, t in self.models.items()}
        out["paragraph_gpt2_max"] = max(len(self.gpt2(u, add_special_tokens=False)["input_ids"]) + 1 for u in units)
        out["context_llama2"] = len(self.llama2(context(units) + "\n\n" + question, add_special_tokens=False)["input_ids"])
        return out

    def over(self, m: dict) -> list[str]:
        bad = [k for k, v in m.items() if k.startswith("prompt_") and v + OUT_TOKENS > MAX_MODEL_LEN]
        if m["paragraph_gpt2_max"] > GPT2_WINDOW:
            bad.append("paragraph_gpt2")
        if m["context_llama2"] > self.llama2_window:
            bad.append("context_llama2")
        return bad


def candidates(rows: list[dict]) -> tuple[list[dict], int]:
    keep = [r for r in rows if not is_yes_no(r["answer"])]
    return keep, len(rows) - len(keep)


def step_measure(st, cfg) -> None:
    rows = load_rows(data_file())
    cand, yn = candidates(rows)
    lim = Limits(cfg)
    ms = [lim.measure([unit(p["title"], p["text"]) for p in paragraphs(r)], r["question"]) for r in cand]
    print(f"[long_input] {len(rows)} questions; yes/no dropped {yn}; candidates {len(cand)}; Llama-2 window {lim.llama2_window}")
    for k in ms[0]:
        v = np.array([m[k] for m in ms])
        lim_k = (MAX_MODEL_LEN - OUT_TOKENS) if k.startswith("prompt_") else GPT2_WINDOW if k == "paragraph_gpt2_max" else lim.llama2_window
        print(f"  {k}: min {v.min()}, median {int(np.median(v))}, max {v.max()}; over its limit ({lim_k}): {(v > lim_k).sum()} ({100 * (v > lim_k).mean():.1f}%)")
    print(f"  excluded by any limit: {sum(bool(lim.over(m)) for m in ms)} of {len(ms)}")


def step_download(st, cfg) -> None:
    import hashlib

    p = data_file()
    print(f"[long_input] {DATA['repo']} {DATA['file']} at {DATA['revision']} -> {p} ({p.stat().st_size} bytes, SHA-256 {hashlib.sha256(p.read_bytes()).hexdigest()})")


def step_prepare(st, cfg) -> None:
    verify(cfg, committed=True)
    f = st.p(EXP, "items.json")
    if f.exists():
        raise SystemExit(f"{f} exists; the draw runs once")
    rows = load_rows(data_file())
    cand, yn = candidates(rows)
    lim = Limits(cfg)
    elig, excluded = [], {}
    for r in cand:
        m = lim.measure([unit(p["title"], p["text"]) for p in paragraphs(r)], r["question"])
        bad = lim.over(m)
        for b in bad:
            excluded[b] = excluded.get(b, 0) + 1
        if not bad:
            elig.append(r)
    drawn = draw(elig, N_DRAW)[:N_TRIAL] if TRIAL else draw(elig, N_DRAW)
    items = {"questions": [{"pos": i, "id": r["id"], "question": r["question"], "answers": [r["answer"]], "type": r["type"], "level": r["level"],
                            "gold_titles": sorted(set(r["supporting_facts"]["title"])), "paragraphs": paragraphs(r)} for i, r in enumerate(drawn)]}
    items["checksum"] = C.sha256_text(json.dumps([q["id"] for q in items["questions"]]))
    write_json(f, items)
    jobs = render_jobs(items, cfg)
    write_jsonl(st.p(EXP, "render", "jobs.jsonl"), jobs)
    info = {"questions": len(rows), "yes_no_dropped": yn, "candidates": len(cand), "excluded_by_limit": len(cand) - len(elig),
            "excluded_by_rule": excluded, "eligible": len(elig), "drawn": len(drawn), "render_jobs": len(jobs), "trial": TRIAL}
    write_json(st.p(EXP, "results", "prepare.json"), info)
    print(f"[long_input] {info}")


def render_jobs(items: dict, cfg) -> list[dict]:
    cls = cfg["render"]["dialects"]["A"]
    base = {"dialect": "A", "dialect_class": cls}
    out = []
    for q in items["questions"]:
        out += [{"job_id": f"paragraph:{q['pos']}:{j}:A", "kind": "passage", "pos": q["pos"], "para": j, "k": K_PARA + 20 * q["pos"] + j, **base, "text": p["text"]}
                for j, p in enumerate(q["paragraphs"])]
        out.append({"job_id": f"question:{q['pos']}:A", "kind": "question", "pos": q["pos"], "k": K_QUESTION + q["pos"], **base, "text": q["question"]})
    return out


def step_render(st, cfg, task: int, n: int) -> None:
    from dialect_compression.render import disabled_for, make_dialect, render_job

    verify(cfg)
    f = st.p(EXP, "render", "shards", f"shard_{task:03d}.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["job_id"] for r in read_jsonl(f)} if f.exists() else set()
    jobs = [j for j in shard(read_jsonl(st.p(EXP, "render", "jobs.jsonl")), task, n) if j["job_id"] not in done]
    bad = 0
    if jobs:
        cls = jobs[0]["dialect_class"]
        d = make_dialect(cls, cfg["render"]["morphosyntax"], disabled_for(cfg, cls))
        with f.open("a", encoding="utf-8") as h:
            for j in jobs:
                r = {k: j[k] for k in ("job_id", "kind", "pos", "k", "dialect")} | render_job(d, j, cfg["render"])
                bad += not r["ok"]
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
                h.flush()
    print(f"[long_input] render task {task}/{n}: {len(jobs)} texts, {bad} not usable, {len(done)} already done")


# ---------------------------------------------------------------- usable rule and compression jobs

def aave_units(q: dict, rows: dict) -> list[str] | None:
    out = []
    for j, p in enumerate(q["paragraphs"]):
        r = rows.get(f"paragraph:{q['pos']}:{j}:A")
        if not r or not r.get("ok"):
            return None
        out.append(unit(p["title"], r["text"]))
    return out


def usable(q: dict, rows: dict) -> tuple[list[str], str] | None:
    """AAVE units and question, or None: every paragraph and the question rendered, and a gold answer in the AAVE context."""
    units, qr = aave_units(q, rows), rows.get(f"question:{q['pos']}:A")
    if units is None or not qr or not qr.get("ok") or not answer_survives(q["answers"], context(units)):
        return None
    return units, qr["text"]


def sae_units(q: dict) -> list[str]:
    return [unit(p["title"], p["text"]) for p in q["paragraphs"]]


def step_render_collect(st, cfg) -> None:
    verify(cfg)
    rows = {r["job_id"]: r for f in sorted(st.p(EXP, "render", "shards").glob("shard_*.jsonl")) for r in read_jsonl(f)}
    miss = [j["job_id"] for j in read_jsonl(st.p(EXP, "render", "jobs.jsonl")) if j["job_id"] not in rows]
    if miss:
        raise SystemExit(f"{len(miss)} renderings missing, e.g. {miss[:3]}; re-run the render step (it resumes)")
    write_json(st.p(EXP, "render", "rendered.json"), rows)
    items = read_json(st.p(EXP, "items.json"))
    lim = Limits(cfg)
    texts, reasons = {}, {"rendering": 0, "answer_lost": 0, "limit": 0}
    for q in items["questions"]:
        if aave_units(q, rows) is None or not rows.get(f"question:{q['pos']}:A", {}).get("ok"):
            reasons["rendering"] += 1
            continue
        u = usable(q, rows)
        if u is None:
            reasons["answer_lost"] += 1
            continue
        if lim.over(lim.measure(*u)):
            reasons["limit"] += 1
            continue
        texts[q["pos"]] = {"S": {"units": sae_units(q), "question": q["question"]}, "A": {"units": u[0], "question": u[1]}}
    write_json(st.p(EXP, "texts.json"), {str(k): v for k, v in texts.items()})
    jobs = {"SC": [], "CTX": [], "LL": []}
    for pos, t in texts.items():
        for g in "SA":
            for j, u in enumerate(t[g]["units"]):
                for r in RATES:
                    jobs["SC"].append({"job_id": f"para:{pos}:{j}:{g}:SC:{r}", "corpus": "hotpot", "pos": pos, "para": j, "rendering": g, "compressor": "SC", "rho": r,
                                       "text": u, "k_text": K_PARA + 20 * pos + j})
            ctx = context(t[g]["units"])
            for c in ("L1", "L2"):
                for r in RATES:
                    jobs["CTX"].append({"job_id": f"ctx:{pos}:{g}:{c}:{r}", "corpus": "hotpot", "pos": pos, "rendering": g, "compressor": c, "rho": r, "text": ctx, "k_text": K_CONTEXT + pos})
            jobs["LL"].append({"job_id": f"ctx:{pos}:{g}:LL:0.5", "corpus": "hotpot", "pos": pos, "rendering": g, "compressor": "LL", "rho": 0.5, "text": ctx,
                               "question_text": t[g]["question"], "k_text": K_CONTEXT + pos})
    for k, v in jobs.items():
        write_jsonl(st.p(EXP, "compress", f"jobs_{k}.jsonl"), v)
    info = {"drawn": len(items["questions"]), "usable": len(texts), "unusable": reasons, "jobs": {k: len(v) for k, v in jobs.items()}}
    write_json(st.p(EXP, "results", "rendering.json"), info)
    print(f"[long_input] {info}")


# ---------------------------------------------------------------- compression (saved compressor code, unchanged)

def step_compress(st, cfg, which: str, task: int = 0, n: int = 1) -> None:
    """which = SC, L1, L2, LL or RE, optionally with one keep rate (SC@0.5)."""
    from dialect_compression.compress import run_jobs

    verify(cfg)
    comp, _, rate = which.partition("@")
    if comp == "RE":
        return step_recomp_score(st, cfg)
    src = {"SC": "SC", "L1": "CTX", "L2": "CTX", "LL": "LL"}[comp]
    f = st.p(EXP, "compress", comp, f"shard_{rate or 'all'}_{task:03d}.jsonl")
    done = {r["job_id"] for g in st.p(EXP, "compress", comp).glob("shard_*.jsonl") for r in read_jsonl(g)} if st.p(EXP, "compress", comp).exists() else set()
    jobs = [j for j in read_jsonl(st.p(EXP, "compress", f"jobs_{src}.jsonl")) if j["compressor"] == comp and (not rate or j["rho"] == float(rate))]
    jobs = [j for j in shard(jobs, task, n) if j["job_id"] not in done]
    f.parent.mkdir(parents=True, exist_ok=True)
    k = 0
    for i in range(0, len(jobs), 200):          # rows are appended in blocks, so a cut-off task resumes
        rows = run_jobs(jobs[i:i + 200], comp, cfg)
        with f.open("a", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        k += len(rows)
    print(f"[long_input] {comp} task {task}/{n}: {k} texts compressed, {len(done)} already done")


def recomp_sentences(text: str, split) -> list[str]:
    s = [text[a:b] for a, b in split(text)]
    if len(sv.tokens(" ".join(s))) != len(sv.tokens(text)):
        raise SystemExit("RECOMP: the sentences do not hold all the words of the context")
    return s


def step_recomp_score(st, cfg) -> None:
    import further_analyses_recomp_remedy as RECOMP
    import torch
    from transformers import AutoModel, AutoTokenizer

    split = RECOMP.punkt()
    path = C.model_path(RECOMP.RECOMP["repo"], RECOMP.RECOMP["revision"])
    tok, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).to("cuda").eval()
    texts = read_json(st.p(EXP, "texts.json"))
    f = st.p(EXP, "compress", "RE_scores.jsonl")
    done = {(r["pos"], r["rendering"]) for r in read_jsonl(f)} if f.exists() else set()

    def rows():
        for pos, t in texts.items():
            for g in "SA":
                if (int(pos), g) in done:
                    continue
                sents = recomp_sentences(context(t[g]["units"]), split)
                x = tok([t[g]["question"]] + sents, padding=True, truncation=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    h, mask = model(**x)[0], x["attention_mask"]
                e = h.masked_fill(~mask[..., None].bool(), 0.0).sum(dim=1) / mask.sum(dim=1)[..., None]
                yield {"pos": int(pos), "rendering": g, "sentences": sents, "scores": (e[1:] @ e[0]).float().cpu().tolist()}
    print(f"[long_input] RECOMP: {RECOMP.append_rows(f, rows())} contexts scored, {len(done)} already done")


def compressed(st, comp: str) -> dict:
    return {r["job_id"]: r for f in sorted(st.p(EXP, "compress", comp).glob("shard_*.jsonl")) for r in read_jsonl(f)}


def join_paragraphs(rows: dict, pos: int, g: str, cond: str, r: float, n_para: int) -> str | None:
    parts = [(rows.get(f"para:{pos}:{j}:{g}:{cond}:{r}") or {}).get("compressed") for j in range(n_para)]
    return None if any(p is None for p in parts) else context(parts)


# ---------------------------------------------------------------- random controls and prompts

def set_texts(st, cfg, name: str) -> dict:
    """(pos, rendering, condition label) -> compressed context, for one set; builds its random controls."""
    import further_analyses_recomp_remedy as RECOMP
    from dialect_compression.compress import random_delete

    texts = {int(k): v for k, v in read_json(st.p(EXP, "texts.json")).items()}
    out, checks = {}, {}
    if name in ("s1", "s2"):
        sc = compressed(st, "SC")
        rates = sorted({r for _, r in SETS[name]})
        jobs = [j for j in read_jsonl(st.p(EXP, "compress", "jobs_SC.jsonl")) if j["rho"] in rates]
        miss = [j["job_id"] for j in jobs if j["job_id"] not in sc]
        if miss:
            raise SystemExit(f"{len(miss)} SC paragraph compressions missing, e.g. {miss[:3]}")
        rnd = RB.matched_random([{**j, "job_id": j["job_id"].replace(":SC:", ":RSC:"), "compressor": "RSC", "match_key": j["job_id"]} for j in jobs], sc, False)
        checks["RSC"] = RB.keep_check(rnd, sc)
        RC.require_equal_counts("RSC, paragraph by paragraph", checks["RSC"])
        allp = {**sc, **{r["job_id"]: r for r in rnd}}
        for pos, t in texts.items():
            for g in "SA":
                for c, r in SETS[name]:
                    out[(pos, g, f"{c}@{r}")] = join_paragraphs(allp, pos, g, c, r, len(t[g]["units"]))
    else:
        ctx = {**compressed(st, "L1"), **compressed(st, "L2"), **compressed(st, "LL")}
        jobs = read_jsonl(st.p(EXP, "compress", "jobs_CTX.jsonl")) + read_jsonl(st.p(EXP, "compress", "jobs_LL.jsonl"))
        miss = [j["job_id"] for j in jobs if j["job_id"] not in ctx]
        if miss:
            raise SystemExit(f"{len(miss)} context compressions missing, e.g. {miss[:3]}")
        for cond, ref in (("RL1", "L1"), ("R", "L2"), ("RLL", "LL")):
            rj = [{**j, "job_id": j["job_id"].replace(f":{ref}:", f":{cond}:"), "compressor": cond, "match_key": j["job_id"]} for j in jobs if j["compressor"] == ref]
            rnd = RB.matched_random(rj, ctx, False)
            checks[cond] = RB.keep_check(rnd, ctx)
            RC.require_equal_counts(cond, checks[cond])
            ctx.update({r["job_id"]: r for r in rnd})
        scores = {(r["pos"], r["rendering"]): r for r in read_jsonl(st.p(EXP, "compress", "RE_scores.jsonl"))}
        for pos, t in texts.items():
            for g in "SA":
                for c, r in SETS[name]:
                    if c in ("RE", "RW", "RS"):
                        continue
                    out[(pos, g, f"{c}@{r}")] = (ctx.get(f"ctx:{pos}:{g}:{c}:{r}") or {}).get("compressed")
                s = scores.get((pos, g))
                if s is None or len(s["scores"]) != len(s["sentences"]):
                    raise SystemExit(f"RECOMP scores missing for {pos} {g}; re-run compress RE")
                ss, nw = s["sentences"], [len(sv.tokens(x)) for x in s["sentences"]]
                pick = RECOMP.recomp_select(s["scores"], nw)
                k = sum(nw[i] for i in pick)
                rs = RECOMP.closest_prefix(np.random.default_rng([86, 9, pos, G_IDX[g]]).permutation(len(ss)).tolist(), nw, k)
                out[(pos, g, "RE@0.5")] = " ".join(ss[i] for i in pick)
                out[(pos, g, "RW@0.5")] = random_delete(context(t[g]["units"]), k, K_CONTEXT + pos, g)
                out[(pos, g, "RS@0.5")] = " ".join(ss[i] for i in rs)
                if len(sv.tokens(out[(pos, g, "RW@0.5")])) != k:
                    raise SystemExit(f"RW for {pos} {g} does not keep RECOMP's number of words")
    write_json(st.p(EXP, "results", f"controls_{name}.json"), checks)
    return out


def step_prompts(st, cfg, name: str) -> None:
    verify(cfg)
    f = st.p(EXP, f"prompts_{name}.jsonl")
    if f.exists():
        raise SystemExit(f"{f} exists; prompts are built once per set")
    texts = {int(k): v for k, v in read_json(st.p(EXP, "texts.json")).items()}
    tx = set_texts(st, cfg, name)
    write_jsonl(st.p(EXP, "compress", f"texts_{name}.jsonl"), [{"pos": p, "rendering": g, "condition": c, "text": v} for (p, g, c), v in tx.items()])
    from dialect_compression.generate import squad_prompt

    pr = []
    for pos, t in texts.items():
        for g in "SA":
            conds = [("U", context(t[g]["units"]))] if name == "s1" else []
            conds += [(c, tx[(pos, g, c)]) for c in sorted({k[2] for k in tx if k[0] == pos and k[1] == g})]
            for c, v in conds:
                if v is not None:
                    pr.append({"pid": f"{EXP}_{name}:{pos}:{g}:{c}", "qpos": pos, "ppos": pos, "rendering": g, "condition": c, "prompt": squad_prompt(v, t[g]["question"])})
    write_jsonl(f, pr)
    print(f"[long_input] {name}: {len(pr)} prompts per model; missing texts {sum(v is None for v in tx.values())}")


def step_generate(st, cfg, name: str, model: str, n: int = 1) -> None:
    from dialect_compression.generate import run

    verify(cfg)
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(EXP, f"prompts_{name}.jsonl")), i, n), model, cfg, out_path=st.p(EXP, "gen", name, model, f"shard_{i:03d}.jsonl"))
    print(f"[long_input] {name} {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- analysis

def cell90(values: dict, B: int, seed: int) -> dict:
    """Mean over questions (each its own cluster) with 95% and 90% intervals and a two-sided bootstrap p."""
    if not values:
        return {"n": 0}
    qmap = {k: k for k in values}
    sums, counts = M.cluster_sums(values, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "ci90": S.percentile_ci(draws, 0.90), "p": S.bootstrap_p(draws), "n": int(counts.sum())}


def para_bounds(units: list[str]) -> list[int]:
    """Token index at which each unit starts in the joined context."""
    toks = sv.tokens(context(units))
    starts, pos = [], 0
    for u in units:
        starts.append(pos)
        pos += len(sv.tokens(u))
    if pos != len(toks):
        raise SystemExit("paragraph token bounds do not add up to the context")
    return starts


def survival_split(sae_units: list[str], aave_units: list[str], cs: str, ca: str, gold: set) -> dict:
    """Survival difference over all replaced spans, and over those in gold paragraphs and in distractors."""
    st_, dt_ = sv.tokens(context(sae_units)), sv.tokens(context(aave_units))
    ops = sv.diff_ops(st_, dt_)
    s_status, d_status = sv.word_survival(st_, sv.tokens(cs)), sv.word_survival(dt_, sv.tokens(ca))
    starts = para_bounds(aave_units)
    out = {"all": sv.paired_span_delta(ops, s_status, d_status, False)}
    for name, keep in (("gold", True), ("distractor", False)):
        sub = [o for o in ops if o.tag != "replace" or ((bisect.bisect_right(starts, o.j1) - 1) in gold) == keep]
        out[name] = sv.paired_span_delta(sub, s_status, d_status, False)
    return out


def verdict(n: int) -> str:
    return H.verdict(n)


def step_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    margin = MARGIN
    models = cfg["generate"]["main_models"]
    items = read_json(st.p(EXP, "items.json"))
    texts = {int(k): v for k, v in read_json(st.p(EXP, "texts.json")).items()}
    qs = [q for q in items["questions"] if q["pos"] in texts]
    gold = {q["pos"]: {j for j, p in enumerate(q["paragraphs"]) if p["title"] in set(q["gold_titles"])} for q in qs}
    res = {"status": "SC minus RSC at 0.5 is confirmatory (8 tests); everything else exploratory", "rendering": read_json(st.p(EXP, "results", "rendering.json")),
           "prepare": read_json(st.p(EXP, "results", "prepare.json")), "sets": {}, "survival": {}, "cells": {}}
    ans = {m: {} for m in models}
    for name in SETS:
        for m in models:
            if st.p(EXP, "gen", name, m).exists():
                a = RC.new_answers(st, EXP, name, m)
                ans[m].update(a)
                res["sets"].setdefault(name, []).append(m)
    tx = {}
    for name in SETS:
        f = st.p(EXP, "compress", f"texts_{name}.jsonl")
        if f.exists():
            tx.update({(r["pos"], r["rendering"], r["condition"]): r["text"] for r in read_jsonl(f)})
    for c in sorted({k[2] for k in tx}):
        vals = {k: [] for k in ("all", "gold", "distractor")}
        for q in qs:
            cs, ca = tx.get((q["pos"], "S", c)), tx.get((q["pos"], "A", c))
            if cs is None or ca is None:
                continue
            sp = survival_split(texts[q["pos"]]["S"]["units"], texts[q["pos"]]["A"]["units"], cs, ca, gold[q["pos"]])
            for k, v in sp.items():
                if v is not None:
                    vals[k].append((q["pos"], v))
        res["survival"][c] = {k: {kk: vv for kk, vv in cell90(dict(v), B, seed).items() if kk != "p"} for k, v in vals.items()}
    conds = sorted({k[2] for a in ans.values() for k in a if k[2] != "U"})
    for m in models:
        a = ans[m]
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, "A", c) for c in conds}
            for c in conds:
                res["cells"][f"{name}|{m}|{c}"] = {k: v for k, v in cell90(it[c], B, seed).items() if k != "p"}
            for c, rc in CMPS:
                for r in RATES:
                    x, y = f"{c}@{r}", f"{rc}@{r}"
                    if it.get(x) and it.get(y):
                        d = {q: it[x][q] - it[y][q] for q in sorted(set(it[x]) & set(it[y]))}
                        res["cells"][f"{name}|{m}|{x}-{y}"] = cell90(d, B, seed)
    fam = {f"{k}|{m}": res["cells"].get(f"{k}|{m}|SC@0.5-RSC@0.5") for k in ("phi", "gamma") for m in models}
    if all(fam.values()) and len(fam) == 8:
        h = S.holm({k: v["p"] for k, v in fam.items()}, cfg["stats"]["alpha"])
        for k, v in fam.items():
            v["holm"] = h[k]
            v["supports"] = bool(h[k]["reject"] and v["estimate"] > 0)
            v["against"] = bool(h[k]["reject"] and v["estimate"] < 0)
            v["equivalent"] = bool(not h[k]["reject"] and -margin < v["ci90"][0] and v["ci90"][1] < margin)
        res["family"] = {"tests": fam, "verdict": {n: verdict(sum(fam[f"{n}|{m}"]["supports"] for m in models)) for n in ("phi", "gamma")}}
    else:
        res["family"] = {"status": "not all eight tests have answers yet", "available": [k for k, v in fam.items() if v]}
    for k, v in res["cells"].items():   # exploratory cells carry no p-value
        if not k.endswith("SC@0.5-RSC@0.5"):
            v.pop("p", None)
    write_json(st.p(EXP, "results", "long_input.json"), res)
    report(st, cfg, res, models)


def report(st, cfg, res, models) -> None:
    L = ["# Long inputs: HotpotQA distractor", "", f"Plan: plan_record/{PLAN}. Config SHA-256: `{cfg.hash}`. Prepare: {res['prepare']}. Rendering: {res['rendering']}. "
         f"Sets with answers: {res['sets']}.", ""]
    fam = res["family"]
    if "tests" in fam:
        L += ["## Confirmatory family: SC minus RSC at 0.5", ""] + [f"- {k}: **{v}**" for k, v in fam["verdict"].items()] + [""]
        L += RC.table(["Test", "Estimate", "90% interval", "p", "Holm p", "supports", "against", "equivalent"],
                      [[k, RB.fmt(v), str(v["ci90"]), f"{v['p']:.4f}", f"{v['holm']['p_holm']:.4f}", v["supports"], v["against"], v["equivalent"]] for k, v in fam["tests"].items()])
    else:
        L += [f"Confirmatory family: {fam['status']} ({fam['available']}).", ""]
    L += ["## Survival difference (exploratory): all replaced spans, gold paragraphs, distractors", ""]
    L += RC.table(["Condition", "all", "gold", "distractor"], [[c, *(RB.fmt(v[k]) for k in ("all", "gold", "distractor"))] for c, v in res["survival"].items()])
    L += ["## Flip difference and gap change (exploratory except the family above)", ""]
    L += RC.table(["Cell", "Estimate"], [[k, RB.fmt(v)] for k, v in res["cells"].items()])
    p = st.p(EXP, "report", f"{EXP}_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[long_input] report -> {p}")


STEPS = {"download": step_download, "measure": step_measure, "prepare": step_prepare, "render-collect": step_render_collect, "analyze": step_analyze}


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    if a == ["state"]:
        print(json.dumps(state(cfg), indent=1, sort_keys=True))
        return
    install_guard(cfg)
    st = Study(cfg)
    if len(a) == 1 and a[0] in STEPS:
        STEPS[a[0]](st, cfg)
    elif a[:1] == ["render"] and len(a) in (2, 3):
        step_render(st, cfg, int(a[2]) if len(a) == 3 else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")), int(a[1]))
    elif a[:1] == ["compress"] and len(a) in (2, 3):
        step_compress(st, cfg, a[1], int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")), int(a[2]) if len(a) == 3 else 1)
    elif a[:1] == ["prompts"] and len(a) == 2 and a[1] in SETS:
        step_prompts(st, cfg, a[1])
    elif a[:1] == ["generate"] and len(a) in (3, 4) and a[1] in SETS:
        step_generate(st, cfg, a[1], a[2], int(a[3]) if len(a) == 4 else 1)
    else:
        raise SystemExit("usage: long_input.py download | measure | prepare | render <N> [task] | render-collect | compress <SC|L1|L2|LL|RE>[@rate] [n] | "
                         "prompts <s1|s2|s3> | generate <set> <M> [n] | analyze | state")


if __name__ == "__main__":
    sys.exit(main())
