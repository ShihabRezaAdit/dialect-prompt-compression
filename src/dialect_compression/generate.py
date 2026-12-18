"""Answer generation with vLLM. Runs in env-gen.

One GPU per job; one model per job. Prompts are deduplicated by their text, so the
Arm B prompt with the SAE question and no compression is served from the Arm A S-U
generation, as the plan states.

Run as GPU array tasks: ./run_main.sh gen-<experiment> (second plan record).
"""
from __future__ import annotations

import hashlib
import os
import time

from .config import model_path
from .score import extract_answer

SQUAD_TEMPLATE = (
    "Answer the question using a short span copied from the passage. Reply with the answer only.\n\n"
    "Passage: {PASSAGE}\n\n"
    "Question: {QUESTION}"
)


def squad_prompt(passage: str, question: str) -> str:
    return SQUAD_TEMPLATE.replace("{PASSAGE}", passage).replace("{QUESTION}", question)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _batch_invariant_on() -> str:
    """Check that the pinned vLLM knows VLLM_BATCH_INVARIANT and that it is on; stop otherwise."""
    import vllm
    import vllm.envs as envs

    try:
        on = bool(envs.VLLM_BATCH_INVARIANT)
    except AttributeError:
        raise SystemExit(f"vLLM {vllm.__version__} has no VLLM_BATCH_INVARIANT; see the change log fallback")
    if not on:
        raise SystemExit("VLLM_BATCH_INVARIANT is not active")
    return vllm.__version__


def load_llm(model_id: str, cfg):
    g = cfg["generate"]
    if g.get("batch_invariant"):
        # Outputs must not depend on how prompts are grouped into batches.
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm import LLM, SamplingParams  # env-gen only

    vllm_version = _batch_invariant_on() if g.get("batch_invariant") else None
    m = g["models"][model_id]
    path = model_path(m["repo"], m["revision"])
    llm = LLM(model=path, dtype=g["dtype"], max_model_len=g["max_model_len"],
              tensor_parallel_size=g["tensor_parallel_size"])
    sp = SamplingParams(temperature=g["temperature"], max_tokens=g["max_tokens"], seed=g["seed"])
    return llm, sp, {"model": model_id, "repo": m["repo"], "revision": m["revision"], "vllm_version": vllm_version,
                     "batch_invariant": bool(g.get("batch_invariant"))}


def run(prompts: list[dict], model_id: str, cfg, out_path=None, batch_size: int | None = None,
        reverse: bool = False, llm_bundle=None) -> list[dict]:
    """Answer each prompt (dict with a unique `pid` and `prompt`) with one model. Identical prompt texts
    are generated once. With `out_path`, rows are appended after every batch and prompts whose pid is
    already in the file are skipped, so a task cut off by the time limit can simply be resubmitted.
    `reverse` and `batch_size` change how prompts are grouped (setup check: two different batchings)."""
    import json

    llm, sp, meta = llm_bundle or load_llm(model_id, cfg)
    tok = llm.get_tokenizer()
    done = set()
    if out_path is not None and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("_meta"):
                    done.add(r["pid"])
    todo = [p for p in prompts if p["pid"] not in done]
    if reverse:
        todo = todo[::-1]
    bs = batch_size or cfg["generate"].get("batch_size", 512)
    rows: list[dict] = []
    t0 = time.perf_counter()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), bs):
        chunk = todo[i:i + bs]
        uniq: dict[str, str] = {}
        for p in chunk:
            uniq.setdefault(prompt_hash(p["prompt"]), p["prompt"])
        keys = list(uniq)
        outs = llm.chat([[{"role": "user", "content": uniq[k]}] for k in keys], sp, use_tqdm=False)
        res = {k: o.outputs[0] for k, o in zip(keys, outs)}
        batch_rows = []
        for p in chunk:
            k = prompt_hash(p["prompt"])
            c = res[k]
            batch_rows.append({**{x: p[x] for x in p if x != "prompt"}, "model": model_id, "prompt_hash": k,
                               "output": c.text, "answer": extract_answer(c.text), "finish_reason": c.finish_reason,
                               "length_stop": c.finish_reason == "length", "n_output_tokens": len(c.token_ids)})
        rows += batch_rows
        if out_path is not None:
            with out_path.open("a", encoding="utf-8") as f:
                for r in batch_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    secs = time.perf_counter() - t0
    probe = tok.apply_chat_template([{"role": "user", "content": "PROBE"}], tokenize=False, add_generation_prompt=True)
    meta_row = {"_meta": True, **meta, "prompts": len(todo), "skipped_done": len(done), "seconds": secs,
                "batch_size": bs, "reverse": reverse, "chat_template_probe": probe}
    if out_path is not None:
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(meta_row, ensure_ascii=False) + "\n")
    return rows + [meta_row]
