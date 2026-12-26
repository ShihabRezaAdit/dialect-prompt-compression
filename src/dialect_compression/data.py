"""Dataset loading, count checks and the study's fixed samples.

All sampling uses NumPy's default_rng(86). Each sample starts from a fresh generator, except the
set-aside SQuAD sample, whose paragraph and question shuffles share one generator.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np

SEED = 86


# ---------------------------------------------------------------- SQuAD

def squad_paragraphs(records) -> list[dict]:
    """Group SQuAD rows into paragraphs numbered by first appearance.

    `records` is an iterable of dicts with keys id, title, context, question, answers
    (the Hugging Face `rajpurkar/squad` schema). A paragraph is a unique (title, context).
    Questions keep split order.
    """
    index: dict[tuple[str, str], int] = {}
    paras: list[dict] = []
    for r in records:
        key = (r["title"], r["context"])
        if key not in index:
            index[key] = len(paras)
            paras.append({"pnum": len(paras), "title": r["title"], "context": r["context"], "questions": []})
        answers = r["answers"]["text"] if isinstance(r["answers"], dict) else r["answers"]
        paras[index[key]]["questions"].append(
            {"qid": r["id"], "question": r["question"], "answers": list(answers)}
        )
    return paras


def load_squad(cfg: dict, split: str | None = None) -> list[dict]:
    """Load SQuAD v1.1 at the pinned revision (HF cache) and check the question count."""
    from datasets import load_dataset  # imported here so tests do not need `datasets`

    c = cfg["data"]["squad"]
    split = split or c["split"]
    ds = load_dataset(c["repo"], c["config"], revision=c["revision"], split=split)
    paras = squad_paragraphs(ds)
    n_q = sum(len(p["questions"]) for p in paras)
    expected = c["expected_questions"] if split == c["split"] else None
    if split == "validation":
        expected = 10570
        if len(paras) != 2067 or len({p["title"] for p in paras}) != 48:
            raise SystemExit(f"SQuAD validation: expected 2,067 paragraphs in 48 articles, got {len(paras)}")
    if expected is not None and n_q != expected:
        raise SystemExit(f"SQuAD {split}: expected {expected} questions, got {n_q}")
    return paras


def set_aside_sample(paras: list[dict], n_paragraphs: int = 300, q_per_par: int = 2,
                 n_trial: int = 10) -> dict:
    """Set-aside SQuAD sample: paragraphs that are not used in any analysis.

    Paragraphs with at least two questions are shuffled with default_rng(86); the first 300 and the next
    10 (positions 300 to 309) are set aside. Within each of them its question IDs are shuffled with the
    same generator and the first two kept. Later samples continue from this shuffle.
    """
    rng = np.random.default_rng(SEED)
    eligible = [p for p in paras if len(p["questions"]) >= q_per_par]
    order = rng.permutation(len(eligible))
    chosen = [eligible[i] for i in order[: n_paragraphs + n_trial]]

    def take(par_list, q_rng):
        out_p, out_q = [], []
        for pos, p in enumerate(par_list):
            qperm = q_rng.permutation(len(p["questions"]))
            qs = [p["questions"][i] for i in qperm[:q_per_par]]
            out_p.append({"pos": pos, "pnum": p["pnum"], "title": p["title"], "context": p["context"],
                          "qids": [q["qid"] for q in qs]})
            for j, q in enumerate(qs):
                out_q.append({"pos": pos * q_per_par + j, "ppos": pos, "pnum": p["pnum"], **q})
        return out_p, out_q

    set_aside_p, set_aside_q = take(chosen[:n_paragraphs], rng)
    trial_p, trial_q = take(chosen[n_paragraphs:], rng)
    return {"passages": set_aside_p, "questions": set_aside_q,
            "trial_passages": trial_p, "trial_questions": trial_q}


# ---------------------------------------------------------------- REAL-AAE

def read_real_aae(path: str | Path, cfg: dict) -> list[dict]:
    """Read the REAL-AAE CSV and check row count and the two text columns (checked at download)."""
    c = cfg["data"]["real_aae"]
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != c["expected_rows"]:
        raise ValueError(f"REAL-AAE: expected {c['expected_rows']} rows, got {len(rows)}")
    for col in c["text_columns"]:
        if col not in rows[0]:
            raise ValueError(f"REAL-AAE: column {col} missing")
        empty = sum(1 for r in rows if not (r.get(col) or "").strip())
        if empty:
            raise ValueError(f"REAL-AAE: {empty} rows with empty {col}")
    return rows


def real_aae_sample(n_rows: int, first: int, last: int) -> list[int]:
    """0-based CSV row indices of shuffle positions first..last (1-based, inclusive)."""
    perm = np.random.default_rng(SEED).permutation(n_rows)
    return [int(i) for i in perm[first - 1: last]]


# ---------------------------------------------------------------- UD-TwitterAAE fallback

# ---------------------------------------------------------------- download (login node, internet)

def _fetch(url: str, dest: Path) -> int:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # The REAL-AAE host answers Python's default user agent with 403 Forbidden,
    # while a browser-style user agent gets the file; the content is checked by the caller.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) dialect_compression-download"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    tmp.replace(dest)
    return dest.stat().st_size


def _snapshot(repo: str, revision: str) -> str:
    """Download one pinned model revision into the HF cache, skipping duplicate weight formats."""
    from huggingface_hub import HfApi, snapshot_download

    files = HfApi().list_repo_files(repo, revision=revision)
    ignore = ["*.h5", "*.msgpack", "*.onnx", "*.tflite", "*.ot", "*.gguf", "*.pth", "original/*",
              "consolidated*", "onnx/*", "flax_model*", "tf_model*", "coreml/*", "rust_model*"]
    if any(f.endswith(".safetensors") for f in files):
        ignore.append("*.bin")
    return snapshot_download(repo_id=repo, revision=revision, ignore_patterns=ignore)


# ---------------------------------------------------------------- main study

def real_aae_rows_main(cfg) -> tuple[list[dict], list[int]]:
    """The REAL-AAE CSV (checked against the SHA-256 recorded in the configuration) and the 0-based row
    indices of the main-study sample: shuffle positions study_positions[0] to [1] (1-based)."""
    from .config import sha256_file

    c = cfg["data"]["real_aae"]
    path = cfg.path("data_dir", c["file"])
    if not path.exists():
        raise SystemExit(f"{path} not found: run ./run_main.sh download on the login node")
    sha = sha256_file(path)
    if sha != c["sha256"]:
        raise SystemExit(f"REAL-AAE file {path} has SHA-256 {sha}, expected {c['sha256']}")
    rows = read_real_aae(path, cfg)
    first, last = c["study_positions"]
    return rows, real_aae_sample(len(rows), first, last)


def meetingbank_path(cfg) -> str:
    """Local path of the pinned MeetingBank-LLMCompressed parquet file in the Hugging Face cache."""
    import os

    c = cfg["data"]["meetingbank"]
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    p = os.path.join(hub, "datasets--" + c["repo"].replace("/", "--"), "snapshots", c["revision"], c["file"])
    if os.path.isfile(p):
        return p
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit(f"{c['repo']} at {c['revision']} is not in the cache ({p}); run ./run_main.sh download")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(c["repo"], c["file"], repo_type="dataset", revision=c["revision"])


def download_main(cfg) -> dict:
    """Main-study preparation (login node, internet): SQuAD validation at its pinned revision (counts
    checked), the REAL-AAE CSV (reused if present; SHA-256 checked), MeetingBank-LLMCompressed at its
    pinned revision (row count checked) and the three compressor models."""
    from .config import now, sha256_file, write_json

    out = {"utc": now()}
    paras = load_squad(cfg)
    out["squad"] = {**cfg["data"]["squad"], "paragraphs": len(paras), "questions": sum(len(p["questions"]) for p in paras)}
    print(f"[download] SQuAD validation: {len(paras)} paragraphs, {out['squad']['questions']} questions")
    c = cfg["data"]["real_aae"]
    path = cfg.path("data_dir", c["file"])
    if not path.exists():
        _fetch(c["url"], path)
    rows, idx = real_aae_rows_main(cfg)
    out["real_aae"] = {"rows": len(rows), "sha256": sha256_file(path), "study_rows": len(idx)}
    print(f"[download] REAL-AAE: {len(rows)} rows, SHA-256 matches; {len(idx)} study rows")
    mb = meetingbank_path(cfg)
    import pyarrow.parquet as pq
    n = pq.ParquetFile(mb).metadata.num_rows
    if n != cfg["data"]["meetingbank"]["expected_rows"]:
        raise SystemExit(f"MeetingBank-LLMCompressed: expected {cfg['data']['meetingbank']['expected_rows']} rows, got {n}")
    out["meetingbank"] = {**cfg["data"]["meetingbank"], "rows": n, "sha256": sha256_file(mb)}
    print(f"[download] MeetingBank-LLMCompressed: {n} rows at {cfg['data']['meetingbank']['revision']}")
    out["models"] = {}
    for key, m in cfg["compress"]["models"].items():
        out["models"][key] = {"repo": m["repo"], "revision": m["revision"], "path": _snapshot(m["repo"], m["revision"])}
        print(f"[download] model {key}: {m['repo']} at {m['revision']}")
    write_json(cfg.path("data_dir", "revisions_main.json"), out)
    return out
