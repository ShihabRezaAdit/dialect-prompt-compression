"""Tests for scripts/long_input.py (long inputs, HotpotQA distractor), on synthetic data."""
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tests", "scripts/exploratory", "scripts"):
    sys.path.insert(0, str(ROOT / p))

import long_input as LI  # noqa: E402


def stops(fn, *a, **k):
    try:
        fn(*a, **k)
    except SystemExit:
        return True
    return False


def row(i, answer="Paris", n=10):
    return {"id": f"q{i}", "question": f"Where is item {i}?", "answer": answer, "type": "bridge", "level": "easy",
            "supporting_facts": {"title": ["T0", "T3"], "sent_id": [0, 1]},
            "context": {"title": [f"T{j}" for j in range(n)], "sentences": [[f" Sentence {j} one.", " Paris is here."] for j in range(n)]}}


def test_yes_no_filter_counts_and_case():
    rows = [row(0), row(1, "yes"), row(2, " No "), row(3, "Yesterday")]
    keep, dropped = LI.candidates(rows)
    assert dropped == 2 and [r["id"] for r in keep] == ["q0", "q3"]


def test_draw_is_reproducible_sorted_and_fails_when_short():
    elig = [row(i) for i in range(50)]
    a, b = LI.draw(elig, 20), LI.draw(elig, 20)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    idx = [int(r["id"][1:]) for r in a]
    assert idx == sorted(idx) and len(set(idx)) == 20
    assert stops(LI.draw, elig, 51)


def test_prompt_format_titles_and_blank_lines():
    ps = LI.paragraphs(row(0, n=2))
    units = [LI.unit(p["title"], p["text"]) for p in ps]
    assert units[0] == "T0: Sentence 0 one. Paris is here."
    ctx = LI.context(units)
    assert ctx == "T0: Sentence 0 one. Paris is here.\n\nT1: Sentence 1 one. Paris is here."
    from dialect_compression.generate import squad_prompt
    assert LI.prompt(units, "Q?") == squad_prompt(ctx, "Q?")


def test_usable_rule_needs_all_renderings_and_the_gold_answer():
    q = {"pos": 4, "answers": ["Paris"], "paragraphs": [{"title": "A", "text": "x"}, {"title": "B", "text": "y"}]}
    ok = {"paragraph:4:0:A": {"ok": True, "text": "He be in Paris."}, "paragraph:4:1:A": {"ok": True, "text": "It done."},
          "question:4:A": {"ok": True, "text": "Where he at?"}}
    u = LI.usable(q, ok)
    assert u == (["A: He be in Paris.", "B: It done."], "Where he at?")
    assert LI.usable(q, {**ok, "paragraph:4:1:A": {"ok": False, "text": None}}) is None
    assert LI.usable(q, {**ok, "question:4:A": {"ok": False, "text": None}}) is None
    assert LI.usable(q, {**ok, "paragraph:4:0:A": {"ok": True, "text": "He be in Rome."}}) is None


def test_data_file_fails_on_wrong_revision_or_missing_file():
    assert stops(LI.data_file, "0" * 40)
    fake = types.ModuleType("huggingface_hub")

    def missing(*a, **k):
        raise FileNotFoundError("not cached")
    fake.hf_hub_download = missing
    old = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = fake
    try:
        assert stops(LI.data_file)
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "snapshots" / ("f" * 40) / "x.parquet"
            other.parent.mkdir(parents=True)
            other.write_text("x")
            fake.hf_hub_download = lambda *a, **k: str(other)
            assert stops(LI.data_file)                      # a file from another revision
            right = Path(d) / "snapshots" / LI.DATA["revision"] / "x.parquet"
            right.parent.mkdir(parents=True)
            right.write_text("x")
            fake.hf_hub_download = lambda *a, **k: str(right)
            assert LI.data_file() == right
    finally:
        if old is None:
            del sys.modules["huggingface_hub"]
        else:
            sys.modules["huggingface_hub"] = old


def test_render_jobs_unique_seeds_and_titles_not_rendered():
    items = {"questions": [{"pos": i, "question": "Q?", "paragraphs": LI.paragraphs(row(i))} for i in range(3)]}
    jobs = LI.render_jobs(items, {"render": {"dialects": {"A": "AfricanAmericanVernacular"}}})
    ks = [j["k"] for j in jobs]
    assert len(ks) == len(set(ks)) == 3 * 11
    assert all(not j["text"].startswith("T") for j in jobs if j["kind"] == "passage")


def test_keep_rates_per_compressor():
    conds = {c: {r for s in LI.SETS.values() for cc, r in s if cc == c} for s in LI.SETS.values() for c, _ in s}
    for c in ("SC", "RSC", "L1", "RL1", "L2", "R"):
        assert conds[c] == {0.75, 0.5, 0.33}, c
    for c in ("LL", "RLL", "RE", "RW", "RS"):
        assert conds[c] == {0.5}, c
    assert LI.SETS["s1"] == [("SC", 0.5), ("RSC", 0.5)]


def test_survival_split_by_gold_paragraph():
    sae = ["A: she was here", "B: he is there"]
    aave = ["A: she were here", "B: he is there"]
    # nothing is deleted on either side, so every difference is 0, and only paragraph A has a replaced span
    out = LI.survival_split(sae, aave, LI.context(sae), LI.context(aave), {0})
    assert out["distractor"] is None or out["distractor"] == 0.0
    assert out["gold"] == out["all"]


def test_chat_tokens_counts_tokens_not_keys():
    class Tok:   # returns a dict from tokenize=True, as some transformers versions do
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            text = "<user> " + msgs[0]["content"] + " <assistant>"
            return {"input_ids": [1] * 9, "attention_mask": [1] * 9} if tokenize else text

        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": s.split()}
    assert LI.chat_tokens(Tok(), "one two three four five six seven eight") == 10


# ---------------------------------------------------------------- packed Selective Context (8 processes on one GPU)

import json as _json  # noqa: E402
import random as _random  # noqa: E402
import threading as _threading  # noqa: E402

import long_input_packcheck as PC  # noqa: E402


class _St:
    def __init__(self, root):
        self.root = Path(root)

    def p(self, exp, *parts):
        return self.root.joinpath(exp, *parts)


def _fake_compress_module(calls):
    def run_jobs(jobs, comp, cfg):
        calls.extend(j["job_id"] for j in jobs)
        return [{**{k: v for k, v in j.items() if k != "text"}, "compressed": j["text"][::2] + "é", "seconds": _random.random(),
                 "origin_tokens": len(j["text"]), "compressed_tokens": len(j["text"]) // 2} for j in jobs]
    return types.SimpleNamespace(run_jobs=run_jobs)


def _sc_jobs(n):
    return [{"job_id": f"para:{p}:{j}:{g}:SC:{r}", "pos": p, "para": j, "rendering": g, "compressor": "SC", "rho": r,
             "text": f"text {p} {j} {g} " * (1 + j), "k_text": 3_000_000 + 20 * p + j}
            for p in range(n) for j in range(3) for g in "SA" for r in (0.75, 0.5, 0.33)]


def _run_sc(root, packed, n=8):
    st = _St(root)
    f = st.p(LI.EXP, "compress", "jobs_SC.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(_json.dumps(j, ensure_ascii=False) + "\n" for j in _sc_jobs(37)), encoding="utf-8")
    calls = []
    saved = (LI.verify, sys.modules.get("dialect_compression.compress"))
    LI.verify, sys.modules["dialect_compression.compress"] = (lambda cfg, committed=False: None), _fake_compress_module(calls)
    try:
        if packed:
            th = [_threading.Thread(target=LI.step_compress, args=(st, {}, "SC@0.5", t, n)) for t in range(n)]
            for t in th:
                t.start()
            for t in th:
                t.join()
        else:
            for t in range(n):
                LI.step_compress(st, {}, "SC@0.5", t, n)
    finally:
        LI.verify = saved[0]
        if saved[1] is None:
            sys.modules.pop("dialect_compression.compress", None)
        else:
            sys.modules["dialect_compression.compress"] = saved[1]
    return st.p(LI.EXP, "compress", "SC"), calls


def test_packed_and_array_selective_context_give_the_same_outputs():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        da, ca = _run_sc(a, packed=False)
        db, cb = _run_sc(b, packed=True)
        assert sorted(ca) == sorted(cb) and len(ca) == len(set(ca)) == 37 * 3 * 2        # every 0.5 text once, in both ways
        assert sorted(p.name for p in da.iterdir()) == sorted(p.name for p in db.iterdir()) == [f"shard_0.5_{t:03d}.jsonl" for t in range(8)]
        assert PC.compare(da, db, 8, "0.5") == [f"OK {37 * 3 * 2}"]
        for t in range(8):    # byte for byte once the wall-clock field is removed
            la = (da / f"shard_0.5_{t:03d}.jsonl").read_text(encoding="utf-8").splitlines()
            lb = (db / f"shard_0.5_{t:03d}.jsonl").read_text(encoding="utf-8").splitlines()
            assert [PC.strip_seconds(x) for x in la] == [PC.strip_seconds(y) for y in lb]


def test_packcheck_compare_ignores_only_the_seconds_field():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        a, b = Path(a), Path(b)
        rows = [{"job_id": f"para:{i}", "compressed": f"kept {i} é", "seconds": 0.1 * i, "rho": 0.5} for i in range(4)]
        def write(d, rs, t=0):
            (d / f"shard_0.5_{t:03d}.jsonl").write_text("".join(_json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
        write(a, rows)
        write(b, [{**r, "seconds": 9.0} for r in rows])
        assert PC.compare(a, b, 1, "0.5") == ["OK 4"]
        write(b, [{**r, "compressed": r["compressed"] + "x"} if r["job_id"] == "para:2" else r for r in rows])
        assert "row 2: differs" in PC.compare(a, b, 1, "0.5")[0]
        write(b, rows[:3])
        assert "4 rows (array) vs 3 rows (packed)" in PC.compare(a, b, 1, "0.5")[0]
        write(b, list(reversed(rows)))
        assert "differs" in PC.compare(a, b, 1, "0.5")[0]                    # order matters
        write(b, rows)
        assert PC.compare(a, b, 2, "0.5") == [f"{a / 'shard_0.5_001.jsonl'} missing", f"{b / 'shard_0.5_001.jsonl'} missing"]   # shard 1 absent
        write(a, []), write(b, [])
        assert PC.compare(a, b, 1, "0.5") == ["no rows compared"]
