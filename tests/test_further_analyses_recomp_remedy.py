"""Tests for scripts/exploratory/further_analyses_recomp_remedy.py (recomp to longllmlingua_broken) and scripts/heldout.py, on synthetic data."""
import importlib.util
import re
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tests", "scripts/exploratory", "scripts"):
    sys.path.insert(0, str(ROOT / p))

import numpy as np  # noqa: E402

import fake_study  # noqa: E402
from dialect_compression import config as C  # noqa: E402
from dialect_compression import redial  # noqa: E402
from dialect_compression import gen as G  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.compress import record  # noqa: E402
from dialect_compression.study import Study  # noqa: E402

import heldout as H  # noqa: E402
import further_analyses_recomp_remedy as R  # noqa: E402
import test_further_analyses as T  # noqa: E402
import test_further_analyses_redial_longllmlingua as T5  # noqa: E402

RB, RC = R.RB, R.RC
stops, spoil = T.stops, T.spoil


# ---------------------------------------------------------------- units

def test_closest_prefix_and_recomp_selection():
    assert R.closest_prefix([2, 0, 1], [10, 10, 4], 12) == [0, 2]          # 4, 14, 24
    assert R.closest_prefix([0, 1], [10, 4], 12) == [0]                    # 10 and 14 tie: the shorter
    assert R.closest_prefix([0], [30], 15) == [0]                          # at least one sentence
    assert R.recomp_select([0.1, 0.9, 0.5, 0.9], [10, 10, 10, 10]) == [1, 3]   # half of 40, ties in text order, original order kept
    assert R.recomp_select([0.9, 0.1], [2, 20]) == [0]                     # 2 is nearer 11 than 22: |9| < |11|


def test_licence_verdict():
    assert "no licence" in R.licence_verdict(None) and "allowed" in R.licence_verdict("cc-by-nc-4.0")
    stops(R.licence_verdict, "no-research-use")


def test_cut_and_equal_pair():
    for mod in (R, H):
        assert mod.cut({3, 1, 2}, 3, [1]) == {1, 2, 3}
        a = mod.cut(set(range(20)), 5, [86, 1])
        assert len(a) == 5 and a == mod.cut(set(range(20)), 5, [86, 1]) and a <= set(range(20))
        stops(mod.cut, {1}, 2, [1])
    t = "She is always studying at the library and he is not there today."
    qa, wb, n = R.equal_pair(t, {0, 3, 6, 11}, {0, 6}, [86, 8])
    assert n == 2 and len(sv.tokens(qa)) == len(sv.tokens(wb)) == 2 and wb.startswith("She library")


def test_answer_words():
    t = "He was born in New York City in 1900."
    w = R.answer_words(t, ["New York City"], "He born New York City 1900")
    assert w["answer_words_kept"] == 1.0 and w["lost_without_a_deleted_word"] == 0.0
    w = R.answer_words(t, ["New York City"], "He was New Yor City in")
    assert w["answer_words_partial"] > 0 and w["lost_without_a_deleted_word"] == 1.0
    w = R.answer_words(t, ["New York City"], "He was born")
    assert w["answer_words_deleted"] == 1.0 and w["lost_without_a_deleted_word"] == 0.0
    assert R.answer_words(t, ["Paris"], "x") is None


def test_closeness():
    sae, dia = "They were not ready in 1900", "They wasn't ready in 1900"
    c = R.closeness(sae, dia, sae, sae)
    assert c["rewrite of AAVE to SAE"] == 1.0 > c["AAVE to SAE"] and c["changed SAE words restored"] == 1.0
    assert c["rewrite of AAVE identical to SAE"] == 1.0 and c["numbers kept in the rewrite of AAVE"] == 1.0
    c = R.closeness(sae, dia, sae, "They wasn't ready")
    assert c["changed SAE words restored"] == 0.0 and c["numbers kept in the rewrite of AAVE"] == 0.0


# ---------------------------------------------------------------- recomp, remedy, longllmlingua_broken end to end

def split(text):
    return [m.span() for m in re.finditer(r"\S.*?(?:\.(?=\s|$)|$)", text)]


def test_longllmlingua_broken_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = T5.small(t)
        G.step_passage_only_prompts(st)
        import further_analyses_redial_longllmlingua as R5
        items, rendered = st.items(), st.rendered()
        comp = lambda js: [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], "L1", 0.5)}, 0.0) for j in js]   # noqa: E731
        jobs = G.question_aware_compress_jobs(items, rendered, cfg)
        C.write_jsonl(st.p("question_aware", "compress", "jobs_LL.jsonl"), jobs)
        C.write_jsonl(st.p("question_aware", "compress", "LL", "shard_000.jsonl"), comp(jobs))
        G.step_question_aware_collect(st)
        R5.step_longllmlingua_aae_jobs(st, cfg)
        C.write_jsonl(st.p("further_analyses", "compress", "LL", "shard_000.jsonl"), comp(C.read_jsonl(st.p("further_analyses", "compress", "jobs_longllmlingua_aae_LL.jsonl"))))
        R5.step_longllmlingua_aae_collect(st, cfg)
        qs = [q for q in R.primary(st, items) if rendered[f"question:{q['pos']}:A"]["ok"]]
        text = {k: v["compressed"] for k, v in R5.question_aware_ll(st).items()}
        for c in R5.longllmlingua_aae_C:
            text.update({r["job_id"]: r["compressed"] for r in C.read_jsonl(st.p("further_analyses", "compress", f"longllmlingua_aae_{c}.jsonl"))})
        g = {f"{v}|{c}": {"estimate": float(np.mean([R.answer_survives(q["answers"], text[R5.ll_key(q["pos"], v, c)]) for q in qs]))} for v in "SA" for c in R5.longllmlingua_aae_C}
        C.write_json(st.p("further_analyses", "results", "longllmlingua_aae.json"), {"levels": {"gold_survival": g}})
        C.write_json(st.p("saved_output_checks", "results", "saved_output_checks.json"), {"broken_word_check": {"cells": {"L1|S": {"output_words": {"estimate": 0.5}}}}})
        R.step_longllmlingua_broken(st, cfg)
        r = C.read_json(st.p("further_analyses", "results", "longllmlingua_broken.json"))
        assert r["questions"] == len(qs) and abs(r["LL-RLL"]["output_words|S"]["estimate"]) < 1e-9     # the same number of words
        spoil(st, ("further_analyses", "results", "longllmlingua_aae.json"), lambda d: d["levels"]["gold_survival"]["A|LL"].update(estimate=9), R.step_longllmlingua_broken, st, cfg)


def test_recomp_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = T5.small(t)
        G.step_passage_only_prompts(st)
        for m in ("llama8b", "qwen14b"):
            T.fake_answers(st, "passage_only", None, m, C.read_jsonl(st.p("passage_only", "prompts.jsonl")))
        R.step_recomp_jobs(st, cfg, split)
        jobs, sents = C.read_jsonl(st.p("further_analyses", "compress", "recomp_jobs.jsonl")), C.read_json(st.p("further_analyses", "compress", "recomp_sentences.json"))
        a = next(j for j in jobs if j["rendering"] == "A")
        assert "she be" in a["question"] and {j["rendering"] for j in jobs} == {"S", "A"}
        sc = [{"qpos": j["qpos"], "rendering": j["rendering"], "scores": [zlib.crc32(f"{j['qpos']}{s}".encode()) % 97 / 97 for s in sents[f"{j['ppos']}:{j['rendering']}"]]} for j in jobs]
        C.write_jsonl(st.p("further_analyses", "compress", "recomp_scores.jsonl"), sc[1:])
        stops(R.step_recomp_prepare, st, cfg)                       # a question without scores
        C.write_jsonl(st.p("further_analyses", "compress", "recomp_scores.jsonl"), sc)
        R.step_recomp_prepare(st, cfg)
        stops(R.step_recomp_prepare, st, cfg)
        for r in C.read_jsonl(st.p("further_analyses", "compress", "recomp_texts.jsonl")):
            assert len(sv.tokens(r["RE"])) == len(sv.tokens(r["RW"]))
        pr = C.read_jsonl(st.p("further_analyses", "prompts_recomp.jsonl"))
        assert len(pr) == 3 * len(jobs) == len({p["pid"] for p in pr})
        for m in ("llama8b", "qwen14b"):
            T.fake_answers(st, "further_analyses", "recomp", m, pr)
        R.step_recomp_analyze(st, cfg)
        r = C.read_json(st.p("further_analyses", "results", "recomp.json"))
        assert r["all_answers"]["phi|llama8b|RE-RS"]["n"] == len(jobs) // 2 and set(r["delta_s"]) == {"RE", "RW", "RS", "RE-RW", "RE-RS"}
        f = st.p("further_analyses", "gen", "recomp", "qwen14b", "shard_000.jsonl")
        C.write_jsonl(f, C.read_jsonl(f)[1:])
        stops(R.step_recomp_analyze, st, cfg)


def test_remedy_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = T5.small(t)
        pairs = T5.redial_pairs(st, cfg)
        G.step_passage_only_prompts(st)
        items, rendered, sets = st.items(), st.rendered(), C.read_json(st.p("passage_only", "sets.json"))
        passage_only_p = C.read_jsonl(st.p("passage_only", "prompts.jsonl"))
        for m in ("llama8b", "qwen14b"):
            T.fake_answers(st, "passage_only", None, m, passage_only_p)
        ans = {m: G.answer_map(G.answers_of(st, "passage_only", m, passage_only_p), "passage_only") for m in ("llama8b", "qwen14b")}
        C.write_json(st.p("passage_only", "results", "passage_only.json"), {"primary": G.passage_only_analysis(items, ans, sets["primary"], cfg, {"llama8b": True, "qwen14b": True})})
        C.write_json(st.p("further_analyses", "results", "word_choice_SC.json"), {"differences": {f"{k}|{m}|projected_rebuilt-rebuilt": {"estimate": 0.0, "ci95": [0, 0], "n": 1} for k in ("phi", "gamma") for m in ("llama8b", "qwen14b")}})
        R.step_remedy_jobs(st, cfg)
        pr = C.read_jsonl(st.p("further_analyses", "prompts_remedy_rw.jsonl"))
        units = {u["rid"]: u for u in R.remedy_units(st, cfg)}
        assert sum(k.startswith("redial") for k in units) == 24 and {u["rendering"] for u in units.values()} == {"S", "A"}
        # a "rewrite" that undoes the fake dialect; one that hit the limit, one empty
        fix = lambda s: s.replace("They wasn't ready, so the team finna wait", "They were not ready, so the team is going to wait").replace("always be", "is always").replace("ain't", "is not")   # noqa: E731
        rows = [{"pid": p["pid"], "output": f" {fix(units[p['pid']]['text'])}\n", "length_stop": i == 0} for i, p in enumerate(pr)]
        rows[1]["output"] = "  "
        f = st.p("further_analyses", "gen", "remedy_rw", "qwen14b", "shard_000.jsonl")
        C.write_jsonl(f, rows[:-1])
        stops(R.step_remedy_collect, st, cfg)
        C.write_jsonl(f, rows)
        R.step_remedy_collect(st, cfg)
        rw = C.read_jsonl(st.p("further_analyses", "compress", "remedy_rewrites.jsonl"))
        assert [r["rewritten"] for r in rw[:3]] == [False, False, True] and rw[0]["rewrite"] == rw[0]["text"]
        jobs = C.read_jsonl(st.p("further_analyses", "compress", "remedy_jobs_SC.jsonl"))
        C.write_jsonl(st.p("further_analyses", "compress", "remedy_SC.jsonl"), [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], "SC", 0.5)}, 0.0) for j in jobs])
        R.step_remedy_prepare(st, cfg)
        stops(R.step_remedy_prepare, st, cfg)
        tx = {r["rid"]: r for r in C.read_jsonl(st.p("further_analyses", "compress", "remedy_texts.jsonl"))}
        for rid, r in tx.items():
            assert len(sv.tokens(r["QE"])) == len(sv.tokens(r["WE"]))
            assert {x.norm for x in sv.tokens(r["QE"])} <= {x.norm for x in sv.tokens(units[rid]["text"])}    # words of the ORIGINAL text
        rd = C.read_jsonl(st.p("further_analyses", "prompts_remedy_rd.jsonl"))
        assert len(rd) == 12 * 2 * 2 and all(("Bet, so" in p["prompt"]) == (p["rendering"] == "A") for p in rd)
        for m in ("llama8b", "qwen14b"):
            T.fake_answers(st, "further_analyses", "remedy", m, C.read_jsonl(st.p("further_analyses", "prompts_remedy.jsonl")))
            T5.answers(st.p("further_analyses", "gen", "remedy_rd", m), rd, m, ("1", "2", "3"))
        R.step_remedy_analyze(st, cfg)
        r = C.read_json(st.p("further_analyses", "results", "remedy.json"))
        assert r["primary"] == "QE-WE" and r["redial"]["all"]["pairs"] == len([p for p in pairs if p["task"] == "math"]) and r["squad"]["gamma|qwen14b|QE-WE"]["n"] > 0
        assert r["prepare"]["closeness"]["rewrite of AAVE to SAE"]["mean"] > r["prepare"]["closeness"]["AAVE to SAE"]["mean"]
        rep = st.p("further_analyses", "report", "robustness_remedy_report.md").read_text(encoding="utf-8")
        for k, v in r["prepare"]["words_kept"].items():         # each column under its own heading; the cut is the smallest
            assert "| " + k + " | " + " | ".join(f"{v[x]:.3f}" for x in R.WORDS_KEPT) + " |" in rep and v["both after the cut"] <= min(v["remedy"], v["normal SC, whole"])
        up = lambda c: c.update(estimate=c["estimate"] + 0.001)   # noqa: E731
        spoil(st, ("passage_only", "results", "passage_only.json"), lambda d: up(d["primary"]["cells"]["phi|llama8b|SC"]), R.step_remedy_analyze, st, cfg)
        spoil(st, ("redial", "results", "redial.json"), lambda d: up(d["gap_change"]["llama8b|all|SC"]), R.step_remedy_analyze, st, cfg)


# ---------------------------------------------------------------- the held-out test

def train(n=600):
    return [{"pnum": i, "title": f"T{i // 6}", "context": f"Paragraph {i}. " + fake_study.SAE[i % 2] + " " + fake_study.SAE[(i + 1) % 2],
             "questions": [{"qid": f"h{i}_{k}", "question": f"Where is she {k}?", "answers": ["the library"]} for k in range(1 + i % 3)]} for i in range(n)]


def test_heldout_pool_and_draw():
    from dialect_compression.data import set_aside_sample

    tr = train()
    pl = H.pool(tr, 49)
    s = set_aside_sample(tr, n_paragraphs=40, n_trial=10)
    assert not {p["title"] for p in s["passages"] + s["trial_passages"]} & {p["title"] for p in pl}
    it = H.draw(pl, 60)
    assert len(it["passages"]) == 60 == len({p["pnum"] for p in it["passages"]}) and it == H.draw(pl, 60)
    assert [p["pnum"] for p in it["passages"]] == sorted(p["pnum"] for p in it["passages"])
    by = {p["pnum"]: p for p in tr}
    for p in it["passages"]:                                    # all questions of each drawn paragraph
        assert [it["questions"][i]["qid"] for i in p["qpos"]] == [q["qid"] for q in by[p["pnum"]]["questions"]]
        assert all(it["questions"][i]["ppos"] == p["pos"] for i in p["qpos"])


def test_heldout_render_jobs_have_fresh_seeds():
    cfg = C.load(ROOT / "configs" / "main.yaml")
    it = H.draw(train(), 60)
    js = H.render_jobs(it, cfg)
    assert len(js) == len({j["job_id"] for j in js}) == len({j["k"] for j in js}) == len(it["passages"]) + len(it["questions"])
    assert min(j["k"] for j in js) >= 300_000 and max(j["k"] for j in js) < 700_000


def test_heldout_verdict_rule():
    assert [H.verdict(n) for n in range(5)] == ["not confirmed", "partly confirmed", "partly confirmed", "partly confirmed", "confirmed"]


def test_heldout_families_test_the_planned_direction():
    qs = [{"pos": i, "ppos": i, "answers": ["library"]} for i in range(300)]
    qmap = {i: i for i in range(300)}

    def answers(sc_a, rsc_a, pe, we):
        a = {}
        for i in range(300):
            put = lambda g, c, right: a.__setitem__((i, g, c), "library" if right else "park")   # noqa: E731,B023
            for g in "SA":
                put(g, "U", True)
            for c in ("SC", "RSC", "WS"):
                put("S", c, True)
            put("A", "SC", i % 10 >= sc_a)
            put("A", "RSC", i % 10 >= rsc_a)
            put("A", "PE", i % 10 >= pe)
            put("A", "WE", i % 10 >= we)
        return a
    r = H.families(qs, {m: answers(6, 2, 2, 6) for m in ("llama8b", "qwen14b", "mistral7b", "gemma9b")}, qmap, 200, 86, 0.05)
    assert all(r[f]["verdict"] == {"phi": "confirmed", "gamma": "confirmed"} for f in "AB")
    assert abs(r["A"]["tests"]["phi|llama8b"]["estimate"] - 0.4) < 1e-9 and abs(r["B"]["tests"]["phi|llama8b"]["estimate"] + 0.4) < 1e-9
    wrong = H.families(qs, {m: answers(2, 6, 6, 2) for m in ("llama8b", "qwen14b", "mistral7b", "gemma9b")}, qmap, 200, 86, 0.05)     # significant, wrong direction
    assert all(wrong[f]["verdict"] == {"phi": "not confirmed", "gamma": "not confirmed"} for f in "AB")
    part = H.families(qs, {"llama8b": answers(6, 2, 2, 6), **{m: answers(3, 3, 3, 3) for m in ("qwen14b", "mistral7b", "gemma9b")}}, qmap, 200, 86, 0.05)
    assert part["A"]["verdict"]["phi"] == "partly confirmed" and part["A"]["supporting_models"]["phi"] == ["llama8b"]


def test_heldout_plan_matches_the_code():
    """plan_record_heldout.md records exactly the code and settings in the repository."""
    import json
    cfg = C.load(ROOT / "configs" / "main.yaml")
    with tempfile.TemporaryDirectory() as t:
        c = C.Config({**cfg, "paths": {**cfg["paths"], "plan_record_dir": t}})
        stops(H.verify, c)                                      # no plan
        txt = "```json\n" + json.dumps(H.state(cfg), indent=1, sort_keys=True) + "\n```\n"
        (Path(t) / "plan_record_heldout.md").write_text(txt, encoding="utf-8")
        H.verify(c)                                             # the record of the current code and settings
        h = H.state(cfg)["scripts"]["scripts/heldout.py"]
        assert h in txt
        (Path(t) / "plan_record_heldout.md").write_text(txt.replace(h, "0" * 64), encoding="utf-8")
        stops(H.verify, c)                                      # another version of the code


def test_heldout_end_to_end():
    real, H.verify = H.verify, lambda *a, **k: None
    try:
        with tempfile.TemporaryDirectory() as t:
            cfg = C.load(ROOT / "configs" / "main.yaml")
            cfg = C.Config({**cfg, "paths": {"data_dir": t + "/data", "runs_dir": t + "/runs", "plan_record_dir": t + "/plan_record"}, "stats": {**cfg["stats"], "bootstrap_resamples": 50}})
            st = Study(cfg)
            items = H.draw(H.pool(train(), 49), 60)
            C.write_json(st.p("heldout", "items.json"), items)
            js = H.render_jobs(items, cfg)
            C.write_jsonl(st.p("heldout", "render", "jobs.jsonl"), js)
            dia = lambda s: s.replace("They were not ready, so the team is going to wait", "They wasn't ready, so the team finna wait").replace("is always", "always be").replace("is not", "ain't").replace("is she", "she be")   # noqa: E731
            rows = [{**{k: j[k] for k in ("job_id", "kind", "pos", "k", "dialect")}, "ok": j["job_id"] != "passage:3:A", "text": dia(j["text"]), "method": "whole", "rules": [], "seconds": 1.0} for j in js]
            f = st.p("heldout", "render", "shards", "shard_000.jsonl")
            C.write_jsonl(f, rows[:-1])
            stops(H.step_render_collect, st, cfg)
            C.write_jsonl(f, rows)
            H.step_render_collect(st, cfg)
            cj = C.read_jsonl(st.p("heldout", "compress", "jobs_SC.jsonl"))
            assert len(cj) == 2 * 59                               # the unusable passage is left out in both varieties
            C.write_jsonl(st.p("heldout", "compress", "SC.jsonl"), [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], "SC", 0.5)}, 0.0) for j in cj])
            H.step_prepare(st, cfg)
            stops(H.step_prepare, st, cfg)
            pr = C.read_jsonl(st.p("heldout", "prompts_all.jsonl"))
            assert {(p["rendering"], p["condition"]) for p in pr} == {(g, c) for c, gs in H.CONDS.items() for g in gs} and len({p["pid"] for p in pr}) == len(pr)
            for x in C.read_jsonl(st.p("heldout", "compress", "texts.jsonl")):
                assert len(sv.tokens(x["PE|A"])) == len(sv.tokens(x["WE|A"])) and len(sv.tokens(x["RSC|A"])) == len(sv.tokens(x["SC|A"]))
            for m in cfg["generate"]["main_models"]:
                T.fake_answers(st, "heldout", "all", m, pr)
            H.step_analyze(st, cfg)
            r = C.read_json(st.p("heldout", "results", "heldout.json"))
            assert all(len(r["families"][k]["tests"]) == 8 for k in "AB") and '"p"' not in str(r["secondary"]).replace("'", '"')
            assert "confirmed" in st.p("heldout", "report", "heldout_report.md").read_text(encoding="utf-8")
            assert all("heldout" in p.parts for p in st.root.rglob("*") if p.is_file())
            g = st.p("heldout", "gen", "all", "mistral7b", "shard_000.jsonl")
            C.write_jsonl(g, C.read_jsonl(g)[1:])
            stops(H.step_analyze, st, cfg)
    finally:
        H.verify = real
