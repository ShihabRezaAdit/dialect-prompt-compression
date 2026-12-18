"""Tests for scripts/exploratory/further_analyses.py (change_kinds to word_choice), on the synthetic study."""
import importlib.util
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import fake_study  # noqa: E402
from dialect_compression import config as C  # noqa: E402
from dialect_compression import gen as G  # noqa: E402
from dialect_compression import metrics as M  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression.compress import random_delete  # noqa: E402
from dialect_compression.score import exact_match  # noqa: E402

spec = importlib.util.spec_from_file_location("further_analyses", ROOT / "scripts" / "exploratory" / "further_analyses.py")
RC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RC)
RA, RB = RC.RA, RC.RB


def stops(fn, *args):
    try:
        fn(*args)
    except SystemExit:
        return
    raise AssertionError("expected SystemExit")


def words(text, idx):
    t = sv.tokens(text)
    return [t[i].text for i in sorted(idx)]


# ---------------------------------------------------------------- change_kinds

def test_flip_categories():
    g = ["the library", "city library"]
    f = lambda u, c: RC.flip_category(u, c, g, exact_match)   # noqa: E731
    assert f("library", "The library!") is None               # same after normalisation
    assert f("library", "park") == "right_to_wrong"
    assert f("park", "library") == "wrong_to_right"
    assert f("park", "home") == "wrong_to_other_wrong"
    assert f("library", "city library") == "right_reworded"


def test_v1b_moves_a_flip_between_categories_not_out_of_the_flips():
    em = RA.make_scorer(RA.make_norm(frozenset({"that", "one"}) - RA.KEEP_IN_V1B))[0]
    assert RC.flip_category("library", "that library", ["library"], exact_match) == "right_to_wrong"
    assert RC.flip_category("library", "that library", ["library"], em) == "right_reworded"


def test_split_adds_up_to_the_flip_difference_and_stops_otherwise():
    qs = [{"pos": i, "ppos": i // 2, "answers": ["library"]} for i in range(20)]
    qmap = {q["pos"]: q["ppos"] for q in qs}
    w = ["library", "the library", "park", "home"]
    a = {(i, g, c): w[zlib.crc32(f"{i}{g}{c}".encode()) % 4] for i in range(20) for g in "SA" for c in ("U", "L1", "R")}
    del a[(3, "A", "L1")]
    phi = {c: M.flip_items(qs, a, "A", c) for c in ("L1", "R")}
    rep = lambda m, c: sum(phi[c].values()) / len(phi[c])   # noqa: E731
    r = RC.change_kinds_part(qs, {"llama8b": a}, ("L1", "R"), (("L1", "R"),), exact_match, rep, qmap, 20, 86)
    assert r["cells"]["llama8b|L1"]["right_to_wrong"]["S"]["n"] == 19 and r["cells"]["llama8b|R"]["right_to_wrong"]["S"]["n"] == 20
    assert r["minus_random"]["llama8b|L1-R"]["wrong_to_right"]["n"] == 19
    stops(RC.change_kinds_part, qs, {"llama8b": a}, ("L1",), (), exact_match, lambda m, c: rep(m, c) + 0.01, qmap, 20, 86)


# ---------------------------------------------------------------- word_choice projection

def test_delete_words_matches_random_delete():
    text = "She's at the (old) library, not home; see p. 12."
    n = len(sv.tokens(text))
    for k in range(n + 1):
        import numpy as np
        keep = set(np.random.default_rng(86 + 7 + 1_000_000).choice(n, size=k, replace=False).tolist())
        assert RC.delete_words(text, keep) == random_delete(text, k, 7, "A")


def test_projection_of_identical_texts_is_the_sae_choice():
    t = fake_study.SAE[0]
    kept = RC.kept_words(t, "She studying library today")
    assert words(t, kept) == ["She", "studying", "library", "today"]
    assert RC.project(t, t, kept)[0] == kept
    assert [x.text for x in sv.tokens(RC.delete_words(t, kept))] == words(t, kept)


def test_replaced_words_follow_their_sae_words_and_a_tie_keeps():
    sae, dia = "they were not ready now", "they wasn't ready now"      # were not -> wasn't
    p = lambda ks: words(dia, RC.project(sae, dia, ks)[0])   # noqa: E731
    assert p({0, 1, 2, 3}) == ["they", "wasn't", "ready"]
    assert p({0, 3}) == ["they", "ready"]
    assert p({0, 2, 3}) == ["they", "wasn't", "ready"]                  # one of two SAE words kept: a tie keeps
    assert RC.project(sae, dia, {0, 2, 3})[1] == {"equal": 3, "replace": 1, "insert": 0, "tie": 1}


def test_inserted_words_follow_the_sae_words_around_them():
    sae, dia = "he gone home today", "he done gone home today"          # insert done between he and gone
    p = lambda ks: words(dia, RC.project(sae, dia, ks)[0])   # noqa: E731
    assert p({0, 1}) == ["he", "done", "gone"]
    assert p({0}) == ["he", "done"]                                     # one neighbour kept: a tie keeps
    assert p({2, 3}) == ["home", "today"]
    assert words("so he gone", RC.project("he gone", "so he gone", {0})[0]) == ["so", "he"]   # at the start: one neighbour
    assert RC.project("he gone home", "he gone", {0, 2})[0] == {0}      # a deleted SAE word leaves nothing behind


def test_broken_sae_words_are_not_kept():
    assert words("the unbelievable library", RC.kept_words("the unbelievable library", "the un able library")) == ["the", "library"]


# ---------------------------------------------------------------- end to end on the synthetic study

WORDS = ["the library", "library", "park", "that library"]


def fake_answers(st, exp, which, m, prompts):
    rows = [{**{k: v for k, v in p.items() if k != "prompt"}, "model": m, "answer": WORDS[zlib.crc32(f"{p['pid']}{m}".encode()) % 4],
             "length_stop": zlib.crc32(p["pid"].encode()) % 50 == 0} for p in prompts]
    folder = st.p(exp, "gen", m) if which is None else st.p(exp, "gen", which, m)
    C.write_jsonl(folder / "shard_000.jsonl", rows + [{"_meta": True, "prompts": len(rows), "seconds": 10.0}])


def make_study(t):
    """rendering_audit to passage_only, own_length_random's SQuAD part and the cells of saved_output_checks that change_kinds and content_pairs check, with two answer models."""
    from dialect_compression.compress import record
    from dialect_compression.study import Study, load_compressed, pair_texts, step_analyze_retention, step_random_control, text_units

    cfg = fake_study.make(t)
    cfg = C.Config({**cfg, "generate": {**cfg["generate"], "main_models": ["llama8b", "qwen14b"]}})
    st = Study(cfg)
    step_random_control(st)
    step_analyze_retention(st)
    la = C.read_jsonl(st.p("rendering_audit", "audit", "labels_rendering_audit_audit.jsonl"))
    C.write_jsonl(st.p("rendering_audit", "audit", "annotator_B", "labels_rendering_audit_audit_B.jsonl"),
                  [{**r, "CONTENT_PRESERVED": "NO" if i < 25 else r["CONTENT_PRESERVED"]} for i, r in enumerate(la)])
    items, rendered = st.items(), st.rendered()
    G.step_passage_only_prompts(st)
    passage_only_p, sets = C.read_jsonl(st.p("passage_only", "prompts.jsonl")), C.read_json(st.p("passage_only", "sets.json"))
    for m in ("llama8b", "qwen14b"):
        fake_answers(st, "passage_only", None, m, passage_only_p)
    ans = {m: G.answer_map(G.answers_of(st, "passage_only", m, passage_only_p), "passage_only") for m in ("llama8b", "qwen14b")}
    ok = {"llama8b": True, "qwen14b": True}
    C.write_json(st.p("passage_only", "results", "passage_only.json"), {"primary": G.passage_only_analysis(items, ans, sets["primary"], cfg, ok),
                                                   "all_questions": G.passage_only_analysis(items, ans, list(range(len(items["questions"]))), cfg, ok)})
    # own_length_random: own-length random deletion at 0.5
    retention = load_compressed(st)
    units = [u for u in text_units(items, rendered, cfg) if u["corpus"] == "squad"]
    texts = []
    for cond, ref in RB.MATCHED.items():
        jobs = [{**u, "job_id": f"squad:{u['pos']}:{u['rendering']}:{cond}:0.5", "compressor": cond, "rho": 0.5,
                 "match_key": f"squad:{u['pos']}:{u['rendering']}:{ref}:0.5"} for u in units]
        rows = {r["job_id"]: r["compressed"] for r in RB.matched_random(jobs, retention, cond in RB.WHOLE)}
        texts += [(g, cond, lambda p, g=g, cond=cond, rows=rows: rows.get(f"squad:{p}:{g}:{cond}:0.5")) for g in "SA"]
    pb = RC.prompt_rows("own_length_random_squad", items, rendered, sets["primary"], texts)
    C.write_jsonl(st.p("length_matched_controls", "prompts_squad.jsonl"), pb)
    for m in ("llama8b", "qwen14b"):
        fake_answers(st, "length_matched_controls", "squad", m, pb)
    qs, qmap = [items["questions"][i] for i in sets["primary"]], RC.qmap_of(items)
    full, cells = RC.saved_answers(st, ["llama8b", "qwen14b"]), {}
    for m, a in full.items():
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, "A", c) for c in RB.CONDS[1:]}
            cells.update({f"{name}|{m}|{c}": RB.cell(v, qmap, 50, 86) for c, v in it.items()})
            cells.update({f"{name}|{m}|{c}-{r}": RC.diff_cell(it[c], it[r], qmap, 50, 86) for c, r in RB.PAIRS_CMP})
    C.write_json(st.p("length_matched_controls", "results", "length_matched_controls.json"), {"squad": {"all_answers": cells}})
    subs, info = RA.determiner_substitutes(list(pair_texts(items, rendered, "squad")), rendered, RA.MIN_SUB_OPS)
    audited_pairs = RA.audited_pairs(st, items, rendered, retention, full, qs, qmap, 50, 86)
    C.write_json(st.p("saved_output_checks", "results", "saved_output_checks.json"), {"alternative_scoring": {"substitutes": info}, "audited_pairs": audited_pairs})
    return cfg, st


def spoil(st, parts, change, fn, *args):
    good, bad = C.read_json(st.p(*parts)), C.read_json(st.p(*parts))
    change(bad)
    C.write_json(st.p(*parts), bad)
    stops(fn, *args)
    C.write_json(st.p(*parts), good)


def test_change_kinds_to_word_choice_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = make_study(t)
        before = {p: p.read_bytes() for p in st.root.rglob("*") if p.is_file()}
        every, both = RC.content_yes_both(st)
        assert len(every) == 150 and len(both) == sum(1 for i in range(25, 150) if i % 10)
        saved = RC.BOTH_YES
        stops(RC.step_cpu, st, cfg)                            # 112 pairs here, not 123: content_pairs must stop
        RC.BOTH_YES = len(both)
        try:
            RC.step_cpu(st, cfg)
            # every check stops the run
            up = lambda c: c.update(estimate=c["estimate"] + 0.001)   # noqa: E731
            spoil(st, ("passage_only", "results", "passage_only.json"), lambda d: up(d["all_questions"]["cells"]["phi|llama8b|SC"]), RC.step_cpu, st, cfg)
            spoil(st, ("passage_only", "results", "passage_only.json"), lambda d: up(d["all_questions"]["cells"]["gamma|qwen14b|L1"]), RC.step_cpu, st, cfg)
            spoil(st, ("length_matched_controls", "results", "length_matched_controls.json"), lambda d: up(d["squad"]["all_answers"]["phi|llama8b|RSC"]), RC.step_cpu, st, cfg)
            spoil(st, ("saved_output_checks", "results", "saved_output_checks.json"), lambda d: up(d["audited_pairs"]["cells"]["all_audited"]["delta_s"]["L2"]), RC.step_cpu, st, cfg)
            spoil(st, ("saved_output_checks", "results", "saved_output_checks.json"), lambda d: d["alternative_scoring"]["substitutes"]["substitutes"].append("zzz"), RC.step_cpu, st, cfg)
        finally:
            RC.BOTH_YES = saved
        r = C.read_json(st.p("further_analyses", "results", "change_kinds_content_pairs.json"))
        assert set(r["change_kinds"]["EM"]["primary"]["minus_random"]) == {f"{m}|{c}-{x}" for m in ("llama8b", "qwen14b") for c, x in RB.F1_CMP}
        assert r["content_pairs"]["both_content_preserved"]["pairs"] == len(both) and r["content_pairs"]["all_audited"]["pairs"] == 150
        rep = st.p("further_analyses", "report", "robustness_change_kinds_content_pairs_report.md").read_text(encoding="utf-8")
        assert "right_to_wrong" in rep and "both content preserved" in rep
        # other_rates
        RC.step_prepare_other_rates(st, cfg)
        stops(RC.step_prepare_other_rates, st, cfg)                     # runs once
        info = C.read_json(st.p("further_analyses", "results", "prepare_other_rates.json"))
        assert all(v["mismatched"] == 0 for v in info["keep_checks"].values()) and set(info["keep_checks"]) == {f"{c}|{x}" for c in ("RL1", "RSC", "R") for x in RC.RATES}
        for rho in RC.RATES:
            pr = C.read_jsonl(st.p("further_analyses", f"prompts_other_rates_{rho}.jsonl"))
            assert {p["condition"] for p in pr} == set(RC.other_rates_C) and len({p["pid"] for p in pr}) == len(pr) == info["prompts_per_model"][str(rho)]
            for m in ("llama8b", "qwen14b"):
                fake_answers(st, "further_analyses", f"other_rates_{rho}", m, pr)
        RC.step_analyze_other_rates(st, cfg)
        other_rates = C.read_json(st.p("further_analyses", "results", "other_rates.json"))
        assert set(other_rates["rates"]) == {"0.75", "0.33"} and other_rates["rates"]["0.33"]["all_answers"]["phi|qwen14b|SC-RSC"]["n"] > 0
        spoil(st, ("length_matched_controls", "results", "length_matched_controls.json"), lambda d: up(d["squad"]["all_answers"]["gamma|qwen14b|L2-R"]), RC.step_analyze_other_rates, st, cfg)
        # word_choice
        RC.step_prepare_word_choice(st, cfg, "SC")
        stops(RC.step_prepare_word_choice, st, cfg, "SC")
        pr = C.read_jsonl(st.p("further_analyses", "prompts_word_choice_SC.jsonl"))
        assert {(p["rendering"], p["condition"]) for p in pr} == {("A", "P-SC"), ("A", "RP-SC"), ("A", "W-SC"), ("S", "W-SC")}
        q = next(p for p in pr if p["rendering"] == "A")
        assert "she be" in q["prompt"].split("Question: ")[1]   # the AAVE question
        for x in C.read_jsonl(st.p("further_analyses", "compress", "word_choice_SC.jsonl")):
            assert len(sv.tokens(x["P"])) == len(sv.tokens(x["RP"]))
        for m in ("llama8b", "qwen14b"):
            fake_answers(st, "further_analyses", "word_choice_SC", m, pr)
        RC.step_analyze_word_choice(st, cfg, "SC")
        word_choice = C.read_json(st.p("further_analyses", "results", "word_choice_SC.json"))
        assert set(word_choice["differences"]) == {f"{n}|{m}|{x}-{y}" for n in ("phi", "gamma") for m in ("llama8b", "qwen14b") for x, y in RC.word_choice_DIFFS}
        assert word_choice["primary"] == "projected_rebuilt-rebuilt" and set(C.read_json(st.p("further_analyses", "results", "prepare_word_choice_SC.json"))["words_kept"]) >= {"projected AAVE", "rebuilt AAVE"}
        # the primary comparison is the AAVE side alone: P against W, with the same SAE side
        ans = RC.saved_answers(st, ["llama8b"])["llama8b"]
        ans.update(RC.new_answers(st, "further_analyses", "word_choice_SC", "llama8b"))
        qs = [st.items()["questions"][i] for i in C.read_json(st.p("passage_only", "sets.json"))["primary"]]
        d = [float(RC.is_flip(ans[(x["pos"], "A", "P-SC")], ans[(x["pos"], "A", "U")])) - float(RC.is_flip(ans[(x["pos"], "A", "W-SC")], ans[(x["pos"], "A", "U")]))
             for x in qs if (x["pos"], "A", "P-SC") in ans]
        assert abs(sum(d) / len(d) - word_choice["differences"]["phi|llama8b|projected_rebuilt-rebuilt"]["estimate"]) < 1e-12
        spoil(st, ("passage_only", "results", "passage_only.json"), lambda d: up(d["primary"]["cells"]["phi|llama8b|SC"]), RC.step_analyze_word_choice, st, cfg, "SC")
        f = st.p("further_analyses", "gen", "word_choice_SC", "qwen14b", "shard_000.jsonl")
        C.write_jsonl(f, C.read_jsonl(f)[1:])                    # one answer missing
        stops(RC.step_analyze_word_choice, st, cfg, "SC")
        RC.step_speed(st, cfg)
        # nothing outside runs/further_analyses was changed
        assert all(p.read_bytes() == b for p, b in before.items())
        assert all("further_analyses" in p.parts for p in st.root.rglob("*") if p.is_file() and p not in before)


def test_sets_and_shards():
    assert RC.SETS == ("other_rates_0.75", "other_rates_0.33", "word_choice_SC", "word_choice_L2")
    assert all(set(RC.SHARDS[s.rsplit("_", 1)[0]]) == {"llama8b", "qwen14b", "mistral7b", "gemma9b"} for s in RC.SETS)
    assert set(RC.word_choice_variants("L2")) == {v for d in RC.word_choice_DIFFS for v in d}
    a = {(0, "S", "U"): "u", (0, "A", "U"): "v", (0, "S", "SC"): "s", (0, "A", "SC"): "n", (0, "A", "P-SC"): "p"}
    assert RC.variant_map(a, "SC", "P-SC") == {(0, "S", "U"): "u", (0, "A", "U"): "v", (0, "S", "X"): "s", (0, "A", "X"): "p"}
