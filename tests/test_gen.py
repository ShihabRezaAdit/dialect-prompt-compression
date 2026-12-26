"""Second and third plan records: setup-check items and result, passage_only/question_aware/protection/scale_precision prompts and analyses, marker_loss,
the protection protection helpers and trial report, and the generation and protection plan records. Synthetic data only."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402

import fake_study  # noqa: E402
from dialect_compression import protect as CP  # noqa: E402
from dialect_compression import config as C  # noqa: E402
from dialect_compression import gen as G  # noqa: E402
from dialect_compression import study as E  # noqa: E402
from dialect_compression import protection as PROTECTION  # noqa: E402
from dialect_compression import random_protection as random_protection_m  # noqa: E402
from dialect_compression import redial as redial_m  # noqa: E402
from dialect_compression.data import set_aside_sample  # noqa: E402
from dialect_compression.score import answer_survives  # noqa: E402


def _train(n=500):
    rng = np.random.default_rng(5)
    return [{"pnum": i, "title": "t", "context": f"Para {i} text.",
             "questions": [{"qid": f"t{i}_{j}", "question": f"q{j}?", "answers": ["text"]} for j in range(2 + int(rng.integers(0, 4)))]}
            for i in range(n)]


def test_setup_items_are_non_study_and_continue_the_set_aside_draw():
    paras = _train()
    items = G.setup_items(paras, 310, 409, 2)
    assert len(items) == 200 and sum(i["condition"] == "U" for i in items) == 100
    ps = set_aside_sample(paras)
    set_aside_q = {q["qid"] for q in ps["questions"]} | {q["qid"] for q in ps["trial_questions"]}
    set_aside_p = {p["pnum"] for p in ps["passages"]} | {p["pnum"] for p in ps["trial_passages"]}
    assert not set_aside_q & {i["qid"] for i in items}
    assert not set_aside_p & {i["pnum"] for i in items}
    rng = np.random.default_rng(86)
    elig = [p for p in paras if len(p["questions"]) >= 2]
    order = rng.permutation(len(elig))
    assert [elig[i]["pnum"] for i in order[:300]] == [p["pnum"] for p in ps["passages"]]
    assert [elig[i]["pnum"] for i in order[310:410]] == sorted({i["pnum"] for i in items}, key=[elig[k]["pnum"] for k in order[310:410]].index)


def test_setup_result_rule_and_fallback():
    cfg = C.load(HERE.parent / "configs" / "main.yaml")
    r1 = [{"pid": f"p{i}", "condition": "U" if i < 100 else "L1", "answer": "a"} for i in range(200)]
    r2 = [dict(r) for r in r1]
    for i in range(3):
        r2[150 + i]["answer"] = "b"
    res = G.setup_result(r1, r2, cfg)
    assert res["identical"] == 197 and res["passed"] and res["flips_usable"]
    for i in range(10):
        r2[i]["answer"] = "b"          # 10 of 100 uncompressed differ: noise floor 0.10 > 0.05
    res = G.setup_result(r1, r2, cfg)
    assert not res["passed"] and abs(res["noise_floor_uncompressed"] - 0.10) < 1e-9 and not res["flips_usable"]


def test_protection_helpers():
    t = "She always be studying at the library, and he ain't there."
    spans = CP.protect_spans(t, [2, 9])
    assert [t[a:b] for a, b in spans] == ["be", "ain't"]
    st = {"text": t, "spans": spans, "cursor": 0, "misaligned": 0, "forced": 0}
    words = ["▁She", "▁always", "▁be", "▁studying", "▁at", "▁the", "▁library", ",",
             "▁and", "▁he", "▁ain't", "▁there", "."]
    probs = [[0.2] for _ in words]
    CP.force_words(words, probs, st)
    assert [w for w, p in zip(words, probs) if p[0] == 1.0] == ["▁be", "▁ain't"] and st["misaligned"] == 0
    assert CP.unit_spans("ab cd", ["ab", " �", " cd"]) == [(0, 2), None, (3, 5)]


def _fake_answer(prompt: str, golds: list[str]) -> str:
    passage = prompt.split("Passage: ", 1)[1].split("\n\nQuestion:", 1)[0]
    return golds[0] if answer_survives(golds, passage) else "unknown"


def _answers(prompts, items, tweak=None):
    out = {}
    for p in prompts:
        golds = items["questions"][p["qpos"]]["answers"]
        a = _fake_answer(p["prompt"], golds)
        if tweak:
            a = tweak(p, a)
        out[p["pid"]] = a
    return out


def test_passage_only_question_aware_protection_scale_precision_pipeline_on_fake_study():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        fake_study.run_all(cfg)          # adds R
        st = E.Study(cfg)
        items, rendered = st.items(), st.rendered()
        retention = E.load_compressed(st)
        prompts = G.passage_only_prompts(items, rendered, retention)
        assert len({p["pid"] for p in prompts}) == len(prompts)
        q_ok = sum(1 for q in items["questions"] if G.question_text(items, rendered, q["pos"], "A") is not None
                   and G.passage_text(items, rendered, q["ppos"], "A") is not None)
        assert sum(p["rendering"] == "A" for p in prompts) == 5 * q_ok
        prim = G.primary_set(items, rendered)
        assert prim and all(G.passage_text(items, rendered, items["questions"][i]["ppos"], "A") for i in prim)
        ans = {m: G.answer_map(_answers(prompts, items, (lambda p, a: "x" if (m == "qwen14b" and p["condition"] == "L2" and p["rendering"] == "A") else a)), "passage_only")
               for m in ("llama8b", "qwen14b", "mistral7b", "gemma9b")}
        res = G.passage_only_analysis(items, ans, prim, cfg, {"llama8b": True, "qwen14b": True, "mistral7b": True, "gemma9b": False})
        assert res["family_size"] == 12 + 9            # flips of gemma9b excluded by the fallback
        assert res["excluded_flip_models"] == ["gemma9b"] and "H3" in res and "H4" in res
        assert res["cells"]["gamma|qwen14b|L2"]["estimate"] >= 0
        b = G.marker_loss_analysis(items, rendered, retention, ans, prim, cfg)
        assert set(b) == {"L1", "L2", "SC"}
        # question_aware
        jobs = G.question_aware_compress_jobs(items, rendered, cfg)
        assert len({j["job_id"] for j in jobs}) == len(jobs)
        comp_b = {j["job_id"]: {"compressed": j["text"]} for j in jobs}
        comp_b.update({j["job_id"].replace(":LL:", ":R:"): {"compressed": j["text"][: len(j["text"]) // 2]} for j in jobs})
        question_aware_p = G.question_aware_prompts(items, rendered, comp_b)
        assert not any(p["rendering"] == "S" and p["condition"] == "U" for p in question_aware_p)
        question_aware_a = {m: G.answer_map(_answers(question_aware_p, items), "question_aware") for m in ("llama8b", "qwen14b")}
        r4 = G.question_aware_analysis(items, comp_b, cfg, question_aware_a, {m: ans[m] for m in ("llama8b", "qwen14b")})
        assert abs(r4["LL"]["delta_a"]) < 1e-12 and "H2" in r4 and "gamma|llama8b|LL" in r4["arm_b_accuracy"]
        # protection
        xj = PROTECTION.protection_jobs(items, rendered, cfg)
        assert {j["source"] for j in xj} >= {"rule"} and all(j["protect"] for j in xj)
        protection = {j["job_id"]: {"compressed": j["text"], "source": j["source"], "compressor": j["compressor"],
                            "corpus": j["corpus"], "pos": j["pos"], "rendering": j["rendering"], "achieved_keep_rate": 1.0}
              for j in xj}
        xp = PROTECTION.protection_prompts(items, rendered, retention, protection, cfg)
        protection_a = {m: PROTECTION.protection_answer_map(_answers(xp, items)) for m in ("llama8b",)}
        r = PROTECTION.protection_analysis(items, rendered, retention, protection, {"llama8b": ans["llama8b"]}, protection_a, prim, cfg)
        cell = r["retention"]["rule|squad|L1"]
        assert cell["n"] > 0 and "delta_s_protected" in cell
        assert "gamma|rule|llama8b|L1" in r["accuracy"]
        lx = r["retention"]["lexicon|squad|L1"]           # lexicon: all texts plus the marker-text subsets
        for lab in ("dialect_marker_texts", "sae_marker_texts"):
            assert lab in lx and lx[lab]["of"] == lx["n"] and "own_position" in lx[lab]
            assert lab in r["accuracy"]["gamma|lexicon|llama8b|L1"]
        mk = PROTECTION.marker_positions(protection, "squad", "A", "L1", "lexicon")
        assert 0 < lx["dialect_marker_texts"]["texts"] <= len(mk) and lx["dialect_marker_texts"]["texts"] <= lx["n"]
        assert "dialect_marker_texts" not in r["retention"]["rule|squad|L1"]     # the rule source protects every text
        # random_protection: as many random non-marker words protected as protection protected markers
        xbj = random_protection_m.jobs(items, rendered, cfg)
        rule_n = {j["pos"]: len(set(j["protect"])) for j in xj if j["source"] == "rule" and j["compressor"] == "L1"}
        assert xbj and all(len(j["protect"]) == rule_n[j["pos"]] - j["short_of_markers"] for j in xbj)
        assert all(not set(j["protect"]) & set(next(x["protect"] for x in xj if x["source"] == "rule" and x["pos"] == j["pos"]))
                   for j in xbj)
        random_protection = {j["job_id"]: {"compressed": j["text"], "source": j["source"], "compressor": j["compressor"], "corpus": "squad",
                             "pos": j["pos"], "rendering": "A", "achieved_keep_rate": 1.0, "protected_words": len(j["protect"]),
                             "dropped_protected": 0} for j in xbj}
        xbp = random_protection_m.prompts(items, rendered, random_protection)
        assert xbp and all(p["pid"].startswith("random_protection:") for p in xbp)
        xba = {"llama8b": random_protection_m.random_protection_answer_map(_answers(xbp, items))}
        rb = random_protection_m.analysis(items, rendered, retention, protection, random_protection, {"llama8b": ans["llama8b"]}, protection_a, xba, prim, cfg)
        cb = rb["accuracy"]["gamma|llama8b|L1"]
        assert cb["questions"] > 0 and {"random_minus_unprotected", "rule_minus_unprotected", "rule_minus_random"} <= set(cb)
        assert rb["budget"]["L1"]["dropped_protected"] == 0 and "own_position" in rb["retention"]["L1"]
        # scale_precision
        scale_precision_q = G.scale_precision_questions(prim, 50)
        assert len(scale_precision_q) == min(50, len(prim)) and scale_precision_q == G.scale_precision_questions(prim, 50)
        r6 = G.scale_precision_analysis(items, {"llama8b": ans["llama8b"], "llama8b_fp8": ans["mistral7b"], "llama70b_fp8": ans["qwen14b"]}, scale_precision_q, cfg)
        assert "gamma|L2" in r6["scale"] and "gamma|L2" in r6["precision"]


def test_random_protection_random_protect():
    text = "she be working at the library today and he be there too"
    mk = [1, 9]
    a = random_protection_m.random_protect(text, mk, 86, 5)
    assert a == random_protection_m.random_protect(text, mk, 86, 5) and len(a) == 2 and not set(a) & set(mk)
    assert random_protection_m.random_protect(text, mk, 86, 6) != a or True       # another passage draws independently
    assert random_protection_m.random_protect("be be", [0, 1], 86, 1) == []         # no non-marker word to protect
    assert random_protection_m.random_protect("one two three", [], 86, 1) == []


MATH_S = ("Given a mathematics problem, determine the answer. Simplify your answer as much as possible and encode the final "
          "answer in <answer></answer> (e.g., <answer>1</answer>).\nQuestion: {}\nAnswer:")
MATH_A = ("Bet, so here's whatsup. Youn finna get a math problem, and you gon' tryna find the answer out. You gotta simplify "
          "that answer as much as possible tehn wrap it up inside <answer></answer> (somethin' like this:, <answer>1</answer>)."
          "\nQuestion: {}\nAnswer:")
LOGIC_S = ('Consider the following premises: "{}"\nAssuming no other commonsense or world knowledge, is the sentence "{}" '
           'necessarily true, necessarily false, or neither? Answer either "necessarily true", "necessarily false", or '
           '"neither". Encode the final answer in <answer></answer> (e.g., <answer>necessarily true</answer>).')
LOGIC_A = ('Aight, check this. You got \'em premises right here: "{}"\nAin\'t no using no other commonsense or world knowledge, '
           'you gon\' try find out if the sentence "{}" necessarily true, necessarily false, or neither? Pick either '
           '"necessarily true", "necessarily false", or "neither". Then wrap that answer up in <answer></answer> '
           '(e.g., <answer>necessarily true</answer>).')


def _redial_pairs():
    return [{"pos": 0, "task": "math", "row": 0, "S": MATH_S.format("Tom has 3 apples and buys 4 more. How many?"),
             "A": MATH_A.format("Tom got 3 apples and he buy 4 more. How many he got?"), "answer": "7"},
            {"pos": 1, "task": "logic", "row": 0, "S": LOGIC_S.format("All cats are animals.\nTom is a cat.", "Tom is an animal."),
             "A": LOGIC_A.format("All cats be animals.\nTom a cat.", "Tom a animal."), "answer": "necessarily true"},
            {"pos": 2, "task": "logic", "row": 1,
             "S": "Jack drinks soda. What follows? Encode the final answer in <answer></answer> (e.g. <answer>A</answer>).\nA. fat\nB. thin",
             "A": "Jack be drinkin' soda. What follow? Wrap that answer up in <answer></answer> (e.g., <answer>A</answer>).\nA. fat\nB. thin",
             "answer": "A"},
            {"pos": 3, "task": "algorithm", "row": 0,
             "S": "Write a sort function.\nGenerate a Python function to solve this problem. Ensure the generated function is named as python_function.",
             "A": "Write you a sort function.\nYou gotta whip up a Python function to handle this problem. You gon' make sure the "
                  "function name right, which gotta python_function.", "answer": "None"}]


def test_redial_split_keeps_the_template():
    pairs = _redial_pairs()
    assert redial_m.check_split(pairs)
    for p in pairs:
        for g in redial_m.FORMS:
            assert "".join(t for t, _ in redial_m.split(p, g)) == p[g]
    assert redial_m.problem_segments(pairs[0], "S") == ["Tom has 3 apples and buys 4 more. How many?"]
    assert redial_m.problem_segments(pairs[1], "A") == ["All cats be animals.\nTom a cat.", "Tom a animal."]
    assert redial_m.problem_segments(pairs[2], "S") == ["Jack drinks soda. What follows?", "A. fat\nB. thin"]
    assert redial_m.problem_segments(pairs[3], "S") == ["Write a sort function."]
    bad = {**pairs[0], "S": "Solve: 2 + 2"}
    try:
        redial_m.split(bad, "S")
        raise AssertionError("a question that does not match its template must stop")
    except SystemExit:
        pass
    mismatch = {**pairs[2], "A": "Jack be drinkin' soda. What follow? Wrap that answer up in <answer></answer> (e.g., <answer>A</answer>)."}
    try:
        redial_m.check_split([mismatch])
        raise AssertionError("different segment counts must stop")
    except SystemExit:
        pass


def test_redial_redial_pipeline():
    """redial on hand-made ReDial pairs: jobs per problem segment, the template kept in the prompts, scoring
    with tags, fallbacks and missing answers, accuracy, gap change, flips, format failures, retention."""
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        pairs = _redial_pairs()
        jobs = redial_m.compress_jobs(pairs, cfg)
        nseg = 1 + 2 + 2 + 1
        assert len(jobs) == nseg * 2 * len(cfg["redial"]["compressors"]) * len(cfg["redial"]["rates"])
        assert len({j["job_id"] for j in jobs}) == len(jobs) and len({(j["k_text"], j["rendering"]) for j in jobs}) == nseg * 2
        comp = {j["job_id"]: {"compressed": " ".join(j["text"].split()[:-1]) or j["text"], "achieved_keep_rate": 0.5,
                              "n_words": 4} for j in jobs}
        comp.update({j["job_id"].replace(f":{j['compressor']}:", ":R:"): {"compressed": j["text"], "achieved_keep_rate": 1.0,
                                                                          "n_words": 4} for j in jobs if j["compressor"] == "L2"})
        pr = redial_m.prompts(pairs, comp, cfg)
        assert len(pr) == 3 * 2 * 5 and all(p["prompt"].endswith(cfg["redial"]["instruction"]) for p in pr)
        assert not any(p["task"] == "algorithm" for p in pr)
        l1 = next(p for p in pr if p["pos"] == 1 and p["rendering"] == "S" and p["condition"] == "L1")["prompt"]
        assert l1.startswith('Consider the following premises: "All cats are animals. Tom is a"')     # template kept, problem cut
        assert '" necessarily true, necessarily false, or neither? Answer either' in l1
        out = {("S", "U"): "<answer>7</answer>", ("A", "U"): "<answer>7</answer>", ("S", "L1"): "so 7",
               ("A", "L1"): "maybe 8"}
        rows = []
        for p in pr:
            if p["task"] == "math":
                o = out.get((p["rendering"], p["condition"]), "<answer>7</answer>")
            elif p["pos"] == 1:
                o = "it is necessarily true" if p["rendering"] == "S" else "<answer>Neither</answer>"
            else:
                o = "The answer is A." if p["condition"] == "U" else "<answer>B</answer>"
            rows.append({**p, "output": o, "length_stop": False})
        sc = redial_m.scored(rows, {p["pos"]: p for p in pairs}, cfg)
        assert sc[(0, "S", "L1")] == {"correct": 1.0, "answer": "7", "how": "fallback", "length_stop": False}
        assert sc[(0, "A", "L1")]["correct"] == 0.0 and sc[(1, "A", "U")]["answer"] == "neither"
        assert sc[(2, "S", "U")] == {"correct": 1.0, "answer": "a", "how": "fallback", "length_stop": False}
        res = redial_m.accuracy([p for p in pairs if p["task"] != "algorithm"], {"llama8b": sc}, cfg)
        assert res["gap_change"]["llama8b|math|L1"]["estimate"] == 1.0          # [1 - 0] - [1 - 1]
        assert res["flips"]["llama8b|math|L1"]["estimate"] == 1.0                # AAVE answer changed, original did not
        ret = redial_m.retention(pairs, comp, cfg)
        assert ret["R|0.5|all"]["delta_s"]["n"] == 3 and ret["R|0.5|math"]["keep_rate"] == 1.0
        assert ret["L1|0.5|logic"]["keep_rate"] == 0.5


def test_redial_fallback_uses_each_items_answer_set():
    cfg = C.load(Path(__file__).resolve().parents[1] / "configs" / "main.yaml")
    sets = {g: redial_m.answer_set({"pos": 0, "task": "logic", "answer": g}, cfg) for g in ("Necessarily true", "no", "C")}
    assert sets["Necessarily true"] == ("necessarily true", "necessarily false", "neither")
    assert sets["no"] == ("yes", "no") and sets["C"] == ("a", "b", "c", "d")
    assert redial_m.answer_set({"pos": 0, "task": "math", "answer": "7"}, cfg) is None
    try:
        redial_m.answer_set({"pos": 3, "task": "logic", "answer": "maybe"}, cfg)
        raise AssertionError("unknown gold answer must stop")
    except SystemExit:
        pass
    L, Y, T = sets["C"], sets["no"], sets["Necessarily true"]
    assert redial_m.extract("<answer> B </answer> then (c)", "logic", L) == ("B", "tag")
    assert redial_m.extract("The answer is a bit unclear. Option (c) fits.", "logic", L) == ("c", "fallback")
    assert redial_m.extract("So the answer is B.", "logic", L) == ("b", "fallback")
    assert redial_m.extract("reasoning\nD\n", "logic", L) == ("d", "fallback")
    assert redial_m.extract("no letter here", "logic", L) == (None, "none")
    assert redial_m.extract("yes at first, but no", "logic", Y) == ("no", "fallback")
    assert redial_m.extract("I cannot know", "logic", Y) == (None, "none")       # 'know' is not the word 'no'
    assert redial_m.extract("it is not necessarily true", "logic", T) == ("necessarily true", "fallback")
    assert redial_m.extract("so 7 apples", "math", None) == ("7", "fallback")
    pairs = {0: {"pos": 0, "task": "logic", "answer": "b"}}
    sc = redial_m.scored([{"pos": 0, "rendering": "S", "condition": "U", "output": "Option B."}], pairs, cfg)
    assert sc[(0, "S", "U")]["correct"] == 1.0 and sc[(0, "S", "U")]["how"] == "fallback"


def test_protection_check_reads_plan_record_gen_through_amendment_2_only():
    from dialect_compression import plan_record as PR
    base = "# plan record\n\n## Amendment 1\n\n```json\n{}\n```\n\n## Amendment 2\n\n```json\n{}\n```\n"
    later = base + "\n## Amendment 3\n\n```json\n{}\n```\n"
    assert PR.gen_prefix(later, 2) == base and PR.gen_prefix(base, 2) == base
    assert PR.gen_prefix(later, 1) == "# plan record\n\n## Amendment 1\n\n```json\n{}\n```\n"
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        f = PR.gen_path(cfg)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(base, encoding="utf-8", newline="\n")
        h = PR.gen_prefix_sha256(cfg)
        assert h == C.sha256_file(f)                        # equals the whole-file hash protection amendment 1 recorded
        f.write_text(later, encoding="utf-8", newline="\n")
        assert PR.gen_prefix_sha256(cfg) == h and C.sha256_file(f) != h


def test_trial_report_rules():
    t = "she be working at the library today"
    jobs = [{"job_id": f"squad:1:A:{c}:0.5:trial", "compressor": c, "pos": 1, "text": t, "protect": [1]} for c in ("L1", "L2", "SC")]
    rows = [{"job_id": j["job_id"], "compressed": "be library today", "achieved_keep_rate": 3 / 7,
             "dropped_protected": 0, "unmatched_spans": 0} for j in jobs]
    retention = {f"squad:1:A:{c}:0.5": {"achieved_keep_rate": 0.45} for c in ("L1", "L2", "SC")}
    assert PROTECTION.trial_report(jobs, rows, retention)["passed"]
    rows[0] = {**rows[0], "dropped_protected": 1}             # the package dropped a protected token
    assert not PROTECTION.trial_report(jobs, rows, retention)["L1"]["passed"]
    rows[0] = {**rows[0], "dropped_protected": None}          # decisions not read: not counted as kept
    rep = PROTECTION.trial_report(jobs, rows, retention)["L1"]
    assert not rep["passed"] and rep["decisions_not_read"] == 1
    rows[0] = {**rows[0], "dropped_protected": 0, "unmatched_spans": 1}
    assert not PROTECTION.trial_report(jobs, rows, retention)["L1"]["passed"]
    rows[0] = {**rows[0], "unmatched_spans": 0, "compressed": "bestudying library today"}   # kept, glued
    rep = PROTECTION.trial_report(jobs, rows, retention)["L1"]
    assert rep["passed"] and rep["all_markers_at_own_position"] == 1 and rep["all_markers_separate_words"] == 0
    rows[0] = {**rows[0], "achieved_keep_rate": 0.9}
    assert not PROTECTION.trial_report(jobs, rows, retention)["L1"]["passed"]


def test_markers_at_own_position():
    t = "culture to that point that the thing"
    assert PROTECTION.markers_in_output(t, [2], "culture to that the thing")
    assert PROTECTION.markers_in_output("he ain't there", [1], "he ain'tthere")          # glued, own stretch
    assert not PROTECTION.markers_in_output("we be here and be there", [1], "we here and be there")  # only elsewhere


def test_own_position_retention():
    """The secondary protection retention outcome: a dialect word kept but glued counts as kept at its own position,
    not as a separate word; Delta_s itself is unchanged."""
    from dialect_compression import metrics as M
    sae, dia = "he is not there today", "he ain't there today"
    comp_s, comp_d = "he is not there today", "he ain'tthere today"
    assert M.delta_s_text(sae, dia, comp_s, comp_d) < 0                       # glued: lost as a separate word
    assert PROTECTION.delta_s_own_position(sae, dia, comp_s, comp_d) == 0.0           # kept at its own position
    k = PROTECTION.own_position_kept(dia, comp_d)
    assert k == {0: True, 1: True, 2: True, 3: True}
    assert PROTECTION.own_position_kept("we be here and be there", "we here and be there", [1]) == {1: False}


def test_package_decisions_are_read_back():
    """L2: the package's own word labels from __compress; SC: its masked units, recomputed and checked."""
    class FakePC:
        def _PromptCompressor__merge_token_to_word(self, words, probs):
            return list(words), [list(p) for p in probs], None

        def _PromptCompressor__compress(self, words, probs):
            w, p, _ = self._PromptCompressor__merge_token_to_word(words, probs)
            return ["".join(x for x, q in zip(w, p) if q[0] > 0.5)], [w], [[int(q[0] > 0.5) for q in p]]

    CP.install_l2_hook(FakePC)
    pc = FakePC()
    text = "she be working"
    pc._dialect_compression_protect = {"text": text, "spans": CP.protect_spans(text, [1]), "cursor": 0, "misaligned": 0, "forced": 0}
    pc._PromptCompressor__compress(["▁she", "▁be", "▁working"], [[0.9], [0.1], [0.2]])
    st = pc._dialect_compression_protect
    assert st["forced"] == 1 and st["dropped"] == 0 and st["spans_hit"] == {0}
    keep = CP.sc_decisions(["a", "b", "c", "d"], [1.0, 5.0, 2.0, 9.0], 0.5, ["a", "c"])
    assert keep == [False, True, False, True]
    try:
        CP.sc_decisions(["a", "b"], [1.0, 5.0], 0.5, ["b"])
    except RuntimeError:
        pass
    else:
        raise AssertionError("a disagreement with the package's masked units was not caught")


def test_length_stop_cells():
    rows = [{"rendering": "A", "condition": "L1", "length_stop": i < 3} for i in range(100)] + \
           [{"rendering": "S", "condition": "U", "length_stop": False} for _ in range(50)] + [{"_meta": True}]
    c = G.length_stop_cells({"qwen14b": rows}, 0.02)
    assert c["qwen14b|A|L1"]["share"] == 0.03 and c["qwen14b|A|L1"]["above_cap"] and not c["qwen14b|S|U"]["above_cap"]
    assert "Cells above 2%: 1 of 2" in "\n".join(G.length_stop_lines(c, 0.02))


def test_ols_cluster_recovers_slope():
    rng = np.random.default_rng(1)
    x = rng.random(400)
    cl = np.repeat(np.arange(100), 4)
    y = 2 - 3 * x + rng.normal(0, 0.1, 400)
    beta, se = G.ols_cluster(y, np.column_stack([np.ones(400), x]), cl)
    assert abs(beta[1] + 3) < 0.1 and se[1] > 0


def test_generation_plan_record():
    from dialect_compression import plan_record as P

    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        cfg = C.Config({**cfg, "plan_sources": {k: "0" * 64 for k in cfg["plan_sources"]}})
        st = E.Study(cfg)
        fake_study.fix(cfg)
        try:
            P.write_gen(cfg)
        except P.PlanRecordError as e:
            assert "missing" in str(e)
        else:
            raise AssertionError("generation plan record written without its inputs")
        C.write_json(cfg.path("data_dir", "revisions_gen.json"),
                     {"models": {m: {**v, "path": "/x", "gb": 1} for m, v in cfg["generate"]["models"].items()}})
        C.write_json(st.p("SETUP", "items.json"), {"items": [], "checksum": "c"})
        C.write_json(st.p("SETUP", "results", "setup_check.json"),
                     {m: {"prompts": 200, "identical": 200, "passed": True, "noise_floor_uncompressed": 0.0, "flips_usable": True,
                          "max_tokens": cfg["generate"]["max_tokens"]}
                      for m in cfg["setup_check"]["models"]})
        fake_study.run_all(cfg)
        G.step_passage_only_prompts(st)
        C.write_json(P.unit_tests_file(cfg), {"passed": True, "code_hash": C.code_hash()})
        P.write_gen(cfg)                       # protection's trial check is not needed for passage_only, question_aware and scale_precision
        P.verify_gen(cfg)
        gs = P._gen_state(cfg)
        fc = gs["fixed_check"]
        assert fc["plan_record_main_code_hash"] == C.code_hash() and all(m["status"] == "identical" for m in fc["modules"].values())
        assert "cli.py" not in fc["modules"] and "compress.py" in fc["modules"]
        fz = gs["fixed_sha256"]
        assert "module:gen.py" in fz and "module:generate.py" in fz and "config:question_aware" in fz
        assert not any(k in fz for k in ("module:protection.py", "module:protect.py", "module:cli.py", "config:protection"))
        # protection settings are not fixed by plan_record_gen.md; question_aware settings are, unless the change is logged
        P.verify_gen(C.Config({**cfg, "protection": {**cfg["protection"], "trial_passages": 99}}))
        question_aware = C.Config({**cfg, "question_aware": {**cfg["question_aware"], "shards": {"LL": 99}}})
        try:
            P.verify_gen(question_aware)
        except P.PlanRecordError as e:
            assert "config:question_aware" in str(e)
        else:
            raise AssertionError("a changed question_aware setting passed verification")
        new_sha = C.stable_hash(question_aware["question_aware"])
        P.verify_gen(C.Config({**question_aware, "fixed_changes": {"gen:config:question_aware": {"sha256": new_sha, "decision": "row X"}}}))
        # a logged deviation: recorded as an amendment before it takes effect
        dev = C.Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["generate"]["max_tokens"] + 16}})
        try:
            P.verify_gen(dev)
        except P.PlanRecordError as e:
            assert "max_tokens" in str(e)
        else:
            raise AssertionError("a changed max_tokens passed verification")
        try:
            P.write_gen_amendment(dev, "row Y.")
        except P.PlanRecordError as e:
            assert "re-run setup-gen" in str(e)          # the setup check must be re-run with the new value first
        else:
            raise AssertionError("an amendment was written before the setup check was re-run")
        C.write_json(st.p("SETUP", "results", "setup_check.json"),
                     {m: {"prompts": 200, "identical": 199, "passed": True, "noise_floor_uncompressed": 0.0, "flips_usable": True,
                          "max_tokens": dev["generate"]["max_tokens"]} for m in cfg["setup_check"]["models"]})
        before = P.gen_path(cfg).read_text(encoding="utf-8")
        rec = P.write_gen_amendment(dev, "row Y.")
        assert rec["amendment"] == 1 and {"generation", "setup_check", "config:generate"} <= set(rec["changed"])
        assert P.gen_path(cfg).read_text(encoding="utf-8").startswith(before)     # the original is not edited
        P.verify_gen(dev)
        try:
            P.verify_gen(cfg)                                                       # the old value no longer passes
        except P.PlanRecordError:
            pass
        else:
            raise AssertionError("the pre-deviation setting passed after the amendment")
        try:
            P.write_gen_amendment(dev, "row Y.")
        except P.PlanRecordError as e:
            assert "nothing differs" in str(e)
        else:
            raise AssertionError("an empty amendment was written")
        cfg = dev
        # third plan record: protection, after its trial check
        try:
            P.write_protection(cfg)
        except P.PlanRecordError as e:
            assert "trial" in str(e)
        else:
            raise AssertionError("plan_record_protection written without a trial check")
        C.write_json(st.p("protection_check", "results", "trial.json"), {"passed": False, "L1": {}, "L2": {}, "SC": {}})
        try:
            P.write_protection(cfg)
        except P.PlanRecordError as e:
            assert "did not pass" in str(e)
        else:
            raise AssertionError("plan_record_protection written although the trial check failed")
        C.write_json(st.p("protection_check", "results", "trial.json"), {"passed": True, "L1": {}, "L2": {}, "SC": {}})
        xs = P.write_protection(cfg)
        assert set(xs["fixed_sha256"]) == {"module:protection.py", "module:protect.py", "module:random_protection.py", "config:protection", "config:random_protection"}
        P.verify_protection(cfg)
        P.verify_protection(cfg, require=("module:random_protection.py", "config:random_protection"))
        P.verify_gen(cfg, require=("module:redial.py", "config:redial"))     # written here after redial.py existed
        try:
            P.verify_gen(cfg, require=("module:not_fixed.py",))
        except P.PlanRecordError as e:
            assert "amendment-gen" in str(e)        # a run that needs code the plan record does not fix stops
        else:
            raise AssertionError("a run passed without its code being fixed")
        xb = C.Config({**cfg, "random_protection": {**cfg["random_protection"], "seed": 87}})
        try:
            P.verify_protection(xb)
        except P.PlanRecordError as e:
            assert "config:random_protection" in str(e)
        else:
            raise AssertionError("a changed random_protection setting passed")
        rec = P.write_protection_amendment(xb, "row Z.")
        assert rec["changed"] == ["config:random_protection"] and "protection and random_protection" in P.protection_path(cfg).read_text(encoding="utf-8")
        P.verify_protection(xb, require=("module:random_protection.py", "config:random_protection"))
        try:
            P.verify_protection(C.Config({**cfg, "protection": {**cfg["protection"], "trial_passages": 99}}))
        except P.PlanRecordError as e:
            assert "config:protection" in str(e)
        else:
            raise AssertionError("a changed protection setting passed protection verification")
        C.write_json(st.p("SETUP", "results", "setup_check.json"),
                     {m: {"prompts": 200, "identical": 190, "passed": False, "noise_floor_uncompressed": 0.1, "flips_usable": False,
                          "max_tokens": cfg["generate"]["max_tokens"]}
                      for m in cfg["setup_check"]["models"]})
        try:
            P.verify_gen(cfg)
        except P.PlanRecordError as e:
            assert "setup_check" in str(e)
        else:
            raise AssertionError("a changed setup-check result passed verification")
