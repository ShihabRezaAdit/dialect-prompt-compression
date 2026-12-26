"""Tests for scripts/redial_rendered.py (ReDial, rendered versus speaker-written AAVE), on synthetic data."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tests", "scripts/exploratory", "scripts"):
    sys.path.insert(0, str(ROOT / p))

import redial_rendered as RR  # noqa: E402
from dialect_compression import redial  # noqa: E402
from dialect_compression.config import load  # noqa: E402

CFG = load(str(ROOT / "configs" / "main.yaml"))
MATH_S = ("Given a mathematics problem, determine the answer. Simplify your answer as much as possible and encode the final "
          "answer in <answer></answer> (e.g., <answer>1</answer>).\nQuestion: {p}\nAnswer:")
MATH_A = "Bet, so here's whatsup. Youn finna get a math problem, you gotta solve it.\nQuestion: {p}\nAnswer:"
LOGIC_S = ('Consider the following premises: "{p1}" Assuming no other commonsense or world knowledge, is the sentence "{p2}" '
           'necessarily true, necessarily false, or neither? Answer either "necessarily true", "necessarily false", or "neither". '
           'Encode the final answer in <answer></answer> (e.g., <answer>necessarily true</answer>).')
LOGIC_A = ('Aight, check this. You got \'em premises right here: "{p1}" Ain\'t no using no other commonsense or world knowledge, '
           'you gon\' try find out if the sentence "{p2}" necessarily true, necessarily false, or neither? Pick either "necessarily '
           'true", "necessarily false", or "neither". Then wrap that answer up in <answer></answer> (e.g., <answer>necessarily true</answer>).')


def stops(fn, *a, **k):
    try:
        fn(*a, **k)
    except SystemExit:
        return True
    return False


def math_pair(pos, s="Tom has 3 apples and buys 2 more. How many apples does he have?", a="Tom got 3 apples and he buy 2 more. How many he got?"):
    return {"task": "math", "row": pos, "pos": pos, "S": MATH_S.format(p=s), "A": MATH_A.format(p=a), "answer": "5"}


def logic_pair(pos):
    return {"task": "logic", "row": pos, "pos": pos, "answer": "necessarily true",
            "S": LOGIC_S.format(p1="All cats are animals. Tom is a cat.", p2="Tom is an animal."),
            "A": LOGIC_A.format(p1="All cats be animals. Tom a cat.", p2="Tom a animal.")}


def redial_items(pairs, revision=None):
    return {"pairs": pairs, "checksum": redial.items_checksum(pairs), "repo": CFG["redial"]["repo"],
            "revision": revision or CFG["redial"]["revision"]}


def full_pairs():
    pairs = [math_pair(i) for i in range(300)] + [logic_pair(300 + i) for i in range(362)]
    pairs += [{"task": "algorithm", "row": i, "pos": 662 + i, "S": "x", "A": "y", "answer": "z"} for i in range(5)]
    return pairs


def test_the_662_pairs_are_selected_reproducibly_and_the_revision_is_pinned():
    it = redial_items(full_pairs())
    a, b = RR.select_pairs(it, CFG), RR.select_pairs(json.loads(json.dumps(it)), CFG)
    assert len(a) == 662 and [p["pos"] for p in a] == [p["pos"] for p in b] == list(range(662))
    assert {p["task"] for p in a} == {"math", "logic"}
    assert stops(RR.select_pairs, redial_items(full_pairs(), revision="0" * 40), CFG)          # wrong revision
    bad = redial_items(full_pairs())
    bad["pairs"][0]["answer"] = "6"
    assert stops(RR.select_pairs, bad, CFG)                                                 # checksum no longer matches
    assert stops(RR.select_pairs, redial_items(full_pairs()[:661] + full_pairs()[662:]), CFG)   # 661 pairs


def test_render_jobs_render_the_original_problem_segments_with_their_own_seeds():
    jobs = RR.render_jobs([math_pair(7), logic_pair(8)], CFG)
    assert [j["job_id"] for j in jobs] == ["redial:7:0:RA", "redial:8:0:RA", "redial:8:1:RA"]
    assert [j["k"] for j in jobs] == [4_000_070, 4_000_080, 4_000_081]
    assert all(j["kind"] == "passage" and j["dialect"] == "A" for j in jobs)              # passage: the length check applies
    assert jobs[0]["text"] == "Tom has 3 apples and buys 2 more. How many apples does he have?"
    assert jobs[2]["text"] == "Tom is an animal."


def test_usable_rule_with_the_number_and_symbol_check():
    s = "If x + 2 = 5, what is x? Give 3.5 or 2."
    assert RR.symbols_kept(s, "If x + 2 = 5, what x is? Give 3.5 or 2.")
    assert not RR.symbols_kept(s, "If x + 2 = 6, what x is? Give 3.5 or 2.")          # a digit changed
    assert not RR.symbols_kept(s, "If x 2 = 5, what x is? Give 3.5 or 2.")            # a symbol dropped
    assert not RR.symbols_kept(s, "If x + 2 = 5, what x is? Give 35 or 2.")           # a number merged
    assert RR.segment_status(s, None) == "rendering"
    assert RR.segment_status(s, {"ok": False, "method": "failed"}) == "rendering"
    assert RR.segment_status(s, {"ok": False, "method": "too_long", "too_long_text": s}) == "length"
    assert RR.segment_status(s, {"ok": True, "text": s.replace("5", "6")}) == "symbol"
    assert RR.segment_status(s, {"ok": True, "text": s}) == "ok"
    p = logic_pair(8)
    ok = {"redial:8:0:RA": {"ok": True, "text": "All cats be animals. Tom a cat."}, "redial:8:1:RA": {"ok": True, "text": "Tom a animal."}}
    assert RR.pair_status(p, ok) == ("ok", ["All cats be animals. Tom a cat.", "Tom a animal."])
    assert RR.pair_status(p, {**ok, "redial:8:1:RA": {"ok": False, "method": "too_long"}}) == ("length", None)   # one segment is enough
    assert RR.pair_status(p, {"redial:8:0:RA": {"ok": False, "method": "too_long"}}) == ("rendering", None)      # reason order


def test_the_aave_template_and_the_prompt_are_unchanged():
    for p, segs in ((math_pair(1), ["Tom got 3 apples and he finna buy 2 more. How many apples he got?"]),
                    (logic_pair(2), ["All cats is animals. Tom be a cat.", "Tom a animal."])):
        q = RR.rendered_question(p, segs)
        tmpl_a = [t for t, prob in redial.split(p, "A") if not prob]
        assert [t for t, prob in redial.split({**p, "A": q}, "A") if not prob] == tmpl_a      # template text of the speaker-written item
        assert redial.problem_segments({**p, "A": q}, "A") == segs                          # only the problem text differs
        assert redial.prompt(q, CFG) == q + "\n\n" + CFG["redial"]["instruction"]
    assert stops(RR.rendered_question, logic_pair(3), ["only one segment"])


def test_rendered_random_deletion_uses_the_speaker_written_random_stream():
    p = logic_pair(9)
    a_jobs = {j["job_id"]: j for j in redial.compress_jobs([p], CFG) if j["rendering"] == "A" and j["compressor"] == "SC" and j["rho"] == 0.5}
    for i, seg in enumerate(["All cats be animals.", "Tom a animal."]):
        j = RR.sc_job(p, i, seg, CFG)
        ref = a_jobs[redial.job_key(9, "A", "SC", 0.5, i)]
        assert j["rendering"] == "A" and j["k_text"] == ref["k_text"] and j["job_id"] == redial.job_key(9, "RA", "SC", 0.5, i)


class FakeStudy:
    def __init__(self, root):
        self.root = Path(root)

    def p(self, exp, *parts):
        return self.root.joinpath(exp, *parts)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_saved_answers_are_reused_by_problem_id_from_every_shard_and_a_gap_stops():
    with tempfile.TemporaryDirectory() as d:
        st = FakeStudy(d)
        redial_rows = [{"pos": p, "rendering": g, "condition": c, "output": "<answer>5</answer>"} for p in (1, 2) for g in "SA" for c in ("U", "SC", "R")]
        write_rows(st.p("redial", "gen", "llama8b", "shard_000.jsonl"), [{"_meta": True}] + [r for r in redial_rows if r["pos"] == 1])
        write_rows(st.p("redial", "gen", "llama8b", "shard_001.jsonl"), [r for r in redial_rows if r["pos"] == 2])
        write_rows(st.p("length_matched_controls", "gen", "redial", "llama8b", "shard_000.jsonl"),
                   [{"pos": p, "rendering": g, "condition": c, "output": "x"} for p in (1, 2) for g in "SA" for c in ("RSC", "RL1")])
        ra = [{"pos": p, "rendering": "RA", "condition": c, "output": "y"} for p in (1, 2) for c in RR.CONDS]
        write_rows(st.p(RR.EXP, "gen", "llama8b", "shard_000.jsonl"), ra[:3])
        write_rows(st.p(RR.EXP, "gen", "llama8b", "shard_001.jsonl"), ra[3:])
        ans = RR.answers(st, "llama8b")
        assert set(ans) == {(p, g, c) for p in (1, 2) for g in RR.FORMS for c in RR.CONDS}     # R and RL1 are not read
        RR.require_complete(ans, [1, 2], "llama8b")
        assert stops(RR.require_complete, ans, [1, 2, 3], "llama8b")
        del ans[(2, "A", "RSC")]
        assert stops(RR.require_complete, ans, [1, 2], "llama8b")
        assert stops(RR.answers, st, "qwen14b")                                                      # no shards: stops loudly


def test_measures_are_differences_of_flips_paired_by_problem():
    sc = {}
    for g, u, c_sc, c_rsc in (("S", "1", "1", "1"), ("A", "1", "2", "1"), ("RA", "1", "2", "2")):
        sc[(5, g, "U")], sc[(5, g, "SC")], sc[(5, g, "RSC")] = {"answer": u}, {"answer": c_sc}, {"answer": c_rsc}
    v = RR.measures(sc, [5])[5]
    assert v["phi_A_SC"] == 1 and v["phi_RA_SC"] == 1 and v["phi_A_RSC"] == 0 and v["phi_RA_RSC"] == 1
    assert v["excess_A"] == 1 and v["excess_RA"] == 0
    assert v["phi_SC_RA_minus_A"] == 0 and v["excess_RA_minus_A"] == -1
