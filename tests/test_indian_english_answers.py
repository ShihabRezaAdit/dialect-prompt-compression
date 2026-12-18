"""Tests for scripts/exploratory/indian_english_answers.py (Indian English answers), on synthetic data."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tests", "scripts/exploratory", "scripts"):
    sys.path.insert(0, str(ROOT / p))

import indian_english_answers as XA  # noqa: E402

CFG = {"indian_english": {"dialect": "C", "dialect_class": "IndianDialect"}, "render": {"k_offsets": {"squad_question": 100000}}}
ITEMS = {"passages": [{"pos": 0, "context": "x"}, {"pos": 1, "context": "y"}, {"pos": 2, "context": "z"}],
         "questions": [{"pos": 0, "ppos": 0, "question": "Where did he go?", "answers": ["Paris"]},
                       {"pos": 1, "ppos": 1, "question": "Who came?", "answers": ["Maria"]},
                       {"pos": 2, "ppos": 2, "question": "What fell?", "answers": ["the rain"]},
                       {"pos": 3, "ppos": 0, "question": "When?", "answers": ["in May"]}]}
indian_english_R = {"passage:0:C": {"ok": True, "text": "He is going to Paris itself in May."},
       "passage:1:C": {"ok": True, "text": "Somebody only came."},          # gold answer lost
       "passage:2:C": {"ok": False, "text": None}}                         # not usable


def test_question_jobs_use_rendering_audit_question_seeds_and_skip_lost_answers():
    jobs = XA.question_jobs(ITEMS, indian_english_R, CFG)
    assert [j["pos"] for j in jobs] == [0, 3]
    assert [j["k"] for j in jobs] == [100000, 100003]
    assert all(j["job_id"] == f"question:{j['pos']}:C" and j["kind"] == "question" and j["dialect_class"] == "IndianDialect" for j in jobs)
    assert jobs[0]["text"] == "Where did he go?"


def test_primary_set_needs_passage_answer_and_question():
    rend = {**indian_english_R, "question:0:C": {"ok": True, "text": "Where he went?"}, "question:3:C": {"ok": False, "text": None}}
    assert XA.primary_c(ITEMS, rend, "C") == [0]


def test_sae_prompts_added_only_outside_the_aave_primary_set():
    assert XA.sae_added([0, 3, 7], {0, 5}) == [3, 7]


def test_conditions_and_comparisons():
    assert XA.CONDS == ("L1", "L2", "SC", "R", "RL1", "RSC")
    assert XA.CMP == (("L1", "RL1"), ("L2", "R"), ("SC", "RSC"))
    assert XA.OWN == {"RL1": "L1", "RSC": "SC"} and XA.RHO == 0.5
