"""Tests for scripts/heldout_rates.py and scripts/exploratory/selective_context_mechanism.py, on synthetic data."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tests", "scripts/exploratory", "scripts"):
    sys.path.insert(0, str(ROOT / p))

import numpy as np  # noqa: E402

import heldout_rates as HR  # noqa: E402
import selective_context_mechanism as SM  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402


def test_avg_ranks_ties():
    assert SM.avg_ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]


def test_spearman_matches_known_values():
    assert abs(SM.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(SM.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12
    assert SM.spearman([1, 1, 1], [1, 2, 3]) is None
    assert SM.spearman([1, 2], [1, 2]) is None


def test_cluster_spearman_interval_contains_estimate():
    rng = np.random.default_rng(0)
    pts = [(c, x, x + rng.normal(0, 0.5)) for c in range(40) for x in rng.normal(0, 1, 3)]
    r = SM.cluster_spearman(pts, 200, 86)
    assert r["clusters"] == 40 and r["points"] == 120
    assert r["ci95"][0] <= r["estimate"] <= r["ci95"][1]


def test_word_shift_is_half_the_span_difference():
    sae, dia = "They were happy at home today", "They was happy at the home today"
    s_scores = [float(i + 1) for i in range(len(sv.tokens(sae)))]
    d_scores = [float(3 * i + 2) for i in range(len(sv.tokens(dia)))]
    sh = SM.word_shift(sae, dia, s_scores, d_scores)
    ops = [o for o in sv.diff_ops(sv.tokens(sae), sv.tokens(dia)) if o.tag == "replace"]
    assert ops, "the example must contain a replaced span"
    for o in ops:
        a = np.mean(d_scores[o.j1:o.j2]); s = np.mean(s_scores[o.i1:o.i2])
        for j in range(o.j1, o.j2):
            assert abs(sh[j] - (s - a) / 2) < 1e-12
    assert set(sh) == {j for o in ops for j in range(o.j1, o.j2)}


def test_shifted_info_moves_a_span_unit_to_the_average():
    # a unit that is exactly the replaced span gets the mean of its AAVE and SAE scores; others move by their share
    info = [6.0, 2.0, 5.0]
    out = SM.shifted_info([[1], [0, 2], []], info, {1: -2.0, 2: 1.0})
    assert out == [4.0, 2.5, 5.0]


def test_unit_words_matches_scorer_analysis_matching():
    text = "She working at the store"
    units = ["She working", "at the store", ""]
    assert SM.unit_words(text, text, units) == [[0, 1], [2, 3, 4], []]


def test_flip_excess_and_paragraph_means():
    qs = [{"pos": 0}, {"pos": 1}]
    a = {}
    for q in (0, 1):
        for g in "SA":
            a[(q, g, "U")] = "x"
    a.update({(0, "S", "SC"): "x", (0, "A", "SC"): "y", (0, "S", "RSC"): "x", (0, "A", "RSC"): "x",
              (1, "S", "SC"): "y", (1, "A", "SC"): "y", (1, "S", "RSC"): "x", (1, "A", "RSC"): "y"})
    ex = SM.flip_excess(qs, {"llama8b": a})["llama8b"]
    assert ex == {0: 1.0, 1: -1.0}
    assert SM.paragraph_means(ex, {0: 7, 1: 7}) == {7: 0.0}


def test_heldout_rates_keys_and_rates():
    assert HR.key(3, "A", "SC", 0.33) == "squad:3:A:SC:0.33"
    assert HR.RATES == (0.75, 0.33) and HR.CONDS == ("SC", "RSC")
    assert "scripts/heldout_rates.py" in HR.FIXED and "scripts/heldout.py" in HR.FIXED


def test_heldout_rates_family_has_sixteen_tests_and_the_rule():
    rng = np.random.default_rng(1)
    qs = [{"pos": i, "answers": ["paris"]} for i in range(60)]   # not "a": SQuAD normalisation drops articles
    qmap = {i: i // 3 for i in range(60)}
    ans = {}
    for r in HR.RATES:
        for m in ("llama8b", "qwen14b", "mistral7b", "gemma9b"):
            a = {}
            for q in range(60):
                a[(q, "S", "U")] = a[(q, "A", "U")] = "paris"
                a[(q, "S", "SC")] = a[(q, "S", "RSC")] = "paris"
                a[(q, "A", "RSC")] = "paris"
                a[(q, "A", "SC")] = "rome" if rng.random() < 0.6 else "paris"
            ans[(r, m)] = a
    f = HR.family(qs, ans, qmap, 500, 86, 0.05)
    assert len(f["tests"]) == 16
    assert set(f["verdict"]) == {"phi|0.75", "phi|0.33", "gamma|0.75", "gamma|0.33"}
    assert all(v == "confirmed" for v in f["verdict"].values())
    try:
        HR.family(qs, {k: v for k, v in list(ans.items())[:4]}, qmap, 50, 86, 0.05)
    except SystemExit:
        pass
    else:
        raise AssertionError("a family with fewer than 16 tests must stop")
