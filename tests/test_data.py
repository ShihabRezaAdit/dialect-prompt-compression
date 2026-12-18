import numpy as np

from dialect_compression import data as D


def fake_records(n_par=500):
    recs = []
    for p in range(n_par):
        nq = 1 + (p % 4)
        for j in range(nq):
            recs.append({"id": f"q{p}_{j}", "title": f"T{p // 10}", "context": f"context {p}",
                         "question": f"question {p} {j}?", "answers": {"text": [f"ans{p}{j}"], "answer_start": [0]}})
    return recs


def test_paragraph_grouping_and_order():
    paras = D.squad_paragraphs(fake_records(20))
    assert [p["pnum"] for p in paras] == list(range(20))
    assert len(paras[3]["questions"]) == 4 and paras[3]["questions"][0]["qid"] == "q3_0"


def test_set_aside_sample_fixed_and_disjoint():
    paras = D.squad_paragraphs(fake_records())
    a, b = D.set_aside_sample(paras), D.set_aside_sample(paras)
    assert a == b
    assert len(a["passages"]) == 300 and len(a["questions"]) == 600
    assert len(a["trial_passages"]) == 10 and len(a["trial_questions"]) == 20
    pil = {p["pnum"] for p in a["passages"]}
    assert not pil & {p["pnum"] for p in a["trial_passages"]}
    assert all(len(paras[p["pnum"]]["questions"]) >= 2 for p in a["passages"])
    assert a["questions"][5]["ppos"] == 2 and a["questions"][5]["pos"] == 5


def test_real_aae_sample():
    set_aside = D.real_aae_sample(17479, 1, 200)
    study = D.real_aae_sample(17479, 201, 2200)
    assert len(set_aside) == 200 and len(study) == 2000 and not set(set_aside) & set(study)
    assert set_aside == [int(i) for i in np.random.default_rng(86).permutation(17479)[:200]]


