"""The numbers behind the paper's data figures, as CSV files in reproduce/output/figure_data/, from the result files
in results/summary/ (no new analysis). Run by reproduce/make_figures.py. Each CSV has a 'source' column naming the
result file its numbers come from.
"""
import csv
import json
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import OUT, load  # noqa: E402

DATA = OUT / "figure_data"
DATA.mkdir(parents=True, exist_ok=True)

WORD_CHOICE = ["L1", "L2", "SC", "R"]
OTHER_RATES = ["L1", "L2", "SC"]
RATES = ["0.75", "0.5", "0.33"]
MODELS = ["llama8b", "qwen14b", "mistral7b", "gemma9b"]


def J(p):
    return load(p)


def write(name, rows):
    with open(DATA / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def est(v, key="estimate"):
    return {"estimate": v[key], "ci_low": v["ci95"][0], "ci_high": v["ci95"][1]}


rendering_audit_s, rendering_audit_m, aud = J("rendering_audit/results/rendering_summary.json"), J("rendering_audit/results/rendering_markers.json"), J("rendering_audit/results/audit.json")
retention, passage_only, question_aware, mechanism = J("retention/results/retention.json"), J("passage_only/results/passage_only.json"), J("question_aware/results/question_aware.json"), J("mechanism/results/mechanism.json")
redial, lt = J("redial/results/redial.json"), J("window_tail/results/window_tail.json")
indian_english, protection, random_protection, rendered_vs_natural, scale_precision = (J("indian_english/results/indian_english.json"), J("protection/results/protection.json"), J("random_protection/results/random_protection.json"),
                       J("rendered_vs_natural/results/rendered_vs_natural.json"), J("scale_precision/results/scale_precision.json"))
S_retention, S_indian_english, S_redial, S_rendered_vs_natural = "retention/results/retention.json", "indian_english/results/indian_english.json", "redial/results/redial.json", "rendered_vs_natural/results/rendered_vs_natural.json"

# Fig01: retention at rho 0.5
write("Fig01_retention_by_compressor",
      [{"corpus": name, "compressor": c, "rho": 0.5, **est(retention["cells"][f"{corp}|{c}|0.5"]), "n": retention["cells"][f"{corp}|{c}|0.5"]["n"], "source": S_retention}
       for corp, name in [("squad", "SQuAD AAVE (rendered)"), ("tweets", "REAL-AAE (natural)")] for c in WORD_CHOICE])

# Fig02: dose-response, SQuAD AAVE, Indian English, REAL-AAE
rows = []
for c in WORD_CHOICE:
    for r in RATES:
        rows.append({"corpus": "SQuAD AAVE (retention)", "compressor": c, "rho": float(r), **est(retention["cells"][f"squad|{c}|{r}"]), "n": retention["cells"][f"squad|{c}|{r}"]["n"], "source": S_retention})
        rows.append({"corpus": "SQuAD Indian English (indian_english)", "compressor": c, "rho": float(r), **est(indian_english["main"]["cells"][f"{c}|{r}"]), "n": indian_english["main"]["cells"][f"{c}|{r}"]["n"], "source": S_indian_english})
        rows.append({"corpus": "REAL-AAE tweets (retention)", "compressor": c, "rho": float(r), **est(retention["cells"][f"tweets|{c}|{r}"]), "n": retention["cells"][f"tweets|{c}|{r}"]["n"], "source": S_retention})
write("Fig02_retention_by_keep_rate", rows)

# Fig03: across corpora at 0.5
rows = []
for c in WORD_CHOICE:
    rows.append({"corpus": "SQuAD AAVE", "compressor": c, **est(retention["cells"][f"squad|{c}|0.5"]), "n": retention["cells"][f"squad|{c}|0.5"]["n"], "source": S_retention})
    rows.append({"corpus": "SQuAD Indian English", "compressor": c, **est(indian_english["main"]["cells"][f"{c}|0.5"]), "n": indian_english["main"]["cells"][f"{c}|0.5"]["n"], "source": S_indian_english})
    v = rendered_vs_natural["cells"][f"{c}|0.5"]
    rows.append({"corpus": "Tweets, natural AAE", "compressor": c, **est(v["natural"]), "n": v["n"], "source": S_rendered_vs_natural})
    rows.append({"corpus": "Tweets, rendered AAVE", "compressor": c, **est(v["rendered"]), "n": v["n"], "source": S_rendered_vs_natural})
    w = redial["retention"][f"{c}|0.5|all"]["delta_s"]
    rows.append({"corpus": "ReDial, human-written AAVE", "compressor": c, **est(w), "n": w["n"], "source": S_redial})
write("Fig03_retention_across_corpora", rows)

# Fig04: rendered_vs_natural natural vs rendered by rate
rows = []
for c in WORD_CHOICE:
    for r in RATES:
        v = rendered_vs_natural["cells"][f"{c}|{r}"]
        for kind in ["natural", "rendered", "rendered_minus_natural"]:
            rows.append({"compressor": c, "rho": float(r), "series": kind, **est(v[kind]), "n": v["n"], "source": S_rendered_vs_natural})
write("Fig04_rendered_vs_natural_rendered_vs_natural", rows)

# Fig05: rendered_vs_natural matched features (comparable types)
rows = []
mf = rendered_vs_natural["matched_features"]
for t, tv in mf["types"].items():
    if not tv.get("comparable"):
        continue
    for corp in ["squad_rendered", "tweets_natural", "tweets_rendered"]:
        for c in WORD_CHOICE:
            v = tv["by_corpus"][corp][c]
            rows.append({"marker_type": t, "corpus": corp, "compressor": c, **est(v), "ops": v["ops"], "source": S_rendered_vs_natural + " (matched_features)"})
write("Fig05_rendered_vs_natural_matched_features", rows)

# Fig06: scorer_analysis survival difference by quintile of own score
rows = []
for corp in ["squad", "tweets"]:
    for c in OTHER_RATES:
        for q in mechanism["results"][corp][f"score_{c}"]["survival_by_quantile"]:
            rows.append({"corpus": corp, "scorer": c, "quintile": q["quantile"], "score_difference_mean": q["feature_mean"],
                         "survival_difference": q["survival_diff_mean"], "spans": q["ops"], "source": "mechanism/results/mechanism.json"})
write("Fig06_mechanism_quintiles", rows)

# Fig07 / Fig08: feature types (SQuAD AAVE, Indian English)
for name, d, src in [("Fig07_aave_feature_types", retention["by_feature_type"], S_retention), ("Fig08_indian_english_feature_types", indian_english["main"]["by_feature_type"], S_indian_english)]:
    rows = [{"feature_type": t, "compressor": c, "survival_difference": d[t][c]["mean"], "ops": d[t][c]["ops"], "source": src} for t in d for c in WORD_CHOICE]
    write(name, rows)

# Fig09: retention ratio r at 0.5
rows = []
for c in WORD_CHOICE:
    for lab, v, src in [("SQuAD AAVE", retention["ratio"][f"squad|{c}|0.5"], S_retention), ("REAL-AAE", retention["ratio"][f"tweets|{c}|0.5"], S_retention),
                        ("SQuAD Indian English", indian_english["main"]["ratio"][f"{c}|0.5"], S_indian_english)]:
        rows.append({"corpus": lab, "compressor": c, "estimate": v["r"], "ci_low": v["ci95"][0], "ci_high": v["ci95"][1], "n": v["n"], "source": src})
    w = redial["retention"][f"{c}|0.5|all"]["r"]
    rows.append({"corpus": "ReDial", "compressor": c, **est(w), "n": w["n"], "source": S_redial})
write("Fig09_retention_ratio", rows)

# Fig10: passage_only gap and flips
rows = []
P, R_ = passage_only["primary"]["cells"], passage_only["primary"]["reference_R"]
for meas in ["gamma", "phi"]:
    for m in MODELS:
        for c in WORD_CHOICE:
            v = P[f"{meas}|{m}|{c}"] if c != "R" else R_[f"{meas}|{m}|R"]
            rows.append({"measure": meas, "model": m, "compressor": c, **est(v), "holm_reject": v.get("holm", {}).get("reject", ""), "n": v["n"], "source": "passage_only/results/passage_only.json (primary)"})
write("Fig10_passage_only_gap_and_flips", rows)

# Fig11: passage_only F1 per condition
rows = []
acc = passage_only["accuracy_primary"]
for m in MODELS:
    for g in ["S", "A"]:
        for c in ["U", "L1", "L2", "SC", "R"]:
            v = acc[f"{m}|{g}|{c}"]
            rows.append({"model": m, "rendering": g, "condition": c, "F1": v["F1"], "EM": v["EM"], "n": v["n"], "source": "passage_only/results/passage_only.json (accuracy_primary)"})
write("Fig11_passage_only_accuracy", rows)

# Fig12: question_aware. Answer-survival difference as AAE question minus SAE question (the paper's convention): the stored delta_a is
# SAE minus AAE, so the estimate is negated and the interval bounds are negated and swapped.
rows = [{"panel": "delta_a", "model": "", "compressor": k, "estimate": -question_aware[k]["delta_a"], "ci_low": -question_aware[k]["ci95"][1], "ci_high": -question_aware[k]["ci95"][0], "n": question_aware[k]["n"], "source": "question_aware/results/question_aware.json"} for k in ["LL", "R"]]
for meas in ["gamma", "phi"]:
    for m in MODELS:
        v = question_aware["arm_b_accuracy"][f"{meas}|{m}|LL"]
        rows.append({"panel": meas, "model": m, "compressor": "LL", **est(v), "n": v["n"], "source": "question_aware/results/question_aware.json"})
write("Fig12_question_aware_arm_b", rows)

# Fig13: scale_precision
rows = []
for key in ["scale", "precision"]:
    for meas in ["gamma", "phi"]:
        for c in WORD_CHOICE:
            v = scale_precision[key][f"{meas}|{c}"]
            rows.append({"comparison": key, "measure": meas, "compressor": c, **est(v), "n": v["n"], "source": "scale_precision/results/scale_precision.json"})
write("Fig13_scale_precision_scale_precision", rows)

# Fig14: protection retention (+ random_protection random)
rows = []
for k, v in protection["retention"].items():
    src, corp, c = k.split("|")
    rows.append({"protection": src, "corpus": corp, "compressor": c, "state": "unprotected", **est(v["delta_s_unprotected"]), "source": "protection/results/protection.json"})
    rows.append({"protection": src, "corpus": corp, "compressor": c, "state": "protected", **est(v["delta_s_protected"]), "source": "protection/results/protection.json"})
for c in OTHER_RATES:
    v = random_protection["retention"][c]
    rows.append({"protection": "random (random_protection)", "corpus": "squad", "compressor": c, "state": "protected", **est(v["delta_s_protected"]), "source": "random_protection/results/random_protection.json"})
write("Fig14_protection_retention", rows)

# Fig15: protection vs random_protection accuracy
rows = []
for meas in ["gamma", "phi"]:
    for m in MODELS:
        for c in OTHER_RATES:
            v = random_protection["accuracy"][f"{meas}|{m}|{c}"]
            for kind in ["random_minus_unprotected", "rule_minus_unprotected", "rule_minus_random"]:
                rows.append({"measure": meas, "model": m, "compressor": c, "contrast": kind, **est(v[kind]), "n": v[kind]["n"], "source": "random_protection/results/random_protection.json"})
write("Fig15_protection_random_protection_accuracy", rows)

# Fig16: redial gap and flips (corrected)
rows = []
for meas, key in [("gap_change", "gap_change"), ("flips", "flips")]:
    for m in MODELS:
        for c in WORD_CHOICE:
            v = redial[key][f"{m}|all|{c}"]
            rows.append({"measure": meas, "model": m, "condition": c, **est(v), "n": v["n"], "source": S_redial})
write("Fig16_redial_gap_and_flips", rows)

# Fig17: redial accuracy (corrected)
rows = []
for m in MODELS:
    for g in ["S", "A"]:
        for c in ["U", "L1", "L2", "SC", "R"]:
            v = redial["accuracy"][f"{m}|all|{g}|{c}"]
            rows.append({"model": m, "form": {"S": "original", "A": "AAVE"}[g], "condition": c, **est(v), "n": v["n"], "source": S_redial})
write("Fig17_redial_accuracy", rows)

# Fig20: audit, both annotators (A = annotator 1, primary audit; B = annotator 2; both independent volunteers)
n_ = aud["n"]
agr = J("rendering_audit_agreement_v2/agreement.json")["inter_rater"]
rows = [{"annotator": "A", "label": "CONTENT_PRESERVED", "value": "YES (D5 as applied)", "count": aud["content_yes"], "share": aud["content_yes"] / n_, "ci_low": aud["content_yes_wilson95"][0], "ci_high": aud["content_yes_wilson95"][1], "source": "rendering_audit/results/audit.json"},
        {"annotator": "A", "label": "CONTENT_PRESERVED", "value": "YES (strict D5)", "count": aud["content_yes_strict_d5"], "share": aud["content_yes_strict_d5"] / n_, "ci_low": aud["content_yes_strict_wilson95"][0], "ci_high": aud["content_yes_strict_wilson95"][1], "source": "rendering_audit/results/audit.json"},
        {"annotator": "A", "label": "ANSWER_PRESERVED", "value": "YES", "count": aud["answer_yes"], "share": aud["answer_yes"] / n_, "ci_low": aud["answer_yes_wilson95"][0], "ci_high": aud["answer_yes_wilson95"][1], "source": "rendering_audit/results/audit.json"}]
rows += [{"annotator": "A", "label": "FLUENCY", "value": k, "count": aud["fluency"][k], "share": aud["fluency"][k] / n_, "ci_low": "", "ci_high": "", "source": "rendering_audit/results/audit.json"} for k in ["NONE", "MINOR", "SEVERE"]]
b_ = agr["content_yes_rate"]["B"]
rows.append({"annotator": "B", "label": "CONTENT_PRESERVED", "value": "YES (D5 as applied)", "count": b_["yes"], "share": b_["share"], "ci_low": b_["wilson95"][0], "ci_high": b_["wilson95"][1], "source": "rendering_audit_agreement_v2/agreement.json"})
fl = agr["FLUENCY"]                                    # 3x3 table, rows A, columns B: B's counts are the column sums
for j, k in enumerate(fl["categories"]):
    c = sum(row[j] for row in fl["table_rows_A"])
    rows.append({"annotator": "B", "label": "FLUENCY", "value": k, "count": c, "share": c / n_, "ci_low": "", "ci_high": "", "source": "rendering_audit_agreement_v2/agreement.json"})
for r in rows:
    r["n"] = n_
write("Fig20_audit_labels", rows)

# Fig21: rendering methods
rows = []
for lab, v, src in [("AAVE passages (rendering_audit)", rendering_audit_s["passage_A"], "rendering_audit/results/rendering_summary.json"), ("Indian English passages (indian_english)", indian_english["rendering"]["passage_C"], S_indian_english)]:
    for k in ["whole", "sentence_fallback", "no_coref", "too_long", "failed"]:
        rows.append({"texts": lab, "method": k, "count": v[k], "n": v["n"], "source": src})
write("Fig21_rendering_methods", rows)

# Fig22: L1 window vs tail keep rate at 0.5
rows = []
for k in ["squad|S|0.5", "squad|A|0.5", "tweets|SAE|0.5", "tweets|AAE|0.5"]:
    corp, side, r = k.split("|")
    for z in ["window", "tail", "straddle"]:
        v = lt["keep_by_region"][k][z]
        rows.append({"corpus": corp, "side": side, "rho": 0.5, "region": z, "keep_rate_words": v["keep_rate_words"], "words": v["words"], "source": "window_tail/results/window_tail.json"})
write("Fig22_l1_window_tail", rows)

# Fig23: length stops (passage_only, question_aware)
rows = []
for k, v in passage_only["length_stop_cells"].items():
    m, g, c = k.split("|")
    rows.append({"experiment": "passage_only", "model": m, "rendering": g, "condition": c, "share": v["share"], "answers": v["answers"], "source": "passage_only/results/passage_only.json"})
for k, v in question_aware["length_stop_cells"].items():
    m, g, c = k.split("|")
    rows.append({"experiment": "question_aware", "model": m, "rendering": g, "condition": c, "share": v["share"], "answers": v["answers"], "source": "question_aware/results/question_aware.json"})
write("Fig23_length_stops", rows)

# Fig24: passage-only compression, compressor minus random deletion (exploratory), with random deletion's own value
vsr = J("passage_only_vsR/results/passage_only_vs_random.json")
rows = []
for part in ["all_answers", "without_length_stops"]:
    for k, v in vsr[part].items():
        meas, m, c = k.split("|")
        if c == "L1":
            rows.append({"answers": part, "measure": meas, "model": m, "series": "R_own", **est(v["random"]), "n": v["random"]["n"], "source": "passage_only_vsR/results/passage_only_vs_random.json"})
        rows.append({"answers": part, "measure": meas, "model": m, "series": f"{c}_minus_R", **est(v["compressor_minus_random"]), "n": v["compressor_minus_random"]["n"], "source": "passage_only_vsR/results/passage_only_vs_random.json"})
# ... and each compressor minus random deletion of its own length (robustness analyses); the rows above stay, the paper's figure script reads them
check, S_robustness = J("Robustness/length_matched_controls/results/length_matched_controls.json"), "Robustness/length_matched_controls/results/length_matched_controls.json"
for part in ["all_answers", "without_length_stops"]:
    for meas in ["phi", "gamma"]:
        for m in MODELS:
            cells = check["squad"][part]
            for c in ["RL1", "RL1W", "RSC"]:
                v = cells[f"{meas}|{m}|{c}"]
                rows.append({"answers": part, "measure": meas, "model": m, "series": f"{c}_own", **est(v), "n": v["n"], "source": S_robustness})
            for c, rc in [("L1", "RL1"), ("L1", "RL1W"), ("SC", "RSC")]:
                v = cells[f"{meas}|{m}|{c}-{rc}"]
                rows.append({"answers": part, "measure": meas, "model": m, "series": f"{c}_minus_{rc}", **est(v), "n": v["n"], "source": S_robustness})
            chk, old = cells[f"{meas}|{m}|L2-R"], vsr[part][f"{meas}|{m}|L2"]["compressor_minus_random"]
            assert abs(chk["estimate"] - old["estimate"]) < 1e-12, "LLMLingua-2 minus random differs between the two result files"
write("Fig24_compressor_minus_random", rows)

# Fig26: F1 gain over each compressor's own length-matched random deletion, SAE and AAE (robustness analyses)
rows = []
for m in MODELS:
    for g in ["S", "A"]:
        for c, rc in [("L1", "RL1"), ("L2", "R"), ("SC", "RSC")]:
            v = check["squad"]["levels"]["f1_minus_random"][f"{m}|{g}|{c}-{rc}"]
            rows.append({"model": m, "rendering": g, "compressor": c, "random": rc, **est(v), "n": v["n"], "source": S_robustness})
write("Fig26_f1_gain_over_random", rows)

# Fig25: gold-answer survival (SQuAD) and every-number-kept (ReDial), exploratory
srv = J("passage_only_survival/results/answer_survival.json")
rows = []
for c in WORD_CHOICE:
    v = srv["squad_answer_survival"][c]
    for side, key in [("SAE", "SAE"), ("AAE", "AAVE")]:
        rows.append({"panel": "squad_answer_survival", "compressor": c, "side": side, **est(v[key]), "n": v[key]["n"], "source": "passage_only_survival/results/answer_survival.json"})
    v = srv["redial_math_numbers_kept"][c]
    for side, key in [("SAE", "original"), ("AAE", "AAVE")]:
        rows.append({"panel": "redial_numbers_kept", "compressor": c, "side": side, **est(v[key]), "n": v[key]["n"], "source": "passage_only_survival/results/answer_survival.json"})
write("Fig25_answer_survival", rows)

# ---------------------------------------------------------------- further analyses and the held-out test (8 December 2026)
S_HO, S_other_rates, S_C12, S_recomp, S_remedy = "Robustness/heldout/results/heldout.json", *(f"Robustness/further_analyses/results/{x}.json" for x in ("other_rates", "change_kinds_content_pairs", "recomp", "remedy"))
ho, rc3, rc12, rc7, rc8 = (J(x) for x in (S_HO, S_other_rates, S_C12, S_recomp, S_remedy))
rc4 = {c: J(f"Robustness/further_analyses/results/word_choice_{c}.json") for c in ("SC", "L2")}

# Fig27: held-out test next to the same comparisons on the validation passages (validation word choice: not cut to equal length)
rows = []
for meas in ["phi", "gamma"]:
    for m in MODELS:
        for fam in "AB":
            v = ho["families"][fam]["tests"][f"{meas}|{m}"]
            rows.append({"passages": "heldout", "family": fam, "measure": meas, "model": m, **est(v), "n": v["n"], "holm_p": v["holm"]["p_holm"], "source": S_HO})
        for fam, v, src in [("A", check["squad"]["all_answers"][f"{meas}|{m}|SC-RSC"], S_robustness), ("B", rc4["SC"]["differences"][f"{meas}|{m}|projected_rebuilt-rebuilt"], "Robustness/further_analyses/results/word_choice_SC.json")]:
            rows.append({"passages": "validation", "family": fam, "measure": meas, "model": m, **est(v), "n": v["n"], "holm_p": "", "source": src})
write("Fig27_heldout_test", rows)

# Fig28: each compressor minus random deletion of its own length at three keep rates
rows = []
for rho in RATES:
    cells, src = (rc3["0.5"] if rho == "0.5" else rc3["rates"][rho])["all_answers"], S_other_rates
    for meas in ["phi", "gamma"]:
        for c, rc in [("L1", "RL1"), ("L2", "R"), ("SC", "RSC")]:
            for m in MODELS:
                v = cells[f"{meas}|{m}|{c}-{rc}"]
                rows.append({"rho": rho, "measure": meas, "compressor": c, "random": rc, "model": m, **est(v), "n": v["n"], "source": src})
write("Fig28_minus_random_by_keep_rate", rows)

# Fig29: kinds of answer changes, AAE minus SAE, compressor minus random deletion of its own length
rows = []
for c, rc in [("L1", "RL1"), ("L2", "R"), ("SC", "RSC")]:
    for m in MODELS:
        for k, v in rc12["change_kinds"]["EM"]["primary"]["minus_random"][f"{m}|{c}-{rc}"].items():
            rows.append({"compressor": c, "random": rc, "model": m, "kind": k, **est(v), "n": v["n"], "source": S_C12})
write("Fig29_kinds_of_answer_changes", rows)

# Fig30: whose words: the word-choice test for Selective Context and LLMLingua-2, its held-out version, and the practical remedy
rows = []
for meas in ["phi", "gamma"]:
    for m in MODELS:
        for lab, c, v, src in [("word_choice", "SC", rc4["SC"]["differences"][f"{meas}|{m}|projected_rebuilt-rebuilt"], "Robustness/further_analyses/results/word_choice_SC.json"),
                               ("word_choice_heldout_equal_length", "SC", ho["families"]["B"]["tests"][f"{meas}|{m}"], S_HO),
                               ("practical_remedy_equal_length", "SC", rc8["squad"][f"{meas}|{m}|QE-WE"], S_remedy),
                               ("word_choice", "L2", rc4["L2"]["differences"][f"{meas}|{m}|projected_rebuilt-rebuilt"], "Robustness/further_analyses/results/word_choice_L2.json")]:
            rows.append({"test": lab, "compressor": c, "measure": meas, "model": m, **est(v), "n": v["n"], "source": src})
write("Fig30_word_choice_and_remedy", rows)

# Fig31: RECOMP: marker survival next to the other compressors, and its flip-rate difference and gap change, own and minus controls
rows = []
for c in ["L1", "L2", "SC"]:
    v = retention["cells"][f"squad|{c}|0.5"]
    rows.append({"panel": "survival", "series": c, "model": "", **est(v), "n": v["n"], "source": "retention/results/retention.json"})
v = rc7["delta_s"]["RE"]
rows.append({"panel": "survival", "series": "RE", "model": "", **est(v), "n": v["n"], "source": S_recomp})
for meas in ["phi", "gamma"]:
    for ser in ["RE", "RE-RW", "RE-RS"]:
        for m in MODELS:
            v = rc7["all_answers"][f"{meas}|{m}|{ser}"]
            rows.append({"panel": meas, "series": ser, "model": m, **est(v), "n": v["n"], "source": S_recomp})
write("Fig31_recomp", rows)
print("written:", sorted(p.name for p in DATA.glob("*.csv")))
