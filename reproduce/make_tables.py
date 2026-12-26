"""Write every generated table of the paper (LaTeX, booktabs) from the result files in results/summary/.

Usage: python reproduce/make_tables.py [--check]
Writes reproduce/output/tables/<table>.tex and SOURCES.md (the result files behind each table). With --check it also
compares every table with the paper's version in reproduce/expected/tables/ and exits 1 on any difference.
"""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import REPO as ROOT, OUT, EXPECTED, load  # noqa: E402
from paper_names import SHORT  # noqa: E402

GEMMA9B, OTHER_RATES = ["llama8b", "qwen14b", "mistral7b", "gemma9b"], ["L1", "L2", "SC"]
PROV = []


def src(rel):
    return load(rel)


def sg(x, d=1):
    s = f"{abs(x):.{d}f}"
    return ("+" if x >= 0 else "\\textminus{}") + s


def neg(c):
    """The same cell with the opposite sign (AAE minus SAE): estimate and interval bounds negated."""
    out = dict(c)
    for k in ("estimate", "delta_a"):
        if c.get(k) is not None:
            out[k] = -c[k]
    for k in ("ci95", "ci90"):
        if c.get(k) is not None:
            out[k] = [-c[k][1], -c[k][0]]
    return out


def ci(c, k="ci95", sc=100):
    return f"[{sg(sc * c[k][0])}, {sg(sc * c[k][1])}]"


def rng(vals):
    return f"{sg(min(vals))} to {sg(max(vals))}"




def write(name, body, sources):
    PROV.append((name, sources))
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / f"{name}.tex").write_text(body.rstrip("\n") + "\n", encoding="utf-8")


def up(ci90):
    """Smallest margin (pp) at which the TOST equivalence still holds: the larger absolute 90% bound, rounded up to 1 decimal."""
    import math
    return f"{math.ceil(1000 * max(abs(x) for x in ci90) - 1e-9) / 10:.1f}"


def tests():
    """Appendix table 'Tests fixed before the main experiments': each test in plain words, its estimate and what the
    fixed decision rule found. Wording of the last column follows the decision flags in the result files."""
    retention, passage_only, question_aware = src("retention/results/retention.json"), src("passage_only/results/passage_only.json"), src("question_aware/results/question_aware.json")
    rows = []
    for code, c in (("H1a", "L1"), ("H1b", "L2"), ("H1d", "SC")):
        f = retention["F1"][c]
        if code == "H1a" or retention[code]["supported"]:
            found = "AAE markers kept more often" if f["estimate"] > 0 else "AAE markers kept less often"
        else:
            found = "no difference detected"
        rows.append((f"Does {SHORT[c]} keep AAE marker words and their SAE counterparts at different rates?",
                     "survival difference, rendered SQuAD (pp)", f"{sg(100 * f['estimate'])} {ci(f)}", found))
    h = retention["H1c"]
    rows.append(("Does length-matched random deletion keep AAE and SAE words at the same rate?",
                 "survival difference, random deletion (pp)", f"{sg(100 * h['estimate'])} {ci(h, 'ci90')}\\textsuperscript{{a}}",
                 ("equivalent within $\\pm$3 pp" + f"\\chg{{; still at $\\pm${up(h['ci90'])} pp}}") if h["supported"] else "not shown to be equivalent"))
    q = question_aware["LL"]
    rows.append(("Does an AAE question change whether the gold answer survives question-aware compression?",
                 "answer-survival difference, question-aware compression (pp)", f"{sg(-100 * q['delta_a'])} {ci(neg(q), 'ci90')}\\textsuperscript{{a}}",
                 ("no difference detected; " if not question_aware["H2"]["supported"] else "difference detected; ")
                 + (("equivalent within $\\pm$3 pp" + f"\\chg{{; still at $\\pm${up(q['ci90'])} pp}}") if q["equivalent"] else "not shown to be equivalent")))
    p = passage_only["primary"]
    w, n = p["H3"]["positive_significant"], p["H3"]["negative_significant"]
    rows.append(("Does compression widen the accuracy gap between SAE and AAE?", "gap change, 12 model--compressor settings (F1 points)",
                 f"{w} wider, {n} narrower", "no consistent direction" if not (p["H3"]["supported_widening"] or p["H3"]["supported_narrowing"])
                 else ("wider in most settings" if p["H3"]["supported_widening"] else "narrower in most settings")))
    fl = [100 * p["cells"][f"phi|{m}|{c}"]["estimate"] for m in GEMMA9B for c in OTHER_RATES]
    k = p["H4"]["positive_significant"]
    rows.append(("Does compression change AAE answers more often than SAE answers?", "flip difference, 12 model--compressor settings (pp)",
                 f"{k} of 12 higher, {rng(fl)}", f"more often for AAE in {k} of 12 settings"))
    rej = sum(passage_only["marker_loss"][c]["holm"]["reject"] for c in OTHER_RATES)
    rows.append(("Do questions that lose more AAE markers lose more accuracy?", "marker-loss slope, 3 compressors",
                 f"{rej} of 3 distinguishable from zero", "no link shown; a modest link not ruled out" if rej == 0 else f"relation detected for {rej} of 3"))
    body = ["\\begin{tabular}{@{}p{4.9cm}p{3.6cm}p{2.9cm}p{3.2cm}@{}}", "\\toprule",
            "Test & Measure & Estimate & What the decision rule found \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("tests", "\n".join(body), ["retention/results/retention.json", "passage_only/results/passage_only.json", "question_aware/results/question_aware.json"])


def protection():
    protection, xb = src("protection/results/protection.json"), src("random_protection/results/random_protection.json")
    body = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
            " & \\multicolumn{2}{c}{Survival difference (pp)} & \\multicolumn{3}{c}{Gap change, range over 4 models (F1 points)} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}",
            "Compressor & none & rule & rule $-$ none & rule $-$ random & lexicon $-$ none \\\\", "\\midrule"]
    for c in OTHER_RATES:
        r = protection["retention"][f"rule|squad|{c}"]
        a = [100 * xb["accuracy"][f"gamma|{m}|{c}"]["rule_minus_unprotected"]["estimate"] for m in GEMMA9B]
        b = [100 * xb["accuracy"][f"gamma|{m}|{c}"]["rule_minus_random"]["estimate"] for m in GEMMA9B]
        l = [100 * protection["accuracy"][f"gamma|lexicon|{m}|{c}"]["estimate"] for m in GEMMA9B]
        body.append(f"{SHORT[c]} & {sg(100 * r['delta_s_unprotected']['estimate'])} & {sg(100 * r['delta_s_protected']['estimate'])} & "
                    f"{rng(a)} & {rng(b)} & {rng(l)} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("protection", "\n".join(body), ["protection/results/protection.json", "random_protection/results/random_protection.json"])


def protection_main():
    """Main-text table (Section 6.4): survival difference without and with rule-based protection, and the range over four models
    of the gap change, rule-based minus no protection and rule-based minus random-word protection (same cells as 'protection').
    The two range columns are narrow paragraph columns, so a range wraps after 'to' instead of widening the table."""
    protection, xb = src("protection/results/protection.json"), src("random_protection/results/random_protection.json")
    R = ">{\\raggedright\\arraybackslash}p{1.1cm}"
    body = ["\\begin{tabular}{@{}lrr" + R + R + "@{}}", "\\toprule",
            " & \\multicolumn{2}{c}{Survival (pp)} & \\multicolumn{2}{l}{Gap change (F1)} \\\\",
            " & \\multicolumn{2}{c}{protection} & \\multicolumn{2}{l}{rule minus} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
            "Compressor & none & rule & none & random words \\\\", "\\midrule"]
    for c in OTHER_RATES:
        r = protection["retention"][f"rule|squad|{c}"]
        a = [100 * xb["accuracy"][f"gamma|{m}|{c}"]["rule_minus_unprotected"]["estimate"] for m in GEMMA9B]
        b = [100 * xb["accuracy"][f"gamma|{m}|{c}"]["rule_minus_random"]["estimate"] for m in GEMMA9B]
        body.append(f"{SHORT[c]} & {sg(100 * r['delta_s_unprotected']['estimate'])} & {sg(100 * r['delta_s_protected']['estimate'])} & "
                    f"{rng(a)} & {rng(b)} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("protection-main", "\n".join(body), ["protection/results/protection.json", "random_protection/results/random_protection.json"])


def bound(x):
    """ """
    v = 100 * x
    return sg(v, 2) if round(v, 1) == 0 else sg(v)


def key_results():
    """Main-text table (Sections 5.1 and 6.4): Selective Context in four models. Held-out excess over random deletion of its
    own length (family A of the held-out test, confirmatory) and the gap change under rule-based protection minus no
    protection and minus random-word protection (exploratory, validation passages). Full-width table, one line per model."""
    h = src(HO)["families"]["A"]["tests"]
    xb = src("random_protection/results/random_protection.json")["accuracy"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            " & \\multicolumn{2}{l}{Held-out, minus own-length} & \\multicolumn{2}{l}{Protection, gap (F1),} \\\\",
            " & \\multicolumn{2}{l}{random (confirmatory)} & \\multicolumn{2}{l}{rule minus (exploratory)} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
            "Model & Flips (pp) & Gap (F1) & none & random words \\\\", "\\midrule"]
    for m in GEMMA9B:
        cells = [h[f"phi|{m}"], h[f"gamma|{m}"], xb[f"gamma|{m}|SC"]["rule_minus_unprotected"], xb[f"gamma|{m}|SC"]["rule_minus_random"]]
        body.append(f"{MNAME[m]} & " + " & ".join(f"{sg(100 * c['estimate'])} [{bound(c['ci95'][0])}, {bound(c['ci95'][1])}]" for c in cells) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("key-results", "\n".join(body), [HO, "random_protection/results/random_protection.json"])


WORD_CHOICE = ["L1", "L2", "SC", "R"]
RATES = ["0.75", "0.5", "0.33"]
NAME = dict(SHORT, R="Random deletion")


def est(c, sc=100):
    """'estimate [low, high]' with a 95% interval, or 'none' when the cell is empty."""
    if not c or c.get("estimate") is None:
        return "none"
    return f"{sg(sc * c['estimate'])} {ci(c)}"


def n_(x):
    return f"{x:,}".replace(",", "{,}")


def rate_header(first):
    return f"{first} & keep rate 0.75 & keep rate 0.50 & keep rate 0.33 \\\\"


def retention_all():
    """Appendix: survival difference for every corpus, compressor and keep rate, with the retention ratio at 0.50."""
    retention = src("retention/results/retention.json")
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Compressor & keep rate 0.75 & keep rate 0.50 & keep rate 0.33 & ratio $r$ at 0.50 \\\\"]
    for corpus, label in (("squad", "Rendered AAE (SQuAD passages)"), ("tweets", "Natural AAE (REAL-AAE tweets)")):
        n = retention["cells"][f"{corpus}|L1|0.5"]["n"]
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}, n = {n_(n)}}}}} \\\\"]
        for c in WORD_CHOICE:
            r = retention["ratio"][f"{corpus}|{c}|0.5"]
            rr = f"{r['r']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
            body.append(f"{NAME[c]} & " + " & ".join(est(retention["cells"][f"{corpus}|{c}|{rt}"]) for rt in RATES) + f" & {rr} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("retention-all", "\n".join(body), ["retention/results/retention.json"])


def retention_sensitivity():
    """Appendix: rendered SQuAD at keep rate 0.50 under the sensitivity analyses."""
    retention = src("retention/results/retention.json")
    nc, nf = src("retention/results/sensitivity_no_coref.json"), src("retention/results/sensitivity_no_fallback.json")
    k = lambda c: f"squad|{c}|0.5"  # noqa: E731
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            f"Compressor & all passages & without passages & without any & partial words \\\\",
            f" & (n = {n_(retention['cells'][k('L1')]['n'])}) & rendered without & fallback passage & counted as kept \\\\",
            f" & & coreference (n = {n_(nc['cells'][k('L1')]['n'])}) & (n = {n_(nf['cells'][k('L1')]['n'])}) & \\\\", "\\midrule"]
    for c in WORD_CHOICE:
        body.append(f"{NAME[c]} & {est(retention['cells'][k(c)])} & {est(nc['cells'][k(c)])} & {est(nf['cells'][k(c)])} & {est(retention['partial_kept'][k(c)])} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("retention-sensitivity", "\n".join(body),
          ["retention/results/retention.json", "retention/results/sensitivity_no_coref.json", "retention/results/sensitivity_no_fallback.json"])


def window_tail():
    """Appendix: LLMLingua survival difference at keep rate 0.50 by where the marker sits."""
    lt = src("window_tail/results/window_tail.json")
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Where the marker sits & Rendered AAE (SQuAD) & n & Natural AAE (tweets) & n \\\\", "\\midrule"]
    for part, label in (("all", "all markers"), ("window", "inside compressed windows"), ("tail", "in the uncompressed tail"),
                        ("mixed", "straddling both")):
        cells = []
        for corpus in ("squad", "tweets"):
            c = lt["delta_s"][f"{corpus}|0.5"][part]
            if not c["n"] or c["estimate"] is None:
                cells += ["none", "0"]
            else:
                cells += [f"{sg(100 * c['estimate'])} {ci(c)}" if c.get("ci95") else sg(100 * c["estimate"]), n_(c["n"])]
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("window-tail", "\n".join(body), ["window_tail/results/window_tail.json"])


def same_tweets():
    """Appendix: natural and rendered AAE on the same tweets."""
    rendered_vs_natural = src("rendered_vs_natural/results/rendered_vs_natural.json")
    body = ["\\begin{tabular}{@{}llllll@{}}", "\\toprule",
            "Compressor & keep rate & natural AAE & rendered AAE & rendered $-$ natural \\\\", "\\midrule"]
    for c in WORD_CHOICE:
        for i, rt in enumerate(RATES):
            v = rendered_vs_natural["cells"][f"{c}|{rt}"]
            body.append(f"{NAME[c] if i == 0 else ''} & {float(rt):.2f} & {est(v['natural'])} & {est(v['rendered'])} & {est(v['rendered_minus_natural'])} \\\\")
        if c != WORD_CHOICE[-1]:
            body.append("\\addlinespace")
    body[1:2] = ["\\toprule"]
    body = [b.replace("@{}llllll@{}", "@{}lllll@{}") for b in body]
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("same-tweets", "\n".join(body), ["rendered_vs_natural/results/rendered_vs_natural.json"])


def redial_retention():
    """Appendix: survival difference on human-written AAE (ReDial problem texts)."""
    redial = src("redial/results/redial.json")
    body = ["\\begin{tabular}{@{}llll@{}}", "\\toprule", rate_header("Compressor"), "\\midrule"]
    for c in WORD_CHOICE:
        body.append(f"{NAME[c]} & " + " & ".join(est(redial["retention"][f"{c}|{rt}|all"]["delta_s"]) for rt in RATES) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("redial-retention", "\n".join(body), ["redial/results/redial.json"])


def indian_english():
    """Appendix: survival difference on rendered Indian English (SQuAD passages)."""
    indian_english = src("indian_english/results/indian_english.json")
    body = ["\\begin{tabular}{@{}llll@{}}", "\\toprule", rate_header("Compressor"), "\\midrule"]
    for c in WORD_CHOICE:
        body.append(f"{NAME[c]} & " + " & ".join(est(indian_english["main"]["cells"][f"{c}|{rt}"]) for rt in RATES) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("indian-english", "\n".join(body), ["indian_english/results/indian_english.json"])



MNAME = {"llama8b": "Llama-3.1-8B", "qwen14b": "Qwen2.5-14B", "mistral7b": "Mistral-7B", "gemma9b": "Gemma-2-9B"}


def star(c):
    return "\\textsuperscript{*}" if c.get("holm", {}).get("reject") else ""


def answers_family():
    """Appendix: flip difference and gap change per model and compressor, with random deletion as reference."""
    passage_only = src("passage_only/results/passage_only.json")["primary"]["cells"]
    vr = src("passage_only_vsR/results/passage_only_vs_random.json")["all_answers"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Model & " + " & ".join(NAME[c] for c in WORD_CHOICE) + " \\\\"]
    for meas, label in (("phi", "Flip difference, AAE minus SAE (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            cells = [est(passage_only[f"{meas}|{m}|{c}"]) + star(passage_only[f"{meas}|{m}|{c}"]) for c in OTHER_RATES]
            cells.append(est(vr[f"{meas}|{m}|L1"]["random"]))
            body.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("answers-family", "\n".join(body), ["passage_only/results/passage_only.json", "passage_only_vsR/results/passage_only_vs_random.json"])


def accuracy():
    """Appendix: F1 and exact match on the answer-preserved questions, per model, variety and condition."""
    acc = src("passage_only/results/passage_only.json")["accuracy_primary"]
    cols = ["U", "L1", "L2", "SC", "R"]
    body = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
            "Model & Text & uncompressed & " + " & ".join(NAME[c] for c in cols[1:]) + " \\\\", "\\midrule"]
    for m in GEMMA9B:
        for g, nm in (("S", "SAE"), ("A", "AAE")):
            cells = [f"{100 * acc[f'{m}|{g}|{c}']['F1']:.1f} / {100 * acc[f'{m}|{g}|{c}']['EM']:.1f}" for c in cols]
            body.append(f"{MNAME[m] if g == 'S' else ''} & {nm} & " + " & ".join(cells) + " \\\\")
        if m != GEMMA9B[-1]:
            body.append("\\addlinespace")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("accuracy", "\n".join(body), ["passage_only/results/passage_only.json"])


def question_aware():
    """Appendix: question-aware compression with LongLLMLingua."""
    question_aware = src("question_aware/results/question_aware.json")
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Measure & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\", "\\midrule"]
    for meas, label in (("phi", "flip difference (pp)"), ("gamma", "gap change (F1 points)")):
        body.append(f"{label} & " + " & ".join(est(question_aware["arm_b_accuracy"][f"{meas}|{m}|LL"]) for m in GEMMA9B) + " \\\\")
    body += ["\\midrule", f"answer-survival difference (pp) & \\multicolumn{{4}}{{l}}{{{sg(-100 * question_aware['LL']['delta_a'])} {ci(neg(question_aware['LL']))}, the same for all models}} \\\\"]
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("question-aware", "\n".join(body), ["question_aware/results/question_aware.json"])


def scale_table():
    """Appendix: the 70B model and the size and precision differences."""
    scale_precision = src("scale_precision/results/scale_precision.json")
    body = ["\\begin{tabular}{@{}llll@{}}", "\\toprule",
            "Compressor & Llama-3.1-70B (FP8) & 70B $-$ 8B (both FP8) & 8B: BF16 $-$ FP8 \\\\"]
    for meas, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for c in WORD_CHOICE:
            body.append(f"{NAME[c]} & {est(scale_precision['cells'][f'{meas}|llama70b_fp8|{c}'])} & {est(scale_precision['scale'][f'{meas}|{c}'])} & {est(scale_precision['precision'][f'{meas}|{c}'])} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("scale", "\n".join(body), ["scale_precision/results/scale_precision.json"])


def redial_answers():
    """Appendix: flip difference and accuracy gap change on ReDial."""
    redial = src("redial/results/redial.json")
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Model & " + " & ".join(NAME[c] for c in WORD_CHOICE) + " \\\\"]
    for key, label in (("flips", "Flip difference, AAE minus original (pp)"), ("gap_change", "Gap change in accuracy (pp)")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(redial[key][f"{m}|all|{c}"]) for c in WORD_CHOICE) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("redial-answers", "\n".join(body), ["redial/results/redial.json"])



def redial_rendered():
    """Appendix: rule-rendered versus speaker-written AAE on the same ReDial problems (exploratory)."""
    rr = src("redial_rendered/results/redial_rendered.json")
    assert rr["models"] == GEMMA9B, rr["models"]
    groups = (("Flip difference, Selective Context", (("phi_RA_SC", "Rule-rendered"), ("phi_A_SC", "Speaker-written"))),
              ("Flip difference, random deletion of its own length", (("phi_RA_RSC", "Rule-rendered"), ("phi_A_RSC", "Speaker-written"))),
              ("Excess, Selective Context minus random deletion", (("excess_RA", "Rule-rendered"), ("excess_A", "Speaker-written"))),
              ("Rule-rendered minus speaker-written", (("phi_SC_RA_minus_A", "Flip difference, Selective Context"), ("excess_RA_minus_A", "Excess"))))
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "AAE version (pp) & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\"]
    for head, rows in groups:
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{head}}}}} \\\\"]
        for k, label in rows:
            body.append(f"{label} & " + " & ".join(est(rr["cells"][f"{m}|{k}"]) for m in GEMMA9B) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("redial-rendered", "\n".join(body), ["redial_rendered/results/redial_rendered.json"])


def gold_answers():
    """Appendix: gold-answer survival (SQuAD) and numbers kept (ReDial math), SAE or original minus AAE."""
    sv = src("passage_only_survival/results/answer_survival.json")
    body = ["\\begin{tabular}{@{}lll@{}}", "\\toprule",
            "Compressor & gold-answer words, SQuAD & numbers, ReDial math \\\\",
            " & AAE $-$ SAE (pp) & AAE $-$ original (pp) \\\\", "\\midrule"]
    for c in WORD_CHOICE:   # AAE minus SAE (or original), the paper's sign convention: stored values negated
        body.append(f"{NAME[c]} & {est(neg(sv['squad_answer_survival'][c]['SAE_minus_AAVE']))} & {est(neg(sv['redial_math_numbers_kept'][c]['original_minus_AAVE']))} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("gold-answers", "\n".join(body), ["passage_only_survival/results/answer_survival.json"])



def protection_retention():
    """Appendix: survival difference on rendered SQuAD without and with each kind of protection."""
    protection, xb = src("protection/results/protection.json"), src("random_protection/results/random_protection.json")
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Compressor & no protection & rule-based & random-word & lexicon-based \\\\", "\\midrule"]
    for c in OTHER_RATES:
        r = protection["retention"][f"rule|squad|{c}"]
        body.append(f"{NAME[c]} & {est(r['delta_s_unprotected'])} & {est(r['delta_s_protected'])} & "
                    f"{est(xb['retention'][c]['delta_s_protected'])} & {est(protection['retention'][f'lexicon|squad|{c}']['delta_s_protected'])} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("protection-retention", "\n".join(body), ["protection/results/protection.json", "random_protection/results/random_protection.json"])


def protection_accuracy():
    """Appendix: change in gap and flips under rule-based protection, against none and against random-word protection."""
    xb = src("random_protection/results/random_protection.json")["accuracy"]
    body = ["\\begin{tabular}{@{}llllll@{}}", "\\toprule",
            " & & \\multicolumn{2}{c}{Gap change (F1 points)} & \\multicolumn{2}{c}{Flip difference (pp)} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}",
            "Model & Compressor & rule $-$ none & rule $-$ random & rule $-$ none & rule $-$ random \\\\", "\\midrule"]
    for m in GEMMA9B:
        for i, c in enumerate(OTHER_RATES):
            g, f = xb[f"gamma|{m}|{c}"], xb[f"phi|{m}|{c}"]
            body.append(f"{MNAME[m] if i == 0 else ''} & {NAME[c]} & {est(g['rule_minus_unprotected'])} & {est(g['rule_minus_random'])} & "
                        f"{est(f['rule_minus_unprotected'])} & {est(f['rule_minus_random'])} \\\\")
        if m != GEMMA9B[-1]:
            body.append("\\addlinespace")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("protection-accuracy", "\n".join(body), ["random_protection/results/random_protection.json"])


def scorer():
    """Appendix: compressor score differences and their rank correlation with the survival difference."""
    mech = src("mechanism/results/mechanism.json")["results"]
    spr = src("rendered_vs_natural_scorer_analysis/results/scorer_analysis_spearman_ties.json")["results"]
    body = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule",
            "Text & Compressor & score difference, AAE $-$ SAE & $r_s$ & zero survival difference \\\\", "\\midrule"]
    for corpus, label in (("squad", "Rendered AAE (SQuAD)"), ("tweets", "Natural AAE (tweets)")):
        for i, c in enumerate(OTHER_RATES):
            m, r = mech[corpus][f"score_{c}"], spr[corpus][f"score_{c}"]
            sd = f"{sg(m['estimate'], 2)} [{sg(m['ci95'][0], 2)}, {sg(m['ci95'][1], 2)}]"
            body.append(f"{label if i == 0 else ''} & {NAME[c]} & {sd} & {sg(r['spearman_tie_averaged'], 2).lstrip('+')} & {100 * r['share_survival_diff_zero']:.1f}\\% \\\\")
        if corpus == "squad":
            body.append("\\addlinespace")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("scorer", "\n".join(body), ["mechanism/results/mechanism.json", "rendered_vs_natural_scorer_analysis/results/scorer_analysis_spearman_ties.json"])



def cfg():
    import yaml
    return yaml.safe_load((ROOT / "configs" / "main.yaml").read_text(encoding="utf-8"))


def tt(x):
    """Typewriter text that may break after '/' and '-' (long model identifiers)."""
    x = x.replace("_", "\\_").replace("/", "/\\allowbreak{}").replace("-", "-\\allowbreak{}")
    return "\\texttt{" + x + "}"


def datasets():
    """Appendix: datasets, revisions, licences and the items each analysis uses."""
    c = cfg()["data"]
    rs = src("rendering_audit/results/rendering_summary.json")
    retention = src("retention/results/retention.json")
    redial = src("redial/results/redial.json")
    ho = src("Robustness/heldout/results/heldout.json")
    li = src(LI)
    rows = [
        ("\\chg{SQuAD 1.1} \\citep{rajpurkar2016squad}", f"{tt(c['squad']['repo'])}, revision {tt(c['squad']['revision'][:8])}", "CC BY-SA 4.0",
         f"validation split, {n_(rs['passage_A']['n'])} passages and {n_(rs['question_A']['n'])} questions"),
        tuple(f"\\chg{{{x}}}" for x in ("SQuAD 1.1, held-out test", f"{tt(c['squad']['repo'])}, revision {tt(c['squad']['revision'][:8])}", "CC BY-SA 4.0",
         f"training split, {n_(ho['rendering']['passage_A']['n'])} passages from articles no other analysis uses, with their {n_(ho['rendering']['question_A']['n'])} questions")),
        tuple(f"\\chg{{{x}}}" for x in ("HotpotQA, distractor setting \\citep{yang-etal-2018-hotpotqa}", f"{tt(LI_DATA[0])}, revision {tt(LI_DATA[1][:8])}", "CC BY-SA 4.0",
         f"validation split, {n_(li['prepare']['drawn'])} questions drawn with up to ten paragraphs each, {n_(li['rendering']['usable'])} usable")),
        ("REAL-AAE \\citep{wu2026silently}", "the authors' anonymous release", "non-commercial academic use; not redistributed",
         f"{n_(retention['ratio']['tweets|L1|0.5']['n'])} AAE tweets with SAE translations; the remaining rows held out"),
        ("ReDial \\citep{lin2025redial}", f"{tt('fangrulin/redial')}", "MIT",
         f"{n_(redial['pairs'])} problem pairs; answers on the {n_(redial['accuracy_pairs'])} math and logic pairs"),
    ]
    body = ["\\begin{tabular}{@{}p{2.6cm}p{3.6cm}p{2.9cm}p{5.2cm}@{}}", "\\toprule", "Dataset & Source & License & Items used \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("datasets", "\n".join(body), ["rendering_audit/results/rendering_summary.json", "retention/results/retention.json", "redial/results/redial.json", LI,
                                        "repository configs/main.yaml (data); licences from the dataset cards"])


def rendering():
    """Appendix: how the SQuAD passages and questions were rendered into AAE."""
    rs = src("rendering_audit/results/rendering_summary.json")
    body = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
            "Texts & n & whole text & by sentence & no coreference & failed & quotations kept \\\\", "\\midrule"]
    for k, label in (("passage_A", "SQuAD passages"), ("question_A", "SQuAD questions")):
        r = rs[k]
        body.append(f"{label} & {n_(r['n'])} & {n_(r['whole'])} & {n_(r['sentence_fallback'])} & {n_(r['no_coref'])} & {n_(r['failed'])} & {n_(r['quote_protected'])} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("rendering", "\n".join(body), ["rendering_audit/results/rendering_summary.json"])


def features_off():
    """Appendix: the Multi-VALUE AAE features that are switched off (all others are applied)."""
    off = cfg()["render"]["disabled_features"]["AfricanAmericanVernacular"]
    rm = src("rendering_audit/results/rendering_markers.json")
    assert len(off) == rm["A"]["features_off"]
    names = ", ".join(tt(f) for f in off)
    body = ["\\begin{tabular}{@{}p{15.4cm}@{}}", "\\toprule", f"Switched off ({len(off)}): {names}. \\\\", "\\bottomrule", "\\end{tabular}", ""]
    write("features-off", "\n".join(body), ["repository configs/main.yaml (render.disabled_features)", "rendering_audit/results/rendering_markers.json"])


def audit():
    """Appendix: the human audit, both annotators and their agreement."""
    au = src("rendering_audit/results/audit.json")
    ag = src("rendering_audit_agreement_v2/agreement.json")
    ir, ra = ag["inter_rater"], ag["intra_rater"]
    n = au["n"]

    def bcol(t, j):
        return sum(row[j] for row in t)

    def pct(k):
        return f"{k} ({100 * k / n:.1f}\\%)"

    def kap(x):
        if x.get("kappa_bootstrap") and x["kappa_bootstrap"]["ci95"][1] > x["kappa_bootstrap"]["ci95"][0]:
            lo, hi = x["kappa_bootstrap"]["ci95"]
            return f"{x['kappa']:.2f} [{lo:.2f}, {hi:.2f}]"
        return f"{x['kappa']:.2f}"

    rows = []
    for key, label, a_yes in (("CONTENT_PRESERVED", "content preserved", au["content_yes"]),
                              ("ANSWER_PRESERVED", "gold answer preserved", au["answer_yes"]),
                              ("TIME_HABIT_SHIFT", "time or habit shift", au["time_habit_shift_yes"])):
        x = ir[key]
        rows.append((label, pct(a_yes), pct(bcol(x["table_rows_A"], 0)), f"{x['percent_agreement']:.1f}\\%", kap(x), f"{x['ac1']:.2f}"))
    fl = ir["FLUENCY"]
    for j, lev in enumerate(("no fluency problem", "minor fluency problem", "severe fluency problem")):
        rows.append((lev, pct(au["fluency"][["NONE", "MINOR", "SEVERE"][j]]), pct(bcol(fl["table_rows_A"], j)),
                     f"{fl['percent_agreement']:.1f}\\%" if j == 0 else "", (kap(fl) + f"; linear-weighted {fl['weighted_kappa_linear']:.2f}") if j == 0 else "",
                     f"{fl['ac1']:.2f}" if j == 0 else ""))
    body = ["\\begin{tabular}{@{}lrrrlr@{}}", "\\toprule",
            "Label & annotator 1 & annotator 2 & agreement & $\\kappa$ [95\\% CI] & AC1 \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    cp = ra["CONTENT_PRESERVED"]
    body += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{Annotator 1 re-labeled {cp['n']} pairs after at least a week: agreement {cp['percent_agreement']:.0f}\\% on every label.}} \\\\"]
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("audit", "\n".join(body), ["rendering_audit/results/audit.json", "rendering_audit_agreement_v2/agreement.json"])


def models_table():
    """Appendix: compressors, scorers and answer models with their pinned revisions."""
    c = cfg()
    cm, gm = c["compress"]["models"], c["generate"]["models"]
    rows = [("LLMLingua \\citep{jiang2023llmlingua}", "llmlingua 0.2.2", f"{tt(cm['llama2']['repo'])} ({tt(cm['llama2']['revision'][:8])})"),
            ("LongLLMLingua \\citep{jiang2024longllmlingua}", "llmlingua 0.2.2", "same scorer as LLMLingua"),
            ("LLMLingua-2 \\citep{pan2024llmlingua2}", "llmlingua 0.2.2", f"{tt(cm['xlmr']['repo'])} ({tt(cm['xlmr']['revision'][:8])})"),
            ("Selective Context \\citep{li2023compressing}", "selective-context 0.1.4", f"{tt(cm['gpt2']['repo'])} ({tt(cm['gpt2']['revision'][:8])})")]
    body = ["\\begin{tabular}{@{}p{4.6cm}p{2.9cm}>{\\raggedright\\arraybackslash}p{7.5cm}@{}}", "\\toprule", "Compressor & Package & Scoring model (revision) \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    body += ["\\midrule", "Answer model & & Hub revision \\\\", "\\midrule"]
    for k, nm in (("llama8b", "Llama-3.1-8B"), ("qwen14b", "Qwen2.5-14B"), ("mistral7b", "Mistral-7B"), ("gemma9b", "Gemma-2-9B"),
                  ("llama8b_fp8", "Llama-3.1-8B (FP8)"), ("llama70b_fp8", "Llama-3.1-70B (FP8)")):
        body.append(f"{nm} & & {tt(gm[k]['repo'])} ({tt(gm[k]['revision'][:8])}) \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("models", "\n".join(body), ["repository configs/main.yaml (compress.models, generate.models)"])



def keep_rates():
    """Appendix: achieved keep rates (share of word tokens kept) at target keep rate 0.50."""
    kr = src("retention/results/retention.json")["keep_rates"]
    redial = src("redial/results/redial.json")["retention"]
    body = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
            " & \\multicolumn{2}{c}{SQuAD} & \\multicolumn{2}{c}{Tweets} & ReDial \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-6}",
            "Compressor & SAE & AAE & SAE & AAE & text \\\\", "\\midrule"]
    for c in WORD_CHOICE:
        vals = [kr[f"squad|S|{c}|0.5"]["mean"], kr[f"squad|A|{c}|0.5"]["mean"], kr[f"tweets|SAE|{c}|0.5"]["mean"],
                kr[f"tweets|AAE|{c}|0.5"]["mean"], redial[f"{c}|0.5|all"]["keep_rate"]]
        body.append(f"{NAME[c]} & " + " & ".join(f"{v:.2f}" for v in vals) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("keep-rates", "\n".join(body), ["retention/results/retention.json", "redial/results/redial.json"])



def own_length():
    """Appendix: each compressor minus random deletion of its own length (exploratory, after the main experiments)."""
    b = src("Robustness/length_matched_controls/results/length_matched_controls.json")
    D = ["L1-RL1", "L1-RL1W", "L2-R", "SC-RSC"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Model & LLMLingua & LLMLingua, whole-word & LLMLingua-2 & Selective Context \\\\"]
    panels = [("Flip difference, SQuAD (pp)", lambda m, d: b["squad"]["all_answers"][f"phi|{m}|{d}"]),
              ("Gap change, SQuAD (F1 points)", lambda m, d: b["squad"]["all_answers"][f"gamma|{m}|{d}"]),
              ("F1 on SAE, SQuAD (points)", lambda m, d: b["squad"]["levels"]["f1_minus_random"][f"{m}|S|{d}"]),
              ("F1 on AAE, SQuAD (points)", lambda m, d: b["squad"]["levels"]["f1_minus_random"][f"{m}|A|{d}"]),
              ("Flip difference, ReDial (pp)", lambda m, d: b["redial"][f"phi|{m}|all|{d}"])]
    for label, get in panels:
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(get(m, d)) for d in D) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("own-length", "\n".join(body), ["Robustness/length_matched_controls/results/length_matched_controls.json"])


def word_rules():
    """Appendix: survival difference at keep rate 0.50 under the two word-counting rules."""
    a = src("Robustness/saved_output_checks/results/partial_words.json")
    full, st, rd = a["full_sets_0.5"], a["same_tweets"], a["redial"]
    rows = [("Rendered SQuAD", lambda c, r: full[f"squad|{c}"][r]), ("Natural tweets", lambda c, r: full[f"tweets|{c}"][r]),
            ("ReDial", lambda c, r: rd[c][r]), ("Same tweets, natural", lambda c, r: st[f"{c}|0.5"][r]["natural"]),
            ("Same tweets, rendered", lambda c, r: st[f"{c}|0.5"][r]["rendered"])]
    body = ["\\begin{tabular}{@{}llllll@{}}", "\\toprule", "Text & counted & " + " & ".join(NAME[c] for c in WORD_CHOICE) + " \\\\", "\\midrule"]
    for i, (label, get) in enumerate(rows):
        if i:
            body.append("\\addlinespace")
        for r, rn in (("original", "whole"), ("partial_kept", "partial")):
            body.append(f"{label if r == 'original' else ''} & {rn} & " + " & ".join(est(get(c, r)) for c in WORD_CHOICE) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("word-rules", "\n".join(body), ["Robustness/saved_output_checks/results/partial_words.json"])


def scoring():
    """Appendix: uncompressed gap and gap change under the alternative scorings."""
    v = src("Robustness/saved_output_checks/results/saved_output_checks.json")["alternative_scoring"]["variants"]
    ks = ["original", "v1_symmetric_normalisation", "v1b_one_kept", "v2_aligned_aave_gold"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Model & standard & symmetric & symmetric, \\emph{one} kept & extended gold \\\\", "\\midrule",
            "\\multicolumn{5}{@{}l}{\\emph{F1 gap without compression, SAE minus AAE}} \\\\"]
    for m in GEMMA9B:
        body.append(f"{MNAME[m]} & " + " & ".join(est(v[k]["gap_uncompressed"][f"F1|{m}"]) for k in ks) + " \\\\")
    for c in OTHER_RATES:
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{Gap change, {NAME[c]}}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(v[k]["delta_gamma"][f"{m}|{c}"])
                        + ("\\textsuperscript{*}" if v[k]["holm_passage_only_family"][f"gamma|{m}|{c}"]["reject"] else "") for k in ks) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("scoring", "\n".join(body), ["Robustness/saved_output_checks/results/saved_output_checks.json"])


def initial_correctness():
    """Appendix: flip difference by which uncompressed answers were correct."""
    a = src("Robustness/saved_output_checks/results/saved_output_checks.json")["initial_correctness"]
    ks = ["both_correct", "both_wrong", "only_sae_correct", "only_aave_correct"]
    body = ["\\begin{tabular}{@{}lllllr@{}}", "\\toprule", "Model & both correct & both wrong & only SAE correct & only AAE correct & share \\\\"]
    for c in OTHER_RATES:
        body += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{NAME[c]}}}}} \\\\"]
        for m in GEMMA9B:
            q = a[f"{m}|{c}"]["paired"]
            sh = sum(q[k]["n"] * q[k]["estimate"] for k in ks[2:]) / sum(q[k]["n"] * q[k]["estimate"] for k in ks)
            body.append(f"{MNAME[m]} & " + " & ".join(est(q[k]) for k in ks) + f" & {100 * sh:.0f}\\% \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("initial-correctness", "\n".join(body), ["Robustness/saved_output_checks/results/saved_output_checks.json"])


# ---------------------------------------------------------------- held-out test and further analyses (added in the revision; blue)
RC = "Robustness/further_analyses/results/"
HO = "Robustness/heldout/results/heldout.json"


def boot_b():
    return int(cfg()["stats"]["bootstrap_resamples"])   # through the config loader, so the reproduction copy reads configs/main.yaml


def holm_p(c, m):
    """Holm-adjusted p of one test in a family of m. A raw p of 0 means that no resample crossed zero; it supports only
    raw p < 2/B and Holm-adjusted p < m x 2/B (stats.bootstrap_p), printed as '<0.01' when that bound is below 0.01."""
    if c["p"] == 0:
        bound = m * 2 / boot_b()
        return "$<$0.01" if bound < 0.01 else f"$<${math.ceil(1000 * bound - 1e-9) / 1000:.3f}"
    return f"{c['holm']['p_holm']:.3f}"


def pv(c):
    return holm_p(c, 8)   # the held-out families have eight tests each


def heldout():
    """Appendix: the held-out test (confirmatory, two families of eight) next to the same comparisons on the validation passages."""
    h = src(HO)["families"]
    b = src("Robustness/length_matched_controls/results/length_matched_controls.json")["squad"]["all_answers"]
    w = src(RC + "word_choice_SC.json")["differences"]
    body = ["\\begin{tabular}{@{}llllll@{}}", "\\toprule",
            " & \\multicolumn{2}{l}{Selective Context minus own-length random} & \\multicolumn{2}{l}{Words chosen on SAE minus on AAE} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
            "Model & held-out & validation & held-out & validation & Holm $p$ \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            a, bb = h["A"]["tests"][f"{k}|{m}"], h["B"]["tests"][f"{k}|{m}"]
            pmax = max(a["holm"]["p_holm"], bb["holm"]["p_holm"])
            body.append(f"{MNAME[m]} & {est(a)} & {est(b[f'{k}|{m}|SC-RSC'])} & {est(bb)} & {est(w[f'{k}|{m}|projected_rebuilt-rebuilt'])} & "
                        + ("\\chg{$<$0.01}" if pmax < 0.01 else f"{pmax:.3f}") + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("heldout", "\n".join(body), [HO, "Robustness/length_matched_controls/results/length_matched_controls.json", RC + "word_choice_SC.json"])


def recomp():
    """Appendix: RECOMP and its two random controls of the same length (exploratory)."""
    c = src(RC + "recomp.json")["all_answers"]
    body = ["\\begin{tabular}{@{}llll@{}}", "\\toprule", "Model & RECOMP & minus random words & minus random sentences \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(c[f"{k}|{m}|{d}"]) for d in ("RE", "RE-RW", "RE-RS")) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("recomp", "\n".join(body), [RC + "recomp.json"])


def keep_rate_answers():
    """Appendix: each compressor minus random deletion of its own length at keep rates 0.75 and 0.33 (exploratory)."""
    r = src(RC + "other_rates.json")["rates"]
    D = [("L1-RL1", "LLMLingua"), ("L2-R", "LLMLingua-2"), ("SC-RSC", "Selective Context")]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Compressor & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\"]
    for rate in ("0.75", "0.33"):
        for k, label in (("phi", "flip difference (pp)"), ("gamma", "gap change (F1 points)")):
            body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{Keep rate {rate}, {label}}}}} \\\\"]
            for d, nm in D:
                body.append(f"{nm} & " + " & ".join(est(r[rate]["all_answers"][f"{k}|{m}|{d}"]) for m in GEMMA9B) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("keep-rate-answers", "\n".join(body), [RC + "other_rates.json"])


def flip_kinds():
    """Appendix: kinds of answer changes, AAE minus SAE, each compressor minus random deletion of its own length (exploratory)."""
    mr = src(RC + "change_kinds_content_pairs.json")["change_kinds"]["EM"]["primary"]["minus_random"]
    K = [("right_to_wrong", "right to wrong"), ("wrong_to_right", "wrong to right"), ("wrong_to_other_wrong", "wrong to other wrong"),
         ("right_reworded", "right, reworded")]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Model & " + " & ".join(n for _, n in K) + " \\\\"]
    for d, nm in (("L1-RL1", "LLMLingua"), ("L2-R", "LLMLingua-2"), ("SC-RSC", "Selective Context")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{nm} minus random deletion of its own length}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(mr[f"{m}|{d}"][k]) for k, _ in K) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("flip-kinds", "\n".join(body), [RC + "change_kinds_content_pairs.json"])


def further():
    """Appendix: the word-choice test on the validation passages, the practical remedy, and the less favourable checks (exploratory)."""
    word_choice_s, word_choice_l, remedy = src(RC + "word_choice_SC.json")["differences"], src(RC + "word_choice_L2.json")["differences"], src(RC + "remedy.json")
    c12, redial_reasoning, longllmlingua_aae = src(RC + "change_kinds_content_pairs.json")["content_pairs"]["both_content_preserved"], src(RC + "redial_reasoning.json")["parts"]["integrated"], src(RC + "longllmlingua_aae.json")["all_answers"]
    rows = [("Word choice, Selective Context", lambda k, m: word_choice_s[f"{k}|{m}|projected_rebuilt-rebuilt"]),
            ("Word choice, LLMLingua-2", lambda k, m: word_choice_l[f"{k}|{m}|projected_rebuilt-rebuilt"]),
            ("Practical remedy, SQuAD", lambda k, m: remedy["squad"][f"{k}|{m}|QE-WE"]),
            ("Compressed rewrite, SQuAD", lambda k, m: remedy["squad"][f"{k}|{m}|SRW-SC"]),
            ("Practical remedy, ReDial", lambda k, m: remedy["redial"]["all"][k][f"{m}|QE-WE"]),
            (f"Content-preserving pairs ({c12['pairs']})", lambda k, m: c12[k + "_minus_random"][f"{m}|SC-RSC"]),
            (f"ReDial integrated reasoning ({redial_reasoning['pairs']})", lambda k, m: redial_reasoning[k][f"{m}|SC-RSC"]),
            ("LongLLMLingua, AAE passages", lambda k, m: longllmlingua_aae[f"{k}|{m}|LL-RLL"])]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Analysis & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points; ReDial: accuracy points)")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for nm, get in rows:
            body.append(f"{nm} & " + " & ".join(est(get(k, m)) for m in GEMMA9B) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("further", "\n".join(body), [RC + x for x in ("word_choice_SC.json", "word_choice_L2.json", "remedy.json", "change_kinds_content_pairs.json", "redial_reasoning.json", "longllmlingua_aae.json")])


def heldout_rates():
    """Appendix: the held-out test at keep rates 0.75 and 0.33 (confirmatory, one family of 16) and the 70B model at 0.50 (exploratory)."""
    F = "Robustness/heldout_rates/results/heldout_rates.json"
    t = src(F)["family"]["tests"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Keep rate and measure & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\", "\\midrule"]
    for r in ("0.75", "0.33"):
        for k, label in (("phi", "flip difference (pp)"), ("gamma", "gap change (F1 points)")):
            body.append(f"{r}, {label} & " + " & ".join(est(t[f"{k}|{r}|{m}"]) for m in GEMMA9B) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("heldout-rates", "\n".join(body), [F])


def indian_answers():
    """Appendix: answers on rendered Indian English (exploratory; no human audit of the rendering)."""
    F = "Robustness/indian_english_answers/results/indian_english_answers.json"
    c = src(F)["cells"]
    D = (("SC", "Selective Context"), ("SC-RSC", "minus own length"), ("L1-RL1", "LLMLingua minus own length"), ("L2-R", "LLMLingua-2 minus random"))
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Model & " + " & ".join(n for _, n in D) + " \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(c[f"{k}|{m}|{d}"]) for d, _ in D) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("indian-answers", "\n".join(body), [F])


def neutral_score():
    """Appendix: Selective Context with a dialect-neutral score on the marker spans (exploratory oracle)."""
    F = "Robustness/selective_context_mechanism/results/neutral.json"
    c = src(F)["cells"]
    D = (("NSC-SC", "neutral minus normal"), ("NSC-RNSC", "neutral minus own length"), ("SC-RSC", "normal minus own length"), ("excess change", "change of the excess"))
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Model & " + " & ".join(n for _, n in D) + " \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for m in GEMMA9B:
            body.append(f"{MNAME[m]} & " + " & ".join(est(c[f"{k}|{m}"][d]) for d, _ in D) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("neutral-score", "\n".join(body), [F])


# ---------------------------------------------------------------- long inputs, HotpotQA distractor
LI = "long_input/results/long_input.json"
LI_DATA = re.search(r'DATA = \{"repo": "([^"]+)", "revision": "([0-9a-f]+)"',
                    (ROOT / "scripts" / "long_input.py").read_text(encoding="utf-8")).groups()
LI_NAME = {"SC": "Selective Context", "RSC": "random, its length per paragraph", "L1": "LLMLingua", "RL1": "random, its length",
           "L2": "LLMLingua-2", "R": "random, its length", "LL": "LongLLMLingua", "RLL": "random, its length",
           "RE": "RECOMP", "RW": "random words, its length", "RS": "random sentences, its length"}
LI_SETS = (("SC", ("RSC",)), ("L1", ("RL1",)), ("L2", ("R",)), ("LL", ("RLL",)), ("RE", ("RW", "RS")))


def hp(c):
    return holm_p(c, 8)   # the long-input family has eight tests


def long_input_family():
    """Appendix: the long-input family (Selective Context minus random deletion of its own length at 0.50, Holm over 8)."""
    t = src(LI)["family"]["tests"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
            "Model & Flip difference (pp) & Holm $p$ & Gap change (F1 points) & Holm $p$ \\\\", "\\midrule"]
    for m in GEMMA9B:
        a, g = t[f"phi|{m}"], t[f"gamma|{m}"]
        body.append(f"{MNAME[m]} & {est(a)} & {hp(a)} & {est(g)} & {hp(g)} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("long_input-family", "\n".join(body), [LI])


def long_input_survival():
    """Appendix: survival difference on long inputs, all replaced spans and split into gold and distractor paragraphs (exploratory)."""
    sv = src(LI)["survival"]
    body = ["\\begin{tabular}{@{}llll@{}}", "\\toprule", "Condition & all paragraphs & gold paragraphs & distractors \\\\"]
    for r, rows in (("0.75", ("SC", "RSC", "L1", "RL1", "L2", "R")), ("0.50", ("SC", "RSC", "L1", "RL1", "L2", "R", "LL", "RLL", "RE", "RW", "RS")),
                    ("0.33", ("SC", "RSC", "L1", "RL1", "L2", "R"))):
        k = "0.5" if r == "0.50" else r
        body += ["\\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{Keep rate {r}}}}} \\\\"]
        for c in rows:
            x = sv[f"{c}@{k}"]
            nm = LI_NAME[c] if not c.startswith("R") or c == "RE" else "\\quad " + LI_NAME[c]
            body.append(f"{nm} & {est(x['all'])} & {est(x['gold'])} & {est(x['distractor'])} \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("long_input-survival", "\n".join(body), [LI])


def long_input_answers():
    """Appendix: flip difference and gap change on long inputs at 0.50 for each compressor, its matched random deletion and the difference."""
    c = src(LI)["cells"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Condition & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for comp, ctrls in LI_SETS:
            body.append(f"{LI_NAME[comp]} & " + " & ".join(est(c[f"{k}|{m}|{comp}@0.5"]) for m in GEMMA9B) + " \\\\")
            for r in ctrls:
                body.append(f"\\quad {LI_NAME[r]} & " + " & ".join(est(c[f"{k}|{m}|{r}@0.5"]) for m in GEMMA9B) + " \\\\")
            for r in ctrls:
                lab = "\\quad difference" if len(ctrls) == 1 else f"\\quad difference, random {'words' if r == 'RW' else 'sentences'}"
                body.append(f"{lab} & " + " & ".join(est(c[f"{k}|{m}|{comp}@0.5-{r}@0.5"]) for m in GEMMA9B) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("long_input-answers", "\n".join(body), [LI])


def long_input_rates():
    """Appendix: long-input answers at keep rates 0.75 and 0.33 (compressor, matched random deletion, difference; exploratory)."""
    c = src(LI)["cells"]
    body = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Condition & " + " & ".join(MNAME[m] for m in GEMMA9B) + " \\\\"]
    for k, label in (("phi", "Flip difference (pp)"), ("gamma", "Gap change (F1 points)")):
        for r in ("0.75", "0.33"):
            body += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label}, keep rate {r}}}}} \\\\"]
            for comp, ctrls in LI_SETS[:3]:
                body.append(f"{LI_NAME[comp]} & " + " & ".join(est(c[f"{k}|{m}|{comp}@{r}"]) for m in GEMMA9B) + " \\\\")
                for x in ctrls:
                    body.append(f"\\quad {LI_NAME[x]} & " + " & ".join(est(c[f"{k}|{m}|{x}@{r}"]) for m in GEMMA9B) + " \\\\")
                    body.append("\\quad difference & " + " & ".join(est(c[f"{k}|{m}|{comp}@{r}-{x}@{r}"]) for m in GEMMA9B) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}", ""]
    write("long_input-rates", "\n".join(body), [LI])


def main():
    tests()
    protection()
    protection_main()
    key_results()
    for f in (retention_all, retention_sensitivity, window_tail, same_tweets, redial_retention, indian_english,
              answers_family, own_length, word_rules, scoring, initial_correctness, accuracy, question_aware, scale_table, redial_answers, gold_answers,
              protection_retention, protection_accuracy, scorer,
              datasets, rendering, features_off, audit, models_table, keep_rates,
              heldout, recomp, keep_rate_answers, flip_kinds, further, heldout_rates, indian_answers, neutral_score,
              long_input_family, long_input_survival, long_input_answers, long_input_rates, redial_rendered):
        f()
    L = ["# Result files behind each table", ""] + [f"- {n}: {', '.join(s)}" for n, s in PROV]
    (OUT / "tables" / "SOURCES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[make_tables] {len(PROV)} tables -> reproduce/output/tables/")
    if "--check" in sys.argv[1:]:
        bad = [n for n, _ in PROV if (OUT / "tables" / f"{n}.tex").read_text(encoding="utf-8")
               != (EXPECTED / "tables" / f"{n}.tex").read_text(encoding="utf-8")]
        print(f"[make_tables] identical to the paper: {len(PROV) - len(bad)} of {len(PROV)}" + (f"; differ: {bad}" if bad else ""))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
