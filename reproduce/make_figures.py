"""Fill the data of the paper's figures from the result files and compare them with the paper.

Reads the figure sources in figures/tex/ (TikZ/pgfplots; the styles are in figures/tex/preamble.tex) and writes them
to reproduce/output/figures/ with every number in their '% >>> GENERATED FIGURE' blocks recomputed from
results/summary/ (through reproduce/figure_data.py):
  - plotted points: estimates and asymmetric 95% intervals (+= upper distance, -= lower distance), in plot units;
  - heatmaps: cell values and their style (bold: the 95% interval excludes zero; grey italics: it includes zero).
Usage: python reproduce/make_figures.py [--check]
  --check  exit 1 if any recomputed block differs from the paper's figure sources in figures/tex/.
Compile a filled figure with pdflatex: see reproduce/README.md.
"""
import csv
import json
import re
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import REPO, OUT, load, replace_block  # noqa: E402

FIGDIR = REPO / "figures" / "tex"

D = OUT / "figure_data"
NUM = r"-?[0-9.]+"
GEMMA9B = ["llama8b", "qwen14b", "mistral7b", "gemma9b"]
COMP = {"pL1": "L1", "pL2": "L2", "pSC": "SC", "pR": "R"}
OFF4 = {"pL1": -0.27, "pL2": -0.09, "pSC": 0.09, "pR": 0.27}
PROV = []


def rd(name):
    with open(D / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def base(st):
    return st[:-1] if st.endswith("h") and st[:-1] in COMP else st


def f3(x):
    s = f"{x:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def ci100(r, est="estimate", lo="ci_low", hi="ci_high"):
    e, l, h = 100 * float(r[est]), 100 * float(r[lo]), 100 * float(r[hi])
    return e, h - e, e - l


# ---------------------------------------------------------------- data
import runpy  # noqa: E402
runpy.run_path(str(Path(__file__).resolve().parent / "figure_data.py"), run_name="__main__")
F03 = {(r["corpus"], r["compressor"]): r for r in rd("Fig03_retention_across_corpora.csv")}
RETENTION = load("retention/results/retention.json")
for c in ["L1", "L2", "SC", "R"]:
    v = RETENTION["cells"][f"tweets|{c}|0.5"]
    F03[("Tweets, natural AAE (all pairs)", c)] = {"estimate": v["estimate"], "ci_low": v["ci95"][0], "ci_high": v["ci95"][1]}
F04 = {(r["compressor"], r["rho"], r["series"]): r for r in rd("Fig04_rendered_vs_natural_rendered_vs_natural.csv")}
F10 = {(r["measure"], r["model"], r["compressor"]): r for r in rd("Fig10_passage_only_gap_and_flips.csv")}
F27 = {(r["passages"], r["family"], r["measure"], r["model"]): r for r in rd("Fig27_heldout_test.csv")}
F20 = rd("Fig20_audit_labels.csv")
F22 = {(r["corpus"], r["side"], r["region"]): float(r["keep_rate_words"]) for r in rd("Fig22_l1_window_tail.csv")}
F16 = {(r["measure"], r["model"], r["condition"]): r for r in rd("Fig16_redial_gap_and_flips.csv")}
F11 = {(r["model"], r["rendering"], r["condition"]): float(r["F1"]) for r in rd("Fig11_passage_only_accuracy.csv")}
F13 = {(r["comparison"], r["measure"], r["compressor"]): r for r in rd("Fig13_scale_precision_scale_precision.csv")}
F15 = {(r["measure"], r["model"], r["compressor"], r["contrast"]): r for r in rd("Fig15_protection_random_protection_accuracy.csv")}
F06 = {(r["corpus"], r["scorer"], r["quintile"]): float(r["survival_difference"]) for r in rd("Fig06_mechanism_quintiles.csv")}
F02 = {(r["corpus"], r["compressor"], r["rho"]): r for r in rd("Fig02_retention_by_keep_rate.csv")}
F07 = {(r["feature_type"], r["compressor"]): float(r["survival_difference"]) for r in rd("Fig07_aave_feature_types.csv")}
F05 = {(r["marker_type"], r["corpus"], r["compressor"]): r for r in rd("Fig05_rendered_vs_natural_matched_features.csv")}
SOURCES = {
    "survival": "Fig03 (SQuAD, ReDial) + retention/results/retention.json (tweets, all pairs) + Fig04 (panel b)",
    "answers": "Fig10 (passage_only primary) + Fig27 (held-out test)", "app-audit": "Fig20 (rendering_audit audit, agreement)",
    "app-window-tail": "Fig22 (window_tail)", "app-redial-answers": "Fig16 (redial)", "app-accuracy": "Fig11 (passage_only accuracy)",
    "app-scale": "Fig13 (scale_precision)", "app-protection": "Fig15 (protection, random_protection)", "app-scorer": "Fig06 (mechanism mechanism)",
    "app-keep-rate": "Fig02 (retention, indian_english)", "app-feature-types": "Fig07 (retention by feature type)", "app-matched-features": "Fig05 (rendered_vs_natural)"}


# ---------------------------------------------------------------- one value per plotted point
def resolve(fig, k, st, i, x, y):
    """Return (orient, value, upper, lower): orient 'y' (value on y, vertical bars), 'x' (value on x), 'n' (count)."""
    if fig == "survival":
        c = COMP[base(st)]
        if k == 0:
            corp = ["SQuAD AAVE", "Tweets, natural AAE (all pairs)", "ReDial, human-written AAVE"][round(x - OFF4[base(st)])]
            return ("y",) + ci100(F03[(corp, c)])
        ser = "natural" if st.endswith("h") else "rendered"
        rho = ["0.75", "0.5", "0.33"][round(x - (-0.15 if ser == "natural" else 0.15))]
        return ("y",) + ci100(F04[(c, rho, ser)])
    if fig == "answers":
        if k < 2:
            c = COMP[base(st)]
            return ("y",) + ci100(F10[(["phi", "gamma"][k], GEMMA9B[round(x - OFF4[base(st)])], c)])
        fam = "A" if st == "pSC" else "B"
        return ("y",) + ci100(F27[("heldout", fam, ["phi", "gamma"][k - 2], GEMMA9B[round(x - (-0.13 if fam == "A" else 0.13))])])
    if fig == "app-audit":
        a = "A" if round(y) == 1 else "B"
        if k == 0:
            r = next(r for r in F20 if r["annotator"] == a and r["label"] == "CONTENT_PRESERVED" and r["value"] == "YES (D5 as applied)")
            return ("x",) + ci100(r, est="share")
        lev = ["NONE", "MINOR", "SEVERE"][i]
        return ("n", float(next(r for r in F20 if r["annotator"] == a and r["label"] == "FLUENCY" and r["value"] == lev)["count"]), None, None)
    if fig == "app-window-tail":
        col = [("squad", "S"), ("squad", "A"), ("tweets", "SAE"), ("tweets", "AAE")][round(x)]
        return ("w", F22[col + (["window", "tail", "straddle"][i],)], None, None)
    if fig == "app-redial-answers":
        return ("x",) + ci100(F16[(["gap_change", "flips"][k], GEMMA9B[i], COMP[base(st)])])
    if fig == "app-accuracy":
        return ("b", 100 * F11[(GEMMA9B[k], "S" if i % 2 == 0 else "A", ["U", "L1", "L2", "SC", "R"][round(x)])], None, None)
    if fig == "app-scale":
        return ("x",) + ci100(F13[(["scale", "precision"][k], ["gamma", "phi"][i], COMP[base(st)])])
    if fig == "app-protection":
        con = "random_minus_unprotected" if st.endswith("h") else "rule_minus_unprotected"
        return ("x",) + ci100(F15[(["gamma", "phi"][k], GEMMA9B[i], COMP[base(st)], con)])
    if fig == "app-scorer":
        return ("b", 100 * F06[("tweets" if st.endswith("h") else "squad", ["L1", "L2", "SC"][k], str(round(x)))], None, None)
    raise SystemExit(f"no data mapping for figure {fig}")


PT = re.compile(r"\((%s),(%s)\)((?:\s*(?:\+=|-=)\s*\(%s,%s\))*)" % (NUM, NUM, NUM, NUM))


def fill_addplot(fig, k, line, plotno):
    m = re.match(r"(\s*\\addplot\+?\[.*?\]\s*coordinates\s*\{)(.*)(\};\s*)$", line)
    if not m:
        raise SystemExit(f"{fig}-{k}: cannot parse {line.strip()[:80]}")
    st = re.match(r"\s*\\addplot\+?\[([^,\]]*)", line).group(1).strip()
    out = []
    for i, p in enumerate(PT.finditer(m.group(2))):
        x, y = float(p.group(1)), float(p.group(2))
        idx = plotno if fig in ("app-window-tail", "app-accuracy") or (fig == "app-audit" and k == 1) else i
        o, v, up, dn = resolve(fig, k, st, idx, x, y)
        order = re.findall(r"(\+=|-=)", p.group(3))
        if o == "y":
            pt = f"({f3(x)},{f3(v)})"
            err = {"+=": f"+= (0,{f3(up)})", "-=": f"-= (0,{f3(dn)})"}
        elif o == "x":
            pt = f"({f3(v)},{f3(y)})"
            err = {"+=": f"+= ({f3(up)},0)", "-=": f"-= ({f3(dn)},0)"}
        elif o == "n":
            pt, err = f"({int(round(v))},{f3(y)})", {}
        elif o == "w":
            pt, err = f"({f3(x)},{v:.4f})", {}
        else:
            pt, err = f"({f3(x)},{f3(v)})", {}
        if o in ("y", "x") and not order:
            raise SystemExit(f"{fig}-{k}: point without an interval in {line.strip()[:60]}")
        out.append(pt + "".join(" " + err[t] for t in order))
    return m.group(1) + " ".join(out) + m.group(3)


# ---------------------------------------------------------------- heatmaps
VAL = re.compile(r"(\\node\[font=\\figfont\] at \((%s),(%s)\) \{\\textcolor\{)([^}]*)(\}\{\\)(bfseries|itshape)( )([^}]*)(\}\})" % (NUM, NUM))


def near(v, xs):
    return min(xs, key=lambda t: abs(t[0] - v))[1]


def fmt1(v):
    r = round(v, 1)
    if r == 0:
        return "0.0"
    return ("+" if r > 0 else "\\textminus{}") + f"{abs(r):.1f}"


def typed_value(t):
    return float(t.replace("\\textminus{}", "-").replace("+", ""))


def fill_heatmap(fig, block, figtext):
    if fig == "app-keep-rate":
        titles = [(float(a), b) for a, b in re.findall(r"paneltab[^]]*\] at \((%s),%s\) \{([^}]*)\}" % (NUM, NUM), figtext)]
        rhox = [(float(a), b) for a, b in re.findall(r"\\node\[font=\\figfont\] at \((%s),%s\) \{\$\\rho=([0-9.]+)\$\}" % (NUM, NUM), figtext)]
        rows = [(float(b), a.strip()) for b, a in re.findall(r"anchor=east\] at \(%s,(%s)\) \{([^\\}]*)" % (NUM, NUM), figtext)]
        corp = {"SQuAD, rendered AAE": "SQuAD AAVE (retention)", "SQuAD, rendered IndE": "SQuAD Indian English (indian_english)", "Tweets, natural AAE": "REAL-AAE tweets (retention)"}
        rc = {"LLMLingua": "L1", "LLMLingua-2": "L2", "Selective Context": "SC", "Random deletion": "R"}

        def look(x, y):
            r = F02[(corp[near(x, titles)], rc[near(y, rows)], {"0.50": "0.5"}.get(near(x, rhox), near(x, rhox)))]
            return 100 * float(r["estimate"]), not (float(r["ci_low"]) <= 0 <= float(r["ci_high"]))
    elif fig == "app-feature-types":
        hdr = [(float(a), b) for a, b in re.findall(r"anchor=south,align=center\] at \((%s),%s\) \{\\mk\w+\\\\([^}]*)\}" % (NUM, NUM), figtext)]
        rows = [(float(b), a.strip()) for b, a in re.findall(r"anchor=east\] at \(%s,(%s)\) \{([^\\]*)\\textcolor" % (NUM, NUM), figtext)]
        hm = {"LLMLingua": "L1", "LLMLingua-2": "L2", "Sel. Context": "SC", "Random": "R"}

        def look(x, y):
            key = (near(y, rows).replace(" ", "_"), hm[near(x, hdr)])
            if key not in F07:
                raise SystemExit(f"{fig}: feature type {key[0]!r} not in the result file")
            return 100 * F07[key], None          # no interval in the result file: keep the author's style
    else:
        titles = [(float(a), b) for a, b in re.findall(r"paneltab[^]]*\] at \((%s),%s\) \{([^}]*)\}" % (NUM, NUM), figtext)]
        colh = [(float(a), b) for a, b in re.findall(r"\\node\[font=\\figfont\] at \((%s),2.45\) \{\\(mk\w+)\}" % NUM, figtext)]
        rows = [(float(b), a) for b, a in re.findall(r"anchor=east\] at \(%s,(%s)\) \{(.*?)\};" % (NUM, NUM), figtext)]
        mk = {"mkLingua": "L1", "mkLinguaTwo": "L2", "mkSelCon": "SC", "mkRandom": "R"}
        rm = {"ain{'}t": "aint", "completive done": "completive_done", "invariant be": "invariant_be", "verb -s absence": "verb_s_absence", "was for were": "was_for_were"}
        cm = {"SQuAD, rendered": "squad_rendered", "Tweets, natural": "tweets_natural", "Tweets, rendered": "tweets_rendered"}

        def look(x, y):
            r = F05[(rm[near(y, rows)], cm[near(x, titles)], mk[near(x, colh)])]
            return 100 * float(r["estimate"]), not (float(r["ci_low"]) <= 0 <= float(r["ci_high"]))

    def sub(m):
        x, y = float(m.group(2)), float(m.group(3))
        v, sig = look(x, y)
        old = typed_value(m.group(8))
        if round(old, 1) != 0 and round(v, 1) != 0 and (old > 0) != (v > 0):
            raise SystemExit(f"{fig}: cell at ({x},{y}) changes sign ({old} -> {v:.1f}); the author's fill colour encodes the sign")
        style, color = m.group(6), m.group(4)
        if sig is not None:
            new = "bfseries" if sig else "itshape"
            if new != style:
                color = "black" if new == "bfseries" else "black!55"
            style = new
        return m.group(1) + color + m.group(5) + style + m.group(7) + fmt1(v) + m.group(9)
    return VAL.sub(sub, block)


# ---------------------------------------------------------------- main
def main():
    check = "--check" in sys.argv[1:]
    files = sorted(f for f in FIGDIR.glob("*.tex") if f.name != "preamble.tex")
    if not files:
        raise SystemExit(f"no figure files in {FIGDIR}")
    changed = []
    for f in files:
        tex = f.read_text(encoding="utf-8")
        new = tex
        for m in re.finditer(r"% >>> GENERATED FIGURE ([\w-]+)-(\d+)\b[^\n]*\n(.*?)% <<< END GENERATED FIGURE \1-\2\b", tex, re.S):
            fig, k, body = m.group(1), int(m.group(2)), m.group(3)
            if fig in ("app-keep-rate", "app-feature-types", "app-matched-features"):
                out = fill_heatmap(fig, body, tex)
            else:
                lines, plotno = body.split("\n"), 0
                for j, ln in enumerate(lines):
                    if "\\addplot" in ln:
                        lines[j] = fill_addplot(fig, k, ln, plotno)
                        plotno += 1
                out = "\n".join(lines)
            if out != body:
                changed.append(f"{fig}-{k}")
            new = replace_block(new, f"FIGURE {fig}-{k}", out)
            PROV.append((f"{fig}-{k}", f.name, SOURCES[fig]))
        (OUT / "figures").mkdir(parents=True, exist_ok=True)
        (OUT / "figures" / f.name).write_text(new, encoding="utf-8")
    if check:
        print(f"[make_figures] {len(PROV)} figure blocks recomputed; identical to the paper: {len(PROV) - len(changed)}"
              + (f"; differ: {', '.join(changed)}" if changed else ""))
        return 1 if changed else 0
    L = ["# Result files behind each figure block", ""] + [f"- {fn} block {n}: {s}" for n, fn, s in PROV]
    (OUT / "figures" / "SOURCES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[make_figures] {len(PROV)} figure blocks in {len(files)} figures -> reproduce/output/figures/; differ from the paper: {len(changed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
