"""rendering_audit audit agreement.

Two comparisons, both on annotator 1's original first-pass labels (A), which stay the primary audit and are never
changed; no adjudication. Annotators 1 and 2 are independent volunteers:
  (1) intra-rater: A against annotator 1's re-label (R) on the 20 re-labeled pairs;
  (2) inter-rater: A against annotator 2 (B) on all 150 pairs.
The re-label is never compared with B.

For every label (CONTENT_PRESERVED, ANSWER_PRESERVED, FLUENCY, TIME_HABIT_SHIFT) and for the strict D5 reading
(YES only if CONTENT_PRESERVED = YES and TIME_HABIT_SHIFT = NO): the table (rows A), percent agreement, Cohen's kappa,
Gwet's AC1, and for FLUENCY (ordered NONE < MINOR < SEVERE) the linear-weighted kappa. Where kappa is undefined
(chance agreement 1: both raters used one and the same label), agreement is reported with that reason. Inter-rater
kappa also gets a 95% percentile bootstrap interval (pairs resampled, 2,000 draws, seed 86). Also each rater's
CONTENT_PRESERVED = YES rate with a Wilson 95% interval, and the 2x2 CONTENT table (how many of A's NO pairs B
also marked NO). Pairs are matched by item_key; the script stops if the label files do not line up.

Reads only:  configs/main.yaml (bootstrap settings)
             runs/rendering_audit/audit/labels_rendering_audit_audit.jsonl              first pass (A)
             runs/rendering_audit/audit/labels_rendering_audit_relabel.jsonl            re-label (A, at least 7 days later)
             runs/rendering_audit/audit/annotator_B/labels_rendering_audit_audit_B.jsonl annotator 2 (B)
             runs/rendering_audit/results/audit.json                       to check the re-label kappa against audit-report
Writes:      runs/rendering_audit_agreement/agreement.json, runs/rendering_audit_agreement/rendering_audit_agreement_report.md (refuses to overwrite)

Run from the repository root with env-stats active:  python scripts/rendering_audit_agreement.py
"""
import sys

import numpy as np

from dialect_compression import stats as S
from dialect_compression.config import load, read_json, read_jsonl, write_json
from dialect_compression.study import Study

OUT = "rendering_audit_agreement"
BIN = ["YES", "NO"]
FLU = ["NONE", "MINOR", "SEVERE"]
TOL = 1e-12


def nan_none(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def table(a, b, cats):
    """Counts: rows = A's label, columns = the other rater's label."""
    return [[sum(1 for x, y in zip(a, b) if x == r and y == c) for c in cats] for r in cats]


def raw(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)


def kappa(a, b):
    return nan_none(S.cohen_kappa(list(a), list(b)))


def ac1(a, b, cats):
    """Gwet's AC1: (po - pe) / (1 - pe), pe = sum_k pi_k (1 - pi_k) / (K - 1), pi_k = mean share of k over both raters."""
    n, K = len(a), len(cats)
    po = raw(a, b)
    pi = [(a.count(k) + b.count(k)) / (2 * n) for k in cats]
    pe = sum(p * (1 - p) for p in pi) / (K - 1)
    return None if pe == 1 else (po - pe) / (1 - pe)


def weighted_kappa_linear(a, b, cats):
    """Cohen's kappa with linear agreement weights w_ij = 1 - |i - j| / (K - 1) for ordered categories."""
    n, K = len(a), len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    w = np.array([[1 - abs(i - j) / (K - 1) for j in range(K)] for i in range(K)])
    obs = np.array(table(a, b, cats), dtype=float) / n
    pa, pb = obs.sum(1), obs.sum(0)
    po, pe = float((w * obs).sum()), float((w * np.outer(pa, pb)).sum())
    assert all(x in idx for x in a + b), "unexpected FLUENCY value"
    return None if pe == 1 else (po - pe) / (1 - pe)


def boot_kappa(a, b, B, seed):
    """95% percentile interval of Cohen's kappa over B resamples of the pairs; draws where kappa is undefined
    (only one label in the resample) are left out and counted."""
    rng = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    n, vals, undef = len(a), [], 0
    for _ in range(B):
        i = rng.integers(0, n, n)
        k = kappa(a[i].tolist(), b[i].tolist())
        if k is None:
            undef += 1
        else:
            vals.append(k)
    lo, hi = (np.percentile(vals, [2.5, 97.5]).tolist() if vals else (None, None))
    return {"ci95": [lo, hi], "draws": B, "undefined_draws": undef}


def share(x):
    k, n = x.count("YES"), len(x)
    return {"yes": k, "n": n, "share": k / n, "wilson95": list(S.wilson(k, n))}


CATS = {"CONTENT_PRESERVED": BIN, "ANSWER_PRESERVED": BIN, "TIME_HABIT_SHIFT": BIN, "strict_d5": BIN, "FLUENCY": FLU}


def undefined_reason(a, b):
    labs = sorted(set(a) | set(b))
    return f"both raters used only the label {labs[0]} (chance agreement 1)" if len(labs) == 1 else None


def label_block(a, b, cats, B=None, seed=None):
    out = {"n": len(a), "categories": cats, "table_rows_A": table(a, b, cats), "percent_agreement": 100 * raw(a, b),
           "kappa": kappa(a, b), "ac1": ac1(a, b, cats)}
    if out["kappa"] is None:
        out["kappa_note"] = undefined_reason(a, b) or "chance agreement 1"
    elif B:
        out["kappa_bootstrap"] = boot_kappa(a, b, B, seed)
    if cats == FLU:
        out["weighted_kappa_linear"] = weighted_kappa_linear(a, b, cats)
    return out


def strict(r):
    return "YES" if r["CONTENT_PRESERVED"] == "YES" and r.get("TIME_HABIT_SHIFT", "NO") != "YES" else "NO"


def labels(src, keys, col):
    return [strict(src[k]) for k in keys] if col == "strict_d5" else [src[k][col] for k in keys]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT, help="output folder under runs/ (default rendering_audit_agreement)")
    a = ap.parse_args()
    cfg = load("configs/main.yaml")
    st = Study(cfg)
    out_dir = st.p(a.out)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; results are never overwritten")
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    A = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "labels_rendering_audit_audit.jsonl"))}
    R = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "labels_rendering_audit_relabel.jsonl"))}
    Bl = {r["item_key"]: r for r in read_jsonl(st.p("rendering_audit", "audit", "annotator_B", "labels_rendering_audit_audit_B.jsonl"))}
    if len(A) != 150 or set(Bl) != set(A):
        raise SystemExit(f"first pass has {len(A)} pairs; annotator 2's pairs match: {set(Bl) == set(A)}")
    if len(R) != 20 or not set(R) <= set(A):
        raise SystemExit(f"re-label has {len(R)} pairs; all among the first pass: {set(R) <= set(A)}")

    rk, keys = sorted(R), sorted(A)
    intra = {c: label_block(labels(A, rk, c), labels(R, rk, c), cats) for c, cats in CATS.items()}
    rep = read_json(st.p("rendering_audit", "results", "audit.json")).get("relabel", {})
    kc = intra["CONTENT_PRESERVED"]["kappa"]
    if rep and kc is not None and abs(kc - rep.get("kappa", np.nan)) > TOL:
        raise SystemExit(f"re-label kappa {kc} != audit.json {rep.get('kappa')}")
    inter = {c: label_block(labels(A, keys, c), labels(Bl, keys, c), cats, B, seed) for c, cats in CATS.items()}
    inter["content_yes_rate"] = {"A": share(labels(A, keys, "CONTENT_PRESERVED")), "B": share(labels(Bl, keys, "CONTENT_PRESERVED"))}
    t = inter["CONTENT_PRESERVED"]["table_rows_A"]
    inter["A_no_pairs_also_no_by_B"] = {"A_no": t[1][0] + t[1][1], "B_also_no": t[1][1], "B_yes": t[1][0]}
    res = {"config_sha256": cfg.hash, "bootstrap": {"draws": B, "seed": seed}, "intra_rater": intra, "inter_rater": inter}
    write_json(out_dir / "agreement.json", res)
    write_report(out_dir / "rendering_audit_agreement_report.md", res)
    print(f"[rendering_audit-agreement] report -> {out_dir / 'rendering_audit_agreement_report.md'}")


def write_report(path, res) -> None:
    f = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
    L = ["# rendering_audit audit agreement (descriptive)", "", f"Config SHA-256: `{res['config_sha256']}`. A = annotator 1 (independent), "
         "first pass (primary audit, unchanged); R = annotator 1 re-label; B = annotator 2 (independent). Tables: rows A, columns "
         "R or B. The re-label is not compared with B.", ""]

    def section(title, blocks, other):
        L.extend([f"## {title}", "", "| Label | n | Agreement (%) | Cohen's kappa | Linear-weighted kappa | Gwet's AC1 |",
                  "|---|---|---|---|---|---|"])
        for c, blk in blocks.items():
            if c not in CATS:
                continue
            k = f(blk["kappa"]) if blk["kappa"] is not None else "undefined"
            if "kappa_bootstrap" in blk:
                lo, hi = blk["kappa_bootstrap"]["ci95"]
                k += f" [{f(lo)}, {f(hi)}]"
            L.append(f"| {c} | {blk['n']} | {blk['percent_agreement']:.1f} | {k} | {f(blk.get('weighted_kappa_linear'))} | {f(blk['ac1'])} |")
        notes = [f"{c}: {b['kappa_note']}" for c, b in blocks.items() if c in CATS and "kappa_note" in b]
        boots = [f"{c}: {b['kappa_bootstrap']['undefined_draws']} of {b['kappa_bootstrap']['draws']}" for c, b in blocks.items()
                 if c in CATS and "kappa_bootstrap" in b]
        L.append("")
        if notes:
            L.extend(["Undefined kappa: " + "; ".join(notes) + ".", ""])
        if boots:
            L.extend(["Kappa intervals: 95% percentile bootstrap over pairs; draws with undefined kappa left out: " + "; ".join(boots) + ".", ""])
        for c, blk in blocks.items():
            if c not in CATS:
                continue
            cats = blk["categories"]
            L.extend([f"{c} (rows A, columns {other}):", "", "| A \\ " + other + " | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"])
            L.extend(f"| {r} | " + " | ".join(str(x) for x in row) + " |" for r, row in zip(cats, blk["table_rows_A"]))
            L.append("")

    section("Intra-rater: A original vs R re-label (20 pairs)", res["intra_rater"], "R")
    section("Inter-rater: A original vs B (150 pairs)", res["inter_rater"], "B")
    r = res["inter_rater"]["content_yes_rate"]
    L += ["## CONTENT_PRESERVED = YES rate", "", "| Rater | YES | n | Rate | Wilson 95% |", "|---|---|---|---|---|"]
    for who in ("A", "B"):
        s = r[who]
        L.append(f"| {who} | {s['yes']} | {s['n']} | {f(s['share'])} | [{f(s['wilson95'][0])}, {f(s['wilson95'][1])}] |")
    o = res["inter_rater"]["A_no_pairs_also_no_by_B"]
    L += ["", f"Of A's {o['A_no']} CONTENT_PRESERVED = NO pairs, B marked {o['B_also_no']} NO and {o['B_yes']} YES."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
