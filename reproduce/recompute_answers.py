"""Recompute the main answer results and the held-out tests from the per-item answer files in results/per_item/ and
compare them with results/summary/. Runs on CPU from this repository alone (numpy, scipy, pyyaml).

What is recomputed, with the study's own analysis code (src/dialect_compression/gen.py, scripts/heldout.py):
  results/summary/passage_only/passage_only.json   primary, all_questions, accuracy_primary,
                                                   primary_excluding_length_stops
  results/summary/heldout/heldout.json             families
Every other result in results/summary/ is results only.

The per-item files hold, for every answer, a salted hash of the normalized answer (answer_key) and its exact match
and F1 against the SQuAD gold answers (em, f1); answer texts are not shipped. The analysis code therefore runs with
the scoring functions replaced by lookups: exact match and F1 return the shipped em and f1, and an answer change
(flip) is a change of answer_key, which is the study's flip test on normalized answers.

Numbers are compared exactly; with numpy versions other than the one in envs/lock/env-stats.lock.txt a few means can
differ in their last digits (relative difference below 1e-12), which is reported next to the PASS.

Usage: python reproduce/recompute_answers.py      prints PASS or FAIL per result file; exit 1 on any FAIL
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "exploratory")]
PER_ITEM = ROOT / "results" / "per_item"
SUMMARY = ROOT / "results" / "summary"


def norm(x):
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else list(o)))


REL_TOL = 1e-12


def diff(a, b, path="", out=None, near=None, limit=20):
    """Comparison of every key, number, interval end and test decision. Numbers must be equal; a float that differs
    only in its last digits (relative difference below 1e-12) is counted in `near` instead: different numpy
    versions can sum floats in a different order. With the versions in envs/lock/env-stats.lock.txt the match is exact."""
    out = [] if out is None else out
    near = [0] if near is None else near
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, near, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: lengths differ")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", out, near, limit)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        pass
    elif a != b:
        if isinstance(a, float) and isinstance(b, float) and abs(a - b) <= REL_TOL * max(abs(a), abs(b)):
            near[0] += 1
        else:
            out.append(f"{path}: differs")
    return out


def check_manifest() -> list[str]:
    bad = []
    man = json.loads((PER_ITEM / "manifest.json").read_text(encoding="utf-8"))
    for m in man:
        f = PER_ITEM / m["file"]
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != m["sha256"]:
            bad.append(f"{m['file']}: missing or SHA-256 differs from manifest.json")
    return bad


def read_csv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def answers(folder: Path, tag: str, models: list[str], drop_length_stops: bool = False) -> dict:
    """model -> {(qpos, rendering, condition): 'answer_key|f1|em'}, models in the configured order."""
    out = {}
    for m in models:
        a = {}
        for f in sorted((folder / m).glob("shard_*.csv")):
            for r in read_csv(f):
                if r["pid"].split(":")[0] != tag or (drop_length_stops and r["length_stop"] == "True"):
                    continue
                a[(int(r["qpos"]), r["rendering"], r["condition"])] = f"{r['answer_key']}|{float(r['f1'])!r}|{float(r['em'])!r}"
        out[m] = a
    return out


def use_shipped_scores(modules) -> None:
    f1 = lambda a, g: float(a.split("|")[1])  # noqa: E731
    em = lambda a, g: float(a.split("|")[2])  # noqa: E731
    flip = lambda a, b: a.split("|")[0] != b.split("|")[0]  # noqa: E731
    for mod in modules:
        for name, fn in (("f1_score", f1), ("exact_match", em), ("is_flip", flip)):
            if hasattr(mod, name):
                setattr(mod, name, fn)


def questions(name: str) -> dict:
    d = json.loads((PER_ITEM / "item_ids" / name).read_text(encoding="utf-8"))
    return {"questions": [{**q, "answers": []} for q in d["questions"]]}


def main() -> int:
    from dialect_compression import gen as G
    from dialect_compression import metrics as M
    from dialect_compression import score as SC
    from dialect_compression.config import load
    import heldout as H
    import further_analyses as FA

    cfg = load(ROOT / "configs" / "main.yaml")
    st = cfg["stats"]
    B, seed, alpha = st["bootstrap_resamples"], st["bootstrap_seed"], st["alpha"]
    models = list(cfg["generate"]["main_models"])
    report = []

    bad = check_manifest()
    report.append(("results/per_item/manifest.json", not bad, "SHA-256 of every per-item file", bad, 0))
    use_shipped_scores([M, G, SC, H, FA])

    # main answer results: answer changes (flips), dialect gap and accuracy on rendered SQuAD
    o = json.loads((SUMMARY / "passage_only" / "passage_only.json").read_text(encoding="utf-8"))
    items = questions("rendering_audit_items.json")
    sets = json.loads((PER_ITEM / "item_ids" / "passage_only_sets.json").read_text(encoding="utf-8"))
    folder = PER_ITEM / "answers" / "passage_only" / "gen"
    ans, ans_x = answers(folder, "passage_only", models), answers(folder, "passage_only", models, True)
    usable = o["flips_usable"]
    rec = {"primary": G.passage_only_analysis(items, ans, sets["primary"], cfg, usable),
           "all_questions": G.passage_only_analysis(items, ans, list(range(len(items["questions"]))), cfg, usable),
           "accuracy_primary": G.accuracy_table(items, ans, sets["primary"]),
           "primary_excluding_length_stops": G.passage_only_analysis(items, ans_x, sets["primary"], cfg, usable)}
    d, near = [], [0]
    for k, v in rec.items():
        diff(norm(v), o[k], k, d, near)
    report.append(("results/summary/passage_only/passage_only.json", not d, ", ".join(rec), d, near[0]))

    # held-out tests
    o = json.loads((SUMMARY / "heldout" / "heldout.json").read_text(encoding="utf-8"))
    items = questions("heldout_items.json")
    sets = json.loads((PER_ITEM / "item_ids" / "heldout_sets.json").read_text(encoding="utf-8"))
    qs = [items["questions"][i] for i in sets["primary"]]
    ans = answers(PER_ITEM / "answers" / "heldout" / "gen" / "all", "heldout", models)
    d, near = [], [0]
    diff(norm(H.families(qs, ans, FA.qmap_of(items), B, seed, alpha)), o["families"], "families", d, near)
    report.append(("results/summary/heldout/heldout.json", not d, "families", d, near[0]))

    for name, ok, what, d, near in report:
        note = f"; {near} floats equal up to rounding in the last digits" if ok and near else ""
        print(f"{'PASS' if ok else 'FAIL'}  {name}  (compared: {what}{note})")
        for x in d[:10]:
            print(f"        {x}")
    n_bad = sum(not r[1] for r in report)
    print(f"[recompute] {len(report) - n_bad} of {len(report)} PASS")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
