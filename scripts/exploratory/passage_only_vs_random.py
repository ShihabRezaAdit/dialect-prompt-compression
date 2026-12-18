"""Exploratory: each compressor minus random deletion in passage-only compression.

For LLMLingua (L1), LLMLingua-2 (L2) and Selective Context (SC), the per-question difference
[item(C) - item(R)] of the passage_only flip item (Delta_phi) and gap item (Delta_gamma), averaged over the questions
both conditions have, with the passage_only paired cluster bootstrap (2,000 resamples, seed 86, clusters = SQuAD
paragraphs). Random deletion's own Delta_phi and Delta_gamma are reported next to every difference.
Answer-preserved questions (runs/passage_only/sets.json, primary), rho 0.5, models llama8b-gemma9b; once with all answers and
once without answers stopped by max_tokens (as passage_only's secondary analysis). No new generation; no Holm family.

Reads only (nothing under runs/ except runs/passage_only_vsR/ is written):
  configs/main.yaml
  runs/rendering_audit/items.json                       questions, gold answers, paragraph of each question
  runs/passage_only/sets.json                        the 9,544 answer-preserved questions
  runs/passage_only/prompts.jsonl                    to check that no passage_only answer is missing
  runs/passage_only/gen/<llama8b..gemma9b>/shard_*.jsonl       the saved passage_only answers (and their length_stop flags)
  runs/passage_only/results/passage_only.json                  only to check that the recomputed cells equal the reported ones
Writes:
  runs/passage_only_vsR/passage_only_vs_random.json
  runs/passage_only_vsR/passage_only_vs_random_report.md

Run from the repository root with env-stats active:  python scripts/exploratory/passage_only_vs_random.py
"""
import sys
from pathlib import Path

from dialect_compression import gen as G
from dialect_compression import metrics as M
from dialect_compression import stats as S
from dialect_compression.config import load, read_json, read_jsonl, write_json
from dialect_compression.study import Study

OUT = "passage_only_vsR"
COMPRESSORS = ("L1", "L2", "SC")
MEASURES = (("phi", M.flip_items), ("gamma", M.gap_items))
TOL = 1e-12


def cell(values: dict, qmap: dict, B: int, seed: int) -> dict:
    """Mean over questions with the passage_only paired cluster bootstrap (same as gen._cell, without TOST)."""
    if not values:
        return {"n": 0}
    sums, counts = M.cluster_sums(values, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws),
            "n": int(counts.sum()), "clusters": len(sums)}


def analysis(qs, answers, qmap, B, seed, reported) -> dict:
    """answers[model] = answer_map; reported = the matching passage_only.json block (cells and reference_R)."""
    out = {}
    for m, a in answers.items():
        for name, fn in MEASURES:
            r_items = fn(qs, a, "A", "R")
            r_cell = cell(r_items, qmap, B, seed)
            rep = reported["reference_R"].get(f"{name}|{m}|R", {})
            if abs(r_cell["estimate"] - rep.get("estimate", float("nan"))) > TOL:
                raise SystemExit(f"{name}|{m}|R: recomputed {r_cell['estimate']} != passage_only.json {rep.get('estimate')}")
            for c in COMPRESSORS:
                c_items = fn(qs, a, "A", c)
                c_cell = cell(c_items, qmap, B, seed)
                rep = reported["cells"].get(f"{name}|{m}|{c}", {})
                if abs(c_cell["estimate"] - rep.get("estimate", float("nan"))) > TOL:
                    raise SystemExit(f"{name}|{m}|{c}: recomputed {c_cell['estimate']} != passage_only.json {rep.get('estimate')}")
                shared = sorted(set(c_items) & set(r_items))
                diff = cell({q: c_items[q] - r_items[q] for q in shared}, qmap, B, seed)
                out[f"{name}|{m}|{c}"] = {"compressor": c_cell, "random": r_cell, "compressor_minus_random": diff}
    return out


def fmt(c: dict) -> str:
    if not c or c.get("estimate") is None:
        return "n/a"
    return f"{c['estimate']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"


def main() -> None:
    cfg = load("configs/main.yaml")
    st = Study(cfg)
    out_dir = st.p(OUT)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; this exploratory analysis writes to a new folder only")
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    items = st.items()
    sets = read_json(st.p("passage_only", "sets.json"))
    prompts = read_jsonl(st.p("passage_only", "prompts.jsonl"))
    passage_only = read_json(st.p("passage_only", "results", "passage_only.json"))
    qs = [items["questions"][i] for i in sets["primary"]]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    models = cfg["generate"]["main_models"]
    ans = {m: G.answer_map(G.answers_of(st, "passage_only", m, prompts), "passage_only") for m in models}
    ans_x = {m: G.answer_map(G.answers_of(st, "passage_only", m, drop_length_stops=True), "passage_only") for m in models}
    res = {"status": "exploratory; outside every Holm family",
           "questions": len(qs), "bootstrap": {"resamples": B, "seed": seed, "cluster": "SQuAD paragraph"},
           "all_answers": analysis(qs, ans, qmap, B, seed, passage_only["primary"]),
           "without_length_stops": analysis(qs, ans_x, qmap, B, seed, passage_only["primary_excluding_length_stops"])}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "passage_only_vs_random.json", res)

    L = ["# Passage-only compression: each compressor minus random deletion (exploratory)", "",
         f"Config SHA-256: `{cfg.hash}`. {len(qs)} answer-preserved questions, rho 0.5; paired cluster bootstrap "
         f"({B} resamples, seed {seed}, clusters = paragraphs). Estimates on the 0-1 scale.", "",
         "Recomputed compressor and R cells equal runs/passage_only/results/passage_only.json (checked).", ""]
    for part, title in (("all_answers", "All answers"), ("without_length_stops", "Without answers stopped by max_tokens")):
        L += [f"## {title}", "", "| Measure | Model | Compressor | Compressor | Random deletion | Compressor - random [95% CI] | n | clusters |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in res[part].items():
            name, m, c = k.split("|")
            d = v["compressor_minus_random"]
            L.append(f"| {name} | {m} | {c} | {fmt(v['compressor'])} | {fmt(v['random'])} | {fmt(d)} | {d.get('n')} | {d.get('clusters')} |")
        L.append("")
    (out_dir / "passage_only_vs_random_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[passage_only-vs-random] {out_dir / 'passage_only_vs_random.json'}; report {out_dir / 'passage_only_vs_random_report.md'}")


if __name__ == "__main__":
    sys.exit(main())
