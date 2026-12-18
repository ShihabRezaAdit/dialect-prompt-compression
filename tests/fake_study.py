"""A small synthetic main study (160 SQuAD-like paragraphs, 40 tweet pairs) in a temporary folder, used
by the isolation and analysis tests. Not a test module itself."""
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dialect_compression import config as C  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402

SAE = ["She is always studying at the library and he is not there today.",
       "They were not ready, so the team is going to wait for the results."]
AAE = ["She always be studying at the library and he ain't there today.",
       "They wasn't ready, so the team finna wait for the results."]


def fake_compress(text: str, c: str, rho: float) -> str:
    keep = [t.text for t in sv.tokens(text) if zlib.crc32(f"{c}{rho}{t.norm}".encode()) % 100 < 100 * rho + 10]
    return " ".join(keep)


def make(tmp) -> C.Config:
    tmp = Path(tmp)
    cfg = C.load(ROOT / "configs" / "main.yaml")
    cfg = C.Config({**cfg, "paths": {"data_dir": str(tmp / "data"), "runs_dir": str(tmp / "runs"), "plan_record_dir": str(tmp / "plan_record")},
                    "stats": {**cfg["stats"], "bootstrap_resamples": 50}})
    from dialect_compression import study as E

    paras = []
    for i in range(160):
        paras.append({"pnum": i, "title": f"T{i}", "context": f"Paragraph {i}. " + SAE[i % 2] + " " + SAE[(i + 1) % 2],
                      "questions": [{"qid": f"q{i}_{j}", "question": f"Where is she {j}?", "answers": ["the library"]} for j in range(2)]})
    tweets = [{"aae_text": AAE[r % 2] + f" #{r}", "sae_text": SAE[r % 2] + f" #{r}"} for r in range(60)]
    tweets[20]["sae_text"] = "\U0001F602\U0001F602 !!"   # a side without word tokens, as in REAL-AAE
    items = E.build_items(paras, tweets, list(range(10, 50)), cfg)
    st = E.Study(cfg)
    C.write_json(st.p("rendering_audit", "items.json"), items)
    rendered = {}
    for p in items["passages"]:
        ok = p["pos"] % 17 != 5
        dia = f"Paragraph {p['pos']}. " + AAE[p["pos"] % 2] + " " + AAE[(p["pos"] + 1) % 2]
        rendered[f"passage:{p['pos']}:A"] = {"ok": ok, "text": dia if ok else None, "method": "whole" if p["pos"] % 3 else "no_coref",
                                             "rules": [{"start": 0, "end_incl": len(p["context"]) - 1, "value": "", "type": "fake_rule"}]}
    for q in items["questions"]:
        rendered[f"question:{q['pos']}:A"] = {"ok": q["pos"] % 23 != 7, "text": q["question"].replace("is she", "she be") if q["pos"] % 23 != 7 else None,
                                              "method": "whole", "rules": []}
    C.write_json(st.p("rendering_audit", "render", "rendered.json"), rendered)
    from dialect_compression.compress import record
    jobs = E.build_compress_jobs(items, rendered, cfg)
    for c, js in jobs.items():
        C.write_jsonl(st.p("retention", "compress", f"jobs_{c}.jsonl"), js)
        C.write_jsonl(st.p("retention", "compress", f"{c}.jsonl"),
                      [record(j, {"compressed_prompt": fake_compress(j["text"], c, j["rho"])}, 0.0) for j in js])
    rng = np.random.default_rng(1)
    from dialect_compression import mechanism as LLAMA70B
    for s in cfg["mechanism"]["scorers"]:
        rows = [{"uid": f"{u['corpus']}:{u['pos']}:{u['rendering']}", "scores": rng.random(len(sv.tokens(u["text"]))).tolist()}
                for u in LLAMA70B.score_units(st)]
        C.write_jsonl(st.p("mechanism", "scores", s, "shard_000.jsonl"), rows)
    mb = LLAMA70B.meetingbank_counts([(SAE[0], "She studying library he not there"), (AAE[1], "They wasn't ready team wait results")])
    C.write_json(st.p("mechanism", "meetingbank_counts.json"), mb)
    labels = [{"item_key": f"passage:{i}:A", "CONTENT_PRESERVED": "YES" if i % 10 else "NO", "ANSWER_PRESERVED": "YES" if i % 10 else "NO",
               "FLUENCY": "NONE", "TIME_HABIT_SHIFT": "YES" if i % 7 == 0 else "NO"} for i in range(150)]
    C.write_jsonl(st.p("rendering_audit", "audit", "labels_rendering_audit_audit.jsonl"), labels)
    return cfg


def run_all(cfg) -> dict:
    from dialect_compression import mechanism as LLAMA70B
    from dialect_compression import study as E

    st = E.Study(cfg)
    E.step_audit_export(st, "rendering_audit_audit")
    E.step_audit_report(st)
    E.step_random_control(st)
    E.step_analyze_retention(st)
    LLAMA70B.step_analyze(st)
    return {"retention": C.read_json(st.p("retention", "results", "retention.json")),
            "mechanism": C.read_json(st.p("mechanism", "results", "mechanism.json")),
            "audit": C.read_json(st.p("rendering_audit", "results", "audit.json"))}


def make_rendered_vs_natural(cfg) -> None:
    """Fake rendered_vs_natural renderings (SAE tweet -> rule-like AAVE) and compressions, after make() and run_all()."""
    from dialect_compression import study as E
    from dialect_compression import rendered_vs_natural
    from dialect_compression.compress import record

    st = E.Study(cfg)
    items = st.items()
    rendered = {}
    for t in items["tweets"]:
        txt = t["sae"].replace("were not", "wasn't").replace("is always", "be").replace("is going to", "finna")
        rendered[f"tweet:{t['pos']}:A"] = {"job_id": f"tweet:{t['pos']}:A", "kind": "tweet", "pos": t["pos"],
                                            "ok": True, "text": txt, "method": "whole", "rules": []}
    C.write_json(st.p("rendered_vs_natural", "render", "rendered.json"), rendered)
    for c, js in rendered_vs_natural.build_compress_jobs(st).items():
        C.write_jsonl(st.p("rendered_vs_natural", "compress", f"jobs_{c}.jsonl"), js)
        C.write_jsonl(st.p("rendered_vs_natural", "compress", c, "shard_000.jsonl"),
                      [record(j, {"compressed_prompt": fake_compress(j["text"], c, j["rho"])}, 0.0) for j in js])
    rendered_vs_natural.step_compress_collect(st)


def fix(cfg) -> None:
    """A minimal plan_record_main.md for the current code and configuration, with the per-module baseline that
    git would give at its commit (the fixed check then finds every module identical)."""
    import json

    from dialect_compression import plan_record as P
    later = ("generate", "setup_check", "question_aware", "protection", "random_protection", "scale_precision", "redial", "fixed_changes")   # sections added after plan_record_main.md
    base = {"commit": "fake", "config": {k: v for k, v in cfg.items() if not k.startswith("_") and k not in later},
            "modules": {p.name: C.sha256_file(p) for p in C.PKG_DIR.glob("*.py")}}
    state = {"code_hash": C.code_hash(), "config_hash": C.stable_hash(base["config"])}
    P.path(cfg).parent.mkdir(parents=True, exist_ok=True)
    P.path(cfg).write_text("```json\n" + json.dumps({"state": state, "meta": {"git_commit": "fake"}}) + "\n```\n", encoding="utf-8")
    C.write_json(P.baseline_file(cfg), base)
