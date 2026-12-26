"""indian_english (exploratory): Indian English retention on the synthetic study: rendering jobs, collection checks,
compression jobs, R, and the analysis against the retention SAE twins."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import fake_study  # noqa: E402
from dialect_compression import config as C  # noqa: E402
from dialect_compression import study as E  # noqa: E402
from dialect_compression import indian_english  # noqa: E402
from dialect_compression.compress import record  # noqa: E402

IND = ["She is always studying in the library only and he is not there today itself.",
       "They were not ready, so the team is going to wait for the results only."]


def _render(st, cfg, rule_type="fake_rule"):
    rows = []
    for j in indian_english.build_render_jobs(st.items(), cfg):
        ok = j["pos"] % 19 != 4
        rows.append({"job_id": j["job_id"], "kind": "passage", "pos": j["pos"], "dialect": j["dialect"],
                     "ok": ok, "text": (f"Paragraph {j['pos']}. " + IND[j["pos"] % 2] + " " + IND[(j["pos"] + 1) % 2]) if ok else None,
                     "method": "whole" if j["pos"] % 4 else "sentence_fallback",
                     "rules": [{"start": 0, "end_incl": 5, "value": "", "type": rule_type}] if ok else []})
    C.write_jsonl(st.p("indian_english", "render", "shards", "shard_000.jsonl"), rows)


def test_indian_english_render_jobs_match_rendering_audit_seeds():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        st = E.Study(cfg)
        jobs = indian_english.build_render_jobs(st.items(), cfg)
        assert len(jobs) == len(st.items()["passages"]) and all(j["kind"] == "passage" for j in jobs)
        assert all(j["dialect"] == "C" and j["dialect_class"] == "IndianDialect" for j in jobs)
        rendering_audit = {j["pos"]: j["k"] for j in E.build_render_jobs(st.items(), cfg) if j["kind"] == "passage"}
        assert all(j["k"] == rendering_audit[j["pos"]] for j in jobs)        # k = paragraph number, as in rendering_audit


def test_indian_english_collect_stops_on_switched_off_feature():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        st = E.Study(cfg)
        indian_english.step_render_jobs(st)
        _render(st, cfg, rule_type="null_prepositions")     # switched off for IndianDialect
        try:
            indian_english.step_render_collect(st)
            raise AssertionError("collect should stop")
        except SystemExit as e:
            assert "switched-off" in str(e)


def test_indian_english_pipeline_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        fake_study.run_all(cfg)                 # retention SAE twins and R exist
        st = E.Study(cfg)
        indian_english.step_render_jobs(st)
        _render(st, cfg)
        indian_english.step_render_collect(st)
        indian_english.step_compress_jobs(st)
        n_usable = sum(1 for p in st.items()["passages"] if p["pos"] % 19 != 4)
        for c in cfg["compress"]["compressors"]:
            js = C.read_jsonl(st.p("indian_english", "compress", f"jobs_{c}.jsonl"))
            assert len(js) == n_usable * len(cfg["compress"]["rates"])
            assert len({j["job_id"] for j in js}) == len(js) and all(":C:" in j["job_id"] for j in js)
            C.write_jsonl(st.p("indian_english", "compress", c, "shard_000.jsonl"),
                          [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], c, j["rho"])}, 0.0) for j in js])
        indian_english.step_compress_collect(st)
        r = C.read_jsonl(st.p("indian_english", "compress", "R.jsonl"))
        assert len(r) == n_usable * len(cfg["compress"]["rates"]) and all(x["compressor"] == "R" for x in r)
        res = indian_english.analyze(st)
        for c in ("L1", "L2", "SC", "R"):
            assert res["main"]["cells"][f"{c}|0.5"]["n"] == n_usable
        # sensitivity: sentence-fallback passages are dropped in no_fallback
        assert res["no_fallback"]["cells"]["L1|0.5"]["n"] < n_usable
        assert set(k.split("|")[0] for k in res["main"]["keep_rates"]) == {"S", "C"}
        assert st.p("indian_english", "report", "indian_english_report.md").exists()
