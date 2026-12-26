"""Main-study pipeline on the synthetic study: items and audit draw, the 7-day re-label rule,
compression jobs and shards, retention families (Holm, H1c), mechanism tables, and the rendering_audit audit columns."""
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import fake_study  # noqa: E402
from dialect_compression import audit as au  # noqa: E402
from dialect_compression import config as C  # noqa: E402
from dialect_compression import study as E  # noqa: E402


def test_items_and_audit_draw_fixed():
    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        a = C.read_json(Path(fake_study.make(t1)["paths"]["runs_dir"]) / "rendering_audit" / "items.json")
        b = C.read_json(Path(fake_study.make(t2)["paths"]["runs_dir"]) / "rendering_audit" / "items.json")
        assert a["checksums"] == b["checksums"] and a["audit"] == b["audit"]
        r = a["audit"]["relabel_positions"]
        assert len(r) == 20 and len(set(r)) == 20 and all(0 <= x < 150 for x in r)
        assert sorted(a["audit"]["order"]) == list(range(160))
        assert len(a["tweets"]) == 40 and a["tweets"][0]["row"] == 10


def test_full_pipeline_and_families():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        out = fake_study.run_all(cfg)
        ret = out["retention"]
        assert set(ret["F1"]) == {"L1", "L2", "SC"} and set(ret["replication_real_aae"]) == {"L1", "L2", "SC"}
        for v in ret["F1"].values():
            assert 0 <= v["holm"]["p_holm"] <= 1 and v["holm"]["p_holm"] >= v["p"] - 1e-12
        assert "H1c" in ret and isinstance(ret["H1c"]["supported"], bool)
        assert len([k for k in ret["cells"] if k.startswith("squad|")]) == 12
        n_usable = sum(1 for p in range(160) if p % 17 != 5)
        assert ret["cells"]["squad|L1|0.5"]["n"] <= n_usable
        assert ret["cells"]["tweets|L2|0.5"]["n"] <= 40
        m = out["mechanism"]
        assert set(m["results"]) >= {"squad", "tweets", "tweets_short", "tweets_long"}
        assert m["coverage"]["L1"]["texts"] == m["coverage"]["L1"]["expected"]
        assert m["results"]["squad"]["score_L1"]["n_clusters"] > 0
        a = out["audit"]
        assert a["n"] == 150 and a["content_yes"] == 135 and a["content_yes_strict_d5"] <= a["content_yes"]
        st = E.Study(cfg)
        assert (st.p("retention", "report", "retention_report.md")).exists() and (st.p("mechanism", "report", "mechanism_report.md")).exists()
        assert (st.p("rendering_audit", "audit", "export", "rendering_audit_audit", "rendering_audit_audit.xlsx")).exists()
        lc = ret["by_lexicon_class"]
        assert lc["ops"].get("Auxiliary", 0) > 0 and "Auxiliary" in lc["classes"]


def test_relabel_needs_seven_days():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        st = E.Study(cfg)
        C.write_json(st.p("rendering_audit", "audit", "rendering_audit_audit_import.json"), {"utc": C.now(), "rows": 150})
        try:
            E.step_audit_export(st, "rendering_audit_relabel")
        except SystemExit as e:
            assert "days" in str(e)
        else:
            raise AssertionError("re-label sheet exported before 7 days")
        old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
        C.write_json(st.p("rendering_audit", "audit", "rendering_audit_audit_import.json"), {"utc": old, "rows": 150})
        E.step_audit_export(st, "rendering_audit_relabel")
        keys = C.read_json(st.p("rendering_audit", "audit", "keys", "rendering_audit_relabel_keys.json"))
        assert len(keys) == 20 and all(k.startswith("R") for k in keys)


def test_shards_cover_jobs_once():
    jobs = list(range(1003))
    got = [x for i in range(24) for x in E.shard(jobs, i, 24)]
    assert got == jobs


def test_compress_jobs_ids_unique_and_rates():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        st = E.Study(cfg)
        jobs = E.build_compress_jobs(st.items(), st.rendered(), cfg)
        for c, js in jobs.items():
            ids = [j["job_id"] for j in js]
            assert len(ids) == len(set(ids))
            assert {j["rho"] for j in js} == set(cfg["compress"]["rates"])


def test_rendering_audit_audit_columns_and_shift_note():
    cols = au.columns_for("rendering_audit_audit")
    assert au.SHIFT_COLUMN in cols and cols.index(au.SHIFT_COLUMN) == cols.index("note") - 1
    assert au.SHIFT_COLUMN not in au.columns_for("p0_audit")
    keys = {"E001": {}}
    row = {"pair_id": "E001", "dialect": "AAVE", "CONTENT_PRESERVED": "YES", "ANSWER_PRESERVED": "YES",
           "FLUENCY": "NONE", au.SHIFT_COLUMN: "YES", "note": ""}
    errs = au.validate([row], keys, au.allowed_for(cols))
    assert any("TIME_HABIT_SHIFT" in e for e in errs)
    # the note must quote the changed words
    assert any("TIME_HABIT_SHIFT" in e for e in au.validate([{**row, "note": "habitual be"}], keys, au.allowed_for(cols)))
    assert au.validate([{**row, "note": '"has hosted" -> "hosts"'}], keys, au.allowed_for(cols)) == []
    assert au.validate([{**row, "note": "was built \u2192 built, voice"}], keys, au.allowed_for(cols)) == []
    # the sheet explains the rule in the header comments
    import tempfile
    from openpyxl import load_workbook
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "rendering_audit_audit.xlsx"
        au.write_sheet(path, [{"pair_id": "E001", "dialect": "A"}], cols)
        ws = load_workbook(path).active
        heads = {c.value: c.comment.text if c.comment else "" for c in ws[1]}
        assert "quoting the changed words" in heads["note"] and "different" in heads[au.SHIFT_COLUMN]


def test_record_plan_write_and_verify():
    from dialect_compression import plan_record as P

    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        cfg = C.Config({**cfg, "plan_sources": {k: "0" * 64 for k in cfg["plan_sources"]}})
        rev = {"squad": {"repo": "r", "config": "c", "revision": "v", "split": "validation", "paragraphs": 160, "questions": 320},
               "real_aae": {"rows": 60, "sha256": "x", "study_rows": 40},
               "meetingbank": {"repo": "m", "revision": "v", "file": "f", "rows": 2, "sha256": "y"},
               "models": {"llama2": {"repo": "a", "revision": "b", "path": "/p"}}}
        C.write_json(cfg.path("data_dir", "revisions_main.json"), rev)
        try:
            P.write(cfg)
        except P.PlanRecordError as e:
            assert "unit tests" in str(e)
        else:
            raise AssertionError("plan record written without a unit-test log")
        C.write_json(P.unit_tests_file(cfg), {"passed": True, "code_hash": C.code_hash()})
        P.write(cfg)
        # baseline as git would give it at the recorded commit: the current files and configuration
        commit = P._saved_full(cfg)["meta"]["git_commit"]
        C.write_json(P.baseline_file(cfg), {"commit": commit, "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                                            "modules": {p.name: C.sha256_file(p) for p in C.PKG_DIR.glob("*.py")}})
        P.verify(cfg)
        try:
            P.write(cfg)
        except P.PlanRecordError as e:
            assert "never re-written" in str(e)
        else:
            raise AssertionError("plan_record_main.md re-written")
        changed = C.Config({**cfg, "compress": {**cfg["compress"], "rates": [0.5]}})
        try:
            P.verify(changed)
        except P.PlanRecordError as e:
            assert "config:compress" in str(e)
        else:
            raise AssertionError("a changed configuration passed verification")
        later = C.Config({**cfg, "plan_sources": {k: "1" * 64 for k in cfg["plan_sources"]}, "new_section": {"a": 1}})
        P.verify(later)          # later plan text and new sections belong to plan_record_gen.md
        base = C.read_json(P.baseline_file(cfg))
        base["modules"]["stats.py"] = "0" * 64
        C.write_json(P.baseline_file(cfg), base)
        try:
            P.verify(cfg)
        except P.PlanRecordError as e:
            assert "reproduce the code hash" in str(e)
        else:
            raise AssertionError("a baseline that does not reproduce the code hash was accepted")


def test_fixed_check_from_git():
    """Per-module baseline from the commit plan_record_main.md records: a fixed module that differs stops the run
    unless fixed_changes logs it; a non-fixed module (cli.py) may differ."""
    import shutil
    import subprocess

    from dialect_compression import plan_record as P

    def git(repo, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True)

    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        repo = Path(t) / "repo"
        shutil.copytree(C.PKG_DIR, repo / "src" / "dialect_compression", ignore=shutil.ignore_patterns("__pycache__"))
        (repo / "configs").mkdir()
        import yaml
        fixed_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
        (repo / "configs" / "main.yaml").write_text(yaml.safe_dump(fixed_cfg), encoding="utf-8")
        stats = repo / "src" / "dialect_compression" / "stats.py"
        stats.write_text(stats.read_text(encoding="utf-8") + "\n# fixed version\n", encoding="utf-8")
        cli = repo / "src" / "dialect_compression" / "cli.py"
        cli.write_text(cli.read_text(encoding="utf-8") + "\n# older dispatcher\n", encoding="utf-8")
        git(repo, "init", "-q")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "fixed")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        base = P.baseline_from_git(repo, commit)
        state = {"code_hash": P.combined_code_hash(base["modules"]), "config_hash": C.stable_hash(base["config"])}
        P.path(cfg).parent.mkdir(parents=True, exist_ok=True)
        P.path(cfg).write_text("```json\n" + json.dumps({"state": state, "meta": {"git_commit": commit}}) + "\n```\n", encoding="utf-8")
        try:
            P.fixed_check(cfg, repo)
        except P.PlanRecordError as e:
            assert "module:stats.py" in str(e) and "cli.py" not in str(e)
        else:
            raise AssertionError("a changed fixed module passed")
        assert P.baseline_file(cfg).exists()      # saved for compute nodes, re-checked on every read
        now_sha = C.sha256_file(C.PKG_DIR / "stats.py")
        logged = C.Config({**cfg, "fixed_changes": {"module:stats.py": {"sha256": now_sha, "decision": "change log row X"}}})
        rec = P.fixed_check(logged, repo)
        assert rec["modules"]["stats.py"]["status"] == "logged_change" and rec["logged_changes"] == ["module:stats.py"]
        assert rec["modules"]["compress.py"]["status"] == "identical" and "cli.py" in rec["not_fixed_modules"]
        assert rec["plan_record_main_code_hash"] == state["code_hash"]
        stale = C.Config({**logged, "fixed_changes": {**logged["fixed_changes"],
                                                        "module:score.py": {"sha256": "1" * 64, "decision": "d"}}})
        try:
            P.fixed_check(stale, repo)
        except P.PlanRecordError as e:
            assert "module:score.py" in str(e)
        else:
            raise AssertionError("a fixed_changes entry that matches no file passed")


def test_texts_without_words_have_no_keep_rate():
    """REAL-AAE has tweets whose one side has no word tokens: they must not crash the keep-rate
    summaries or turn the means into NaN, and they are counted."""
    from dialect_compression.compress import record
    from dialect_compression.summaries import keep_by_length

    jobs = [{"job_id": "tweets:1:SAE:L1:0.5", "corpus": "tweets", "pos": 1, "rendering": "SAE", "compressor": "L1",
             "rho": 0.5, "text": "\U0001F602\U0001F602 !!"},
            {"job_id": "tweets:2:SAE:L1:0.5", "corpus": "tweets", "pos": 2, "rendering": "SAE", "compressor": "L1",
             "rho": 0.5, "text": "we was there today"}]
    comp = {j["job_id"]: record(j, {"compressed_prompt": "we was there" if j["pos"] == 2 else "!!"}, 0.0) for j in jobs}
    assert comp["tweets:1:SAE:L1:0.5"]["n_words"] == 0
    kb = keep_by_length(comp)
    assert all(v["mean"] == v["mean"] for v in kb.values()) and sum(v["n"] for k, v in kb.items() if "words" in k) == 1


def test_window_tail_regions_and_analysis():
    """The retention L1 window diagnostic: covered tokens as llmlingua 0.2.2's loop leaves them (checked against the
    package's own iterative_compress_prompt with a stand-in model), word regions and the per-region numbers."""
    from dialect_compression import window_tail as T

    assert [T.covered(n, w) for n, w in ((290, 200), (399, 200), (400, 200), (490, 200), (686, 200), (150, 150))] == \
        [199, 399, 399, 399, 599, 149]
    text = "aa bb cc dd"
    offs = [(0, 2), (2, 5), (5, 8), (8, 11)]              # one token per word, leading space attached
    assert T.word_regions(text, offs, 2) == ["window", "window", "tail", "tail"]
    assert T.word_regions(text, [(0, 2), (2, 5), (5, 7), (7, 11)], 3) == ["window", "window", "straddle", "tail"]
    texts = {("squad", 1, "S"): "the man is at home now", ("squad", 1, "A"): "the man be at home now"}
    regions = {k: ["window", "window", "window", "window", "tail", "tail"] for k in texts}
    records = {("squad", 1, "S", 0.5): {"compressed": "man is home now"}, ("squad", 1, "A", 0.5): {"compressed": "man home now"}}
    r = T.analyze(texts, regions, records, [0.5], 200, 86)
    kb = r["keep_by_region"]["squad|S|0.5"]
    assert kb["window"]["words"] == 4 and abs(kb["window"]["keep_rate_words"] - 0.5) < 1e-12 and kb["tail"]["keep_rate_words"] == 1.0
    ds = r["delta_s"]["squad|0.5"]
    assert ds["all"]["estimate"] == -1.0 and ds["window"]["estimate"] == -1.0 and ds["tail"]["n"] == 0
    assert r["tail_size"]["squad"]["mean_tail_words"] == {"S": 2.0, "A": 2.0}
