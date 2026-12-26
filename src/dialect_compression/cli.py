"""

Order (README.md; run through ./run_main.sh):
  download -> warmup-render / warmup-compress -> test -> items -> record_plan (commit it)
  rendering_audit: render-jobs -> render (CPU array) -> render-collect -> audit-export --sheet rendering_audit_audit
      -> (you label) -> audit-import --sheet rendering_audit_audit -> after >= 7 days: audit-export / audit-import
      --sheet rendering_audit_relabel -> audit-report
  retention: compress-jobs -> compress --compressor C --shard i --nshards n (GPU) -> compress-collect
      -> random-control -> analyze-retention
  mechanism: mech-score --scorer S --shard i --nshards n (GPU) -> mech-meetingbank -> mech-analyze

"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from . import config as C
from .isolation import _inside, check_config, forbidden_roots, install_guard

COMMANDS = ["download", "warmup-render", "warmup-compress", "test", "items", "record_plan", "render-jobs", "render",
            "render-collect", "audit-export", "audit-import", "audit-report", "compress-jobs", "compress",
            "compress-collect", "random-control", "analyze-retention", "mech-score", "mech-meetingbank", "mech-analyze",
            "rendered_vs_natural-render-jobs", "rendered_vs_natural-render-collect", "rendered_vs_natural-compress-jobs", "rendered_vs_natural-compress-collect", "rendered_vs_natural-analyze",
            # second plan record (generation)
            "download-gen", "setup-items", "setup-collect", "setup-generate", "setup-report", "protection-check-jobs",
            "protection-check-report", "passage_only-prompts", "record-plan-gen", "generate", "question_aware-jobs", "question_aware-collect", "protection-jobs",
            "protection-collect", "analyze-passage_only", "analyze-question_aware", "analyze-protection", "analyze-scale_precision", "record-plan-protection", "amendment-gen", "amendment-protection", "redial-items", "redial-jobs", "redial-collect",
            "analyze-redial", "random_protection-jobs", "random_protection-collect", "analyze-random_protection", "l1-tail", "nshards",
            "indian_english-render-jobs", "indian_english-render-collect", "indian_english-compress-jobs", "indian_english-compress-collect", "analyze-indian_english",
            "status"]

GEN_EXPS = ("passage_only", "question_aware", "protection", "scale_precision", "redial", "random_protection")
COMPRESS_EXPS = ("retention", "rendered_vs_natural", "SETUP", "protection_check", "question_aware", "protection", "redial", "random_protection", "indian_english")
redial_FIXED = ("module:redial.py", "config:redial")          # recorded by plan_record_gen amendment 2
random_protection_FIXED = ("module:random_protection.py", "config:random_protection")       # recorded by plan_record_protection amendment 1
indian_english_FIXED = ("module:indian_english.py", "config:indian_english")          # recorded by plan_record_gen amendment 3


def _gen_shards(cfg, exp: str, m: str) -> int:
    if exp == "redial":
        return cfg["redial"]["gen_shards"][m]
    if exp == "random_protection":
        return cfg["random_protection"]["gen_shards"][m]
    return cfg["generate"]["shards"][exp][m]


def _compress_shards(cfg, exp: str, c: str) -> int:
    return {"retention": lambda: cfg["compress"]["shards"][c], "rendered_vs_natural": lambda: cfg["rendered_vs_natural"]["shards"][c],
            "SETUP": lambda: 1, "protection_check": lambda: 1, "question_aware": lambda: cfg["question_aware"]["shards"][c],
            "protection": lambda: cfg["protection"]["shards"][c], "redial": lambda: cfg["redial"]["shards"][c],
            "random_protection": lambda: cfg["random_protection"]["shards"][c], "indian_english": lambda: cfg["indian_english"]["shards"][c]}[exp]()


def _cmd_test(cfg) -> None:
    r = subprocess.run([sys.executable, str(C.ROOT / "tests" / "run_tests.py")], cwd=C.ROOT)
    from .plan_record import unit_tests_file
    C.write_json(unit_tests_file(cfg), {"passed": r.returncode == 0, "code_hash": C.code_hash(),
                                        "git_commit": C.git_commit(), "utc": C.now()})
    if r.returncode:
        raise SystemExit("unit tests failed")


def _status(st) -> None:
    cfg = st.cfg
    from .plan_record import path as plan_record_path, unit_tests_file
    checks = [("data/revisions_main.json", cfg.path("data_dir", "revisions_main.json")),
              ("setup/unit_tests.json", unit_tests_file(cfg)), ("rendering_audit/items.json", st.p("rendering_audit", "items.json")),
              ("plan_record/plan_record_main.md", plan_record_path(cfg)),
              ("rendering_audit/render/jobs.jsonl", st.p("rendering_audit", "render", "jobs.jsonl")),
              ("rendering_audit/render/rendered.json", st.p("rendering_audit", "render", "rendered.json")),
              ("rendering_audit/audit/labels_rendering_audit_audit.jsonl", st.p("rendering_audit", "audit", "labels_rendering_audit_audit.jsonl")),
              ("rendering_audit/audit/labels_rendering_audit_relabel.jsonl", st.p("rendering_audit", "audit", "labels_rendering_audit_relabel.jsonl")),
              ("rendering_audit/results/audit.json", st.p("rendering_audit", "results", "audit.json"))]
    for c in cfg["compress"]["compressors"]:
        n = cfg["compress"]["shards"][c]
        done = len(list(st.p("retention", "compress", c).glob("shard_*.jsonl")))
        checks.append((f"retention/compress/{c} shards {done}/{n}", st.p("retention", "compress", f"{c}.jsonl")))
    checks += [("retention/compress/R.jsonl", st.p("retention", "compress", "R.jsonl")),
               ("retention/report/retention_report.md", st.p("retention", "report", "retention_report.md"))]
    for s in cfg["mechanism"]["scorers"]:
        n = cfg["mechanism"]["shards"][s]
        done = len(list(st.p("mechanism", "scores", s).glob("shard_*.jsonl")))
        checks.append((f"mechanism/scores/{s} shards {done}/{n}", st.p("mechanism", "scores", s, f"shard_{n - 1:03d}.jsonl")))
    checks += [("mechanism/meetingbank_counts.json", st.p("mechanism", "meetingbank_counts.json")),
               ("mechanism/report/mechanism_report.md", st.p("mechanism", "report", "mechanism_report.md"))]
    for name, p in checks:
        print(f"  [{'x' if p.exists() else ' '}] {name}")


def _shard_args(a, ap, n_default: int) -> tuple[int, int]:
    i = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    n = a.nshards or n_default
    if not 0 <= i < n:
        ap.error(f"--shard must be in 0..{n - 1}")
    return i, n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="dialect_compression", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--task", type=int, help="render: array task index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--ntasks", type=int, help="render: number of array tasks (default from config)")
    ap.add_argument("--compressor", choices=["L1", "L2", "SC", "LL"])
    ap.add_argument("--model", help="generate / setup-generate: answer model id from configs/main.yaml")
    ap.add_argument("--scorer", choices=["L1", "L2", "SC"])
    ap.add_argument("--shard", type=int, help="compress / mech-score: shard index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--nshards", type=int, help="compress / mech-score: number of shards (default from config)")
    ap.add_argument("--sheet", choices=["rendering_audit_audit", "rendering_audit_relabel"])
    ap.add_argument("--experiment", choices=["rendering_audit", "retention", "rendered_vs_natural", "SETUP", "protection_check", "passage_only", "question_aware", "protection", "scale_precision", "redial", "random_protection", "indian_english"],
                    help="render: rendering_audit, rendered_vs_natural or indian_english; compress: retention, rendered_vs_natural, SETUP, protection_check, question_aware, protection, redial, random_protection, indian_english; "
                         "generate: passage_only, question_aware, protection, scale_precision, redial, random_protection")
    ap.add_argument("--decision", help="amendment-gen / amendment-protection: the change log entry the amendment records")
    ap.add_argument("--force", action="store_true", help="record-plan-gen / record-plan-protection: overwrite before it is committed (must be logged)")
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    if cfg.get("study") != "main":
        raise SystemExit(f"{a.config} is not the main-study configuration")
    if _inside(C.Path(cfg["_config_file"]), forbidden_roots(cfg)):
        raise SystemExit("isolation: the configuration file lies in an excluded location")
    check_config(cfg)
    install_guard(cfg)

    from .plan_record import fixed_check, fixed_summary, path as main_plan_record
    if a.command not in ("test", "nshards") and main_plan_record(cfg).exists():
        # every step: the code and settings of rendering_audit, retention, scorer_analysis and rendered_vs_natural are as plan_record_main.md froze them
        print(fixed_summary(fixed_check(cfg)), file=sys.stderr)

    if a.command == "nshards":      # used by run_main.sh: number of array tasks for --experiment and --model/--compressor
        if a.model:
            print(_gen_shards(cfg, a.experiment, a.model))
        else:
            print(_compress_shards(cfg, a.experiment, a.compressor))
        return
    if a.command == "download":
        from .data import download_main
        download_main(cfg)
        return
    if a.command == "test":
        _cmd_test(cfg)
        return
    if a.command == "warmup-render":
        from .render import warmup
        warmup(cfg)
        return
    if a.command == "warmup-compress":
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            nltk.download(pkg, download_dir=os.environ.get("NLTK_DATA"), quiet=True)
        print("[warmup] NLTK punkt data ready")
        return

    from . import mechanism as MECHANISM
    from . import study as E
    from .plan_record import verify
    st = E.Study(cfg)

    if a.command == "items":
        E.step_items(st)
    elif a.command == "record_plan":
        if a.force:
            ap.error("plan_record_main.md is fixed and never re-written; later code is recorded in plan_record_gen.md")
        from .plan_record import write
        write(cfg)
        print("plan record written to plan_record/plan_record_main.md; commit and push it before rendering")
    elif a.command == "render-jobs":
        verify(cfg)
        E.step_render_jobs(st)
    elif a.command == "render":
        verify(cfg)
        from .render import run_shard
        task = a.task if a.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        ntasks = a.ntasks or cfg["render"]["array_tasks"]
        exp = a.experiment or "rendering_audit"
        if exp not in ("rendering_audit", "rendered_vs_natural", "indian_english"):
            ap.error("render: --experiment rendering_audit, rendered_vs_natural or indian_english")
        if exp == "indian_english":
            from .plan_record import verify_gen
            verify_gen(cfg, require=indian_english_FIXED)
        rows = run_shard(C.read_jsonl(st.p(exp, "render", "jobs.jsonl")), task, ntasks, cfg["render"])
        C.write_jsonl(st.p(exp, "render", "shards", f"shard_{task:03d}.jsonl"), rows)
        print(f"[render] task {task}/{ntasks}: {len(rows)} texts, {sum(not r['ok'] for r in rows)} failed")
    elif a.command == "render-collect":
        E.step_render_collect(st)
    elif a.command == "audit-export":
        if not a.sheet:
            ap.error("--sheet rendering_audit_audit or rendering_audit_relabel is required")
        E.step_audit_export(st, a.sheet)
    elif a.command == "audit-import":
        if not a.sheet:
            ap.error("--sheet rendering_audit_audit or rendering_audit_relabel is required")
        E.step_audit_import(st, a.sheet)
    elif a.command == "audit-report":
        E.step_audit_report(st)
    elif a.command == "compress-jobs":
        verify(cfg)
        E.step_compress_jobs(st)
    elif a.command == "compress":
        verify(cfg)
        if not a.compressor:
            ap.error("--compressor is required")
        from .compress import run_jobs
        exp = a.experiment or "retention"
        if exp not in COMPRESS_EXPS:
            ap.error(f"compress: --experiment one of {COMPRESS_EXPS}")
        if exp == "question_aware":
            from .plan_record import verify_gen
            verify_gen(cfg)
        elif exp == "protection":
            from .plan_record import verify_protection
            verify_protection(cfg)
        elif exp == "redial":
            from .plan_record import verify_gen
            verify_gen(cfg, require=redial_FIXED)
        elif exp == "random_protection":
            from .plan_record import verify_protection
            verify_protection(cfg, require=random_protection_FIXED)
        elif exp == "indian_english":
            from .plan_record import verify_gen
            verify_gen(cfg, require=indian_english_FIXED)
        i, n = _shard_args(a, ap, _compress_shards(cfg, exp, a.compressor))
        jobs = E.shard(C.read_jsonl(st.p(exp, "compress", f"jobs_{a.compressor}.jsonl")), i, n)
        if exp in ("protection_check", "protection", "random_protection"):    # force-kept words: protect.py wraps the fixed compress.py
            from .protect import run_protected_jobs
            rows = run_protected_jobs(jobs, a.compressor, cfg)
        else:
            rows = run_jobs(jobs, a.compressor, cfg)
        C.write_jsonl(st.p(exp, "compress", a.compressor, f"shard_{i:03d}.jsonl"), rows)
        C.write_json(st.p(exp, "provenance", f"compress_{a.compressor}_{i:03d}.json"),
                     C.provenance(cfg, "compress", {"compressor": a.compressor, "shard": i, "nshards": n, "n": len(rows)}))
        print(f"[compress] {a.compressor} shard {i}/{n}: {len(rows)} texts")
    elif a.command == "compress-collect":
        E.step_compress_collect(st)
    elif a.command == "random-control":
        E.step_random_control(st)
    elif a.command == "analyze-retention":
        E.step_analyze_retention(st)
    elif a.command == "mech-score":
        verify(cfg)
        if not a.scorer:
            ap.error("--scorer is required")
        i, n = _shard_args(a, ap, cfg["mechanism"]["shards"][a.scorer])
        MECHANISM.step_score(st, a.scorer, i, n)
        C.write_json(st.p("mechanism", "provenance", f"score_{a.scorer}_{i:03d}.json"),
                     C.provenance(cfg, "mech-score", {"scorer": a.scorer, "shard": i, "nshards": n}))
    elif a.command == "mech-meetingbank":
        MECHANISM.step_meetingbank(st)
    elif a.command == "mech-analyze":
        MECHANISM.step_analyze(st)
    elif a.command == "rendered_vs_natural-render-jobs":
        verify(cfg)
        from . import rendered_vs_natural
        rendered_vs_natural.step_render_jobs(st)
    elif a.command == "rendered_vs_natural-render-collect":
        from . import rendered_vs_natural
        rendered_vs_natural.step_render_collect(st)
    elif a.command == "rendered_vs_natural-compress-jobs":
        verify(cfg)
        from . import rendered_vs_natural
        rendered_vs_natural.step_compress_jobs(st)
    elif a.command == "rendered_vs_natural-compress-collect":
        from . import rendered_vs_natural
        rendered_vs_natural.step_compress_collect(st)
    elif a.command == "rendered_vs_natural-analyze":
        from . import rendered_vs_natural
        rendered_vs_natural.analyze(st)
        print(f"[rendered_vs_natural-analyze] report -> {st.p('rendered_vs_natural', 'report', 'rendered_vs_natural_report.md')}")
    elif a.command in ("indian_english-render-jobs", "indian_english-render-collect", "indian_english-compress-jobs", "indian_english-compress-collect", "analyze-indian_english"):
        from . import indian_english as INDIAN_ENGLISH      # exploratory Indian English retention
        from .plan_record import verify_gen
        verify_gen(cfg, require=indian_english_FIXED)
        {"indian_english-render-jobs": INDIAN_ENGLISH.step_render_jobs, "indian_english-render-collect": INDIAN_ENGLISH.step_render_collect,
         "indian_english-compress-jobs": INDIAN_ENGLISH.step_compress_jobs, "indian_english-compress-collect": INDIAN_ENGLISH.step_compress_collect,
         "analyze-indian_english": INDIAN_ENGLISH.analyze}[a.command](st)
        if a.command == "analyze-indian_english":
            print(f"[analyze-indian_english] report -> {st.p('indian_english', 'report', 'indian_english_report.md')}")
    elif a.command == "l1-tail":      # analysis of retention's L1 outputs only; retention is not changed
        from .window_tail import step_window_tail
        step_window_tail(st)
    elif a.command in ("download-gen", "setup-items", "setup-collect", "setup-generate", "setup-report", "protection-check-jobs",
                       "protection-check-report", "passage_only-prompts", "record-plan-gen", "generate", "question_aware-jobs", "question_aware-collect", "protection-jobs",
                       "protection-collect", "analyze-passage_only", "analyze-question_aware", "analyze-protection", "analyze-scale_precision", "record-plan-protection", "amendment-gen",
                       "amendment-protection", "redial-items", "redial-jobs", "redial-collect", "analyze-redial", "random_protection-jobs", "random_protection-collect",
                       "analyze-random_protection"):
        from . import gen as G
        from . import protection as PROTECTION
        from . import redial as REDIAL
        from . import random_protection as RANDOM_PROTECTION
        from .plan_record import verify_gen, verify_protection, write_gen, write_gen_amendment, write_protection, write_protection_amendment
        cmd = a.command
        if cmd in ("setup-generate", "generate") and a.model not in cfg["generate"]["models"]:
            ap.error(f"--model one of {list(cfg['generate']['models'])}")
        if cmd == "download-gen":
            G.step_download_gen(st)
        elif cmd == "setup-items":
            verify(cfg)
            G.step_setup_items(st)
        elif cmd == "setup-collect":
            G.step_setup_collect(st)
        elif cmd == "setup-generate":
            verify(cfg)
            G.step_setup_generate(st, a.model)
        elif cmd == "setup-report":
            G.step_setup_report(st)
        elif cmd == "protection-check-jobs":
            verify(cfg)
            PROTECTION.step_trial_jobs(st)
        elif cmd == "protection-check-report":
            PROTECTION.step_trial_report(st)
        elif cmd == "passage_only-prompts":
            verify(cfg)
            G.step_passage_only_prompts(st)
        elif cmd == "record-plan-gen":
            write_gen(cfg, force=a.force)
            print("generation plan record written to plan_record/plan_record_gen.md; commit and push it before any generation")
        elif cmd == "generate":
            exp = a.experiment
            if exp not in GEN_EXPS:
                ap.error(f"generate: --experiment one of {GEN_EXPS}")
            if exp == "protection":
                verify_protection(cfg)
            elif exp == "random_protection":
                verify_protection(cfg, require=random_protection_FIXED)
            elif exp == "redial":
                verify_gen(cfg, require=redial_FIXED)
            else:
                verify_gen(cfg)
            i, n = _shard_args(a, ap, _gen_shards(cfg, exp, a.model))
            if exp == "redial":
                REDIAL.step_generate(st, a.model, i, n)     # redial's own token budget
            else:
                G.step_generate(st, exp, a.model, i, n)
        elif cmd == "question_aware-jobs":
            verify_gen(cfg)
            G.step_question_aware_jobs(st)
        elif cmd == "question_aware-collect":
            G.step_question_aware_collect(st)
        elif cmd == "amendment-gen":
            rec = write_gen_amendment(cfg, a.decision or "")
            print(f"amendment {rec['amendment']} appended to plan_record/plan_record_gen.md (changed: {', '.join(rec['changed'])}); "
                  "commit and push it before any run that uses the changed values")
        elif cmd == "amendment-protection":
            rec = write_protection_amendment(cfg, a.decision or "")
            print(f"amendment {rec['amendment']} appended to plan_record/plan_record_protection.md (changed: {', '.join(rec['changed'])}); "
                  "commit and push it before any run that uses the changed values")
        elif cmd == "redial-items":
            verify(cfg)
            REDIAL.step_items(st)
        elif cmd == "redial-jobs":
            verify_gen(cfg, require=redial_FIXED)
            REDIAL.step_jobs(st)
        elif cmd == "redial-collect":
            verify_gen(cfg, require=redial_FIXED)
            REDIAL.step_collect(st)
        elif cmd == "analyze-redial":
            verify_gen(cfg, require=redial_FIXED)
            REDIAL.step_analyze(st)
        elif cmd == "random_protection-jobs":
            verify_protection(cfg, require=random_protection_FIXED)
            RANDOM_PROTECTION.step_jobs(st)
        elif cmd == "random_protection-collect":
            verify_protection(cfg, require=random_protection_FIXED)
            RANDOM_PROTECTION.step_collect(st)
        elif cmd == "analyze-random_protection":
            verify_protection(cfg, require=random_protection_FIXED)
            RANDOM_PROTECTION.step_analyze(st)
        elif cmd == "record-plan-protection":
            write_protection(cfg, force=a.force)
            print("protection plan record written to plan_record/plan_record_protection.md; commit and push it before any protection run")
        elif cmd == "protection-jobs":
            verify_protection(cfg)
            PROTECTION.step_protection_jobs(st)
        elif cmd == "protection-collect":
            PROTECTION.step_protection_collect(st)
        elif cmd == "analyze-passage_only":
            verify_gen(cfg)
            G.step_analyze_passage_only(st)
        elif cmd == "analyze-question_aware":
            verify_gen(cfg)
            G.step_analyze_question_aware(st)
        elif cmd == "analyze-protection":
            verify_protection(cfg)
            PROTECTION.step_analyze_protection(st)
        elif cmd == "analyze-scale_precision":
            verify_gen(cfg)
            G.step_analyze_scale_precision(st)
    elif a.command == "status":
        _status(st)


if __name__ == "__main__":
    main()
