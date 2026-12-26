"""Main-study plan record.

plan_record/plan_record_main.md is written and committed to git before any main-study text is rendered,
compressed or scored. It records the configuration hash, the plan sources and the fixed annotation
guide (SHA-256), the item lists with checksums, the data revisions (SQuAD, REAL-AAE file SHA-256,
MeetingBank-LLMCompressed), the pinned model revisions, the environment lock files, the code hash
with its passing unit-test log, the hypotheses, the confirmatory families and the priorities.
Rendering, compression and mechanism scoring verify it and refuse to start if anything differs.

plan_record_main.md is fixed at its committed version. It is never re-written: code written after it is
recorded only in plan_record_gen.md. Its single code hash covers the whole package, so fixed_check()
splits it into one SHA-256 per module, taken from the files at the git commit plan_record_main.md records
and checked to reproduce its code hash (and the configuration at that commit to reproduce its config
hash)."""
from __future__ import annotations

import json
import os
import re
import subprocess

from .config import (PKG_DIR, ROOT, Config, code_hash, git_commit, now, read_json, sha256_bytes, sha256_file,
                     sha256_text, stable_hash)

LOCKS = ("env-render", "env-compress", "env-sc", "env-gen", "env-stats")
FILE = "plan_record_main.md"


class PlanRecordError(RuntimeError):
    pass


def path(cfg: Config):
    return cfg.path("plan_record_dir", FILE)


def unit_tests_file(cfg: Config):
    return cfg.run_dir("setup") / "unit_tests.json"


def _state(cfg: Config) -> dict:
    items_file = cfg.path("runs_dir", "rendering_audit", "items.json")
    if not items_file.exists():
        raise PlanRecordError("runs/rendering_audit/items.json not found: run ./run_main.sh items first")
    revs_file = cfg.path("data_dir", "revisions_main.json")
    if not revs_file.exists():
        raise PlanRecordError("data/revisions_main.json not found: run ./run_main.sh download first")
    revs = read_json(revs_file)
    bad = [k for k, v in cfg["plan_sources"].items() if not v or str(v).startswith("PLACEHOLDER")]
    if bad:
        raise PlanRecordError(f"plan_sources {bad} are not filled in configs/main.yaml")
    locks = {}
    for name in LOCKS:
        p = ROOT / "envs" / "lock" / f"{name}.lock.txt"
        if not p.exists():
            raise PlanRecordError(f"{p} missing: run ./run_main.sh setup and commit envs/lock/")
        locks[name] = sha256_file(p)
    return {
        "study": cfg["study"],
        "seed": cfg["seed"],
        "config_hash": cfg.hash,
        "plan_sources_sha256": cfg["plan_sources"],
        "item_lists_sha256": read_json(items_file)["checksums"],
        "data": {"squad": {k: revs["squad"][k] for k in ("repo", "config", "revision", "split", "paragraphs", "questions")},
                 "real_aae": revs["real_aae"],
                 "meetingbank": {k: revs["meetingbank"][k] for k in ("repo", "revision", "file", "rows", "sha256")}},
        "model_revisions": {k: {"repo": v["repo"], "revision": v["revision"]} for k, v in revs["models"].items()},
        "env_locks_sha256": locks,
        "hypotheses": cfg["hypotheses"],
        "priorities": cfg["priorities"],
        "code_hash": code_hash(),
    }


def _unit_tests_ok(cfg: Config) -> dict:
    p = unit_tests_file(cfg)
    if not p.exists():
        raise PlanRecordError("unit tests have not been run: ./run_main.sh test")
    t = read_json(p)
    if not t.get("passed") or t.get("code_hash") != code_hash():
        raise PlanRecordError("unit tests did not pass for the current code: ./run_main.sh test")
    return t


def write(cfg: Config) -> dict:
    p = path(cfg)
    if p.exists():
        raise PlanRecordError(f"{p} is fixed at its committed version and is never re-written; code written after it is "
                          "recorded in plan_record_gen.md, and a change to a fixed module is logged under fixed_changes")
    state = _state(cfg)
    meta = {"written_utc": now(), "git_commit": git_commit(), "unit_tests": _unit_tests_ok(cfg)}
    body = [
        "# Main-study plan record 1 of 2: must-have experiments",
        "",
        f"Written {meta['written_utc']} at git commit `{meta['git_commit']}`, before any main-study text was "
        "rendered, compressed or scored. The configuration, prompts, item lists, hypotheses, families and the "
        "pipeline below are fixed; any change is logged with its reason in the change log and reported.",
        "",
        "This is the first of two main-study plan records. It records the "
        "SHA-256 of the internal execution plan's source (plan_sources_sha256 below), so the passage_only hypotheses, "
        "the H3 rule, the four answer models and their pinned revisions, the prompt templates and every "
        "threshold are fixed by the plan text from this commit on. The second, generation plan record "
        "fixes the passage_only code and the result of the Mistral-7B-Instruct-v0.3 and Gemma-2-9B-it setup check; it "
        "is committed before any passage_only answer is generated, and no accuracy or flip analysis of main-study data "
        "takes place before it.",
        "",
        "Confirmatory dialect: AAVE. Families: F1 (three Delta_s tests, Holm) on SQuAD at keep rate 0.5, with "
        "REAL-AAE as the replication family; F2 to F4 are confirmatory only if their experiment is run. H3 is "
        "supported if at least 6 of the 12 AAVE accuracy cells widen the gap significantly and none narrows it "
        "significantly; accuracy is measured on answer-preserved questions, with all questions as a secondary analysis.",
        "",
        "```json",
        json.dumps({"state": state, "meta": meta}, indent=1, sort_keys=True),
        "```",
        "",
    ]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(body), encoding="utf-8")
    return state


def saved(cfg: Config) -> dict:
    p = path(cfg)
    if not p.exists():
        raise PlanRecordError(f"{p} not found: run ./run_main.sh record_plan and commit it before rendering, "
                          "compressing or scoring main-study texts")
    m = re.search(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))["state"]


def _saved_full(cfg: Config) -> dict:
    p = path(cfg)
    if not p.exists():
        raise PlanRecordError(f"{p} not found")
    m = re.search(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))


# State fields checked by fixed_check() instead (per module and per configuration section), or allowed to
# change after plan_record_main.md: the plan hashes (later plan text is recorded in plan_record_gen.md) and the priorities.
NOT_COMPARED = ("code_hash", "config_hash", "plan_sources_sha256", "priorities")


def verify(cfg: Config) -> None:
    old, cur = saved(cfg), _state(cfg)
    diffs = sorted(k for k in set(old) | set(cur) if k not in NOT_COMPARED and old.get(k) != cur.get(k))
    if diffs:
        raise PlanRecordError(f"plan record mismatch in {diffs}; refusing to run")
    fixed_check(cfg)


# ---------------------------------------------------------------- fixed modules and configuration

# Modules at the plan_record_main commit that are not fixed: the command dispatcher, the plan record code
# itself, the package markers, and generate.py (answer generation, used by no experiment that has run).
# None of them computes an rendering_audit, retention, scorer_analysis or rendered_vs_natural number.
NOT_FIXED_MODULES = ("__init__.py", "__main__.py", "cli.py", "generate.py", "plan_record.py")
NOT_FIXED_CONFIG = ("fixed_changes", "plan_sources", "priorities")
PKG_REL, CFG_REL = "src/dialect_compression", "configs/main.yaml"


def baseline_file(cfg: Config):
    return cfg.path("runs_dir", "setup", "fixed_baseline.json")


def _git(repo, *args) -> bytes:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=60)
    if out.returncode != 0:
        raise PlanRecordError(f"git {' '.join(args)} failed: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout


def baseline_from_git(repo, commit: str) -> dict:
    """Per-module SHA-256 of the package modules and the parsed configs/main.yaml at `commit`."""
    import yaml

    names = [n for n in _git(repo, "ls-tree", "--name-only", f"{commit}:{PKG_REL}").decode().split("\n") if n.endswith(".py")]
    modules = {n: sha256_bytes(_git(repo, "show", f"{commit}:{PKG_REL}/{n}")) for n in names}
    config = yaml.safe_load(_git(repo, "show", f"{commit}:{CFG_REL}").decode("utf-8"))
    return {"commit": commit, "modules": modules, "config": config}


def combined_code_hash(modules: dict) -> str:
    """The package code hash (config.code_hash) from per-module hashes."""
    return sha256_text("".join(n + modules[n] for n in sorted(modules)))


def _check_baseline(base: dict, state: dict, commit: str) -> None:
    if base.get("commit") != commit:
        raise PlanRecordError(f"fixed baseline is for commit {base.get('commit')}, plan_record_main.md records {commit}")
    if combined_code_hash(base["modules"]) != state["code_hash"]:
        raise PlanRecordError("the per-module hashes do not reproduce the code hash in plan_record_main.md")
    if stable_hash(base["config"]) != state["config_hash"]:
        raise PlanRecordError("the configuration at the plan_record_main commit does not reproduce its config hash")


def baseline(cfg: Config, repo=ROOT) -> dict:
    """Per-module hashes of the code plan_record_main.md froze. Read from runs/setup/fixed_baseline.json if present
    (compute nodes need no git), else derived from git and saved there; either way checked to reproduce the
    code hash and config hash recorded in plan_record_main.md, so the file needs no trust."""
    full = _saved_full(cfg)
    state, commit = full["state"], full["meta"]["git_commit"]
    f = baseline_file(cfg)
    if f.exists():
        base = read_json(f)
    else:
        base = baseline_from_git(repo, commit)
        _check_baseline(base, state, commit)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(base, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
    _check_baseline(base, state, commit)
    return base


def fixed_check(cfg: Config, repo=ROOT) -> dict:
    """Compare every fixed module and configuration section with the plan_record_main commit. Returns the record
    kept in plan_record_gen.md; raises if anything differs without a fixed_changes entry."""
    base = baseline(cfg, repo)
    changes = cfg.get("fixed_changes") or {}
    bad_entries = [k for k, v in changes.items() if not (isinstance(v, dict) and v.get("sha256") and str(v.get("decision", "")).strip())]
    if bad_entries:
        raise PlanRecordError(f"fixed_changes entries {bad_entries} need sha256 and decision (the change log entry)")
    modules, sections, unlogged, logged = {}, {}, [], []

    def judge(key: str, fixed: str, cur: str | None) -> dict:
        rec = {"sha256": fixed}
        if cur == fixed:
            rec["status"] = "identical"
        elif cur is not None and changes.get(key, {}).get("sha256") == cur:
            rec.update(status="logged_change", now=cur, decision=changes[key]["decision"])
            logged.append(key)
        else:
            rec.update(status="unlogged_change", now=cur)
            unlogged.append(key)
        return rec

    for n, h in sorted(base["modules"].items()):
        if n in NOT_FIXED_MODULES:
            continue
        p = PKG_DIR / n
        modules[n] = judge(f"module:{n}", h, sha256_file(p) if p.exists() else None)
    for k, v in sorted(base["config"].items()):
        if k in NOT_FIXED_CONFIG:
            continue
        sections[k] = judge(f"config:{k}", stable_hash(v), stable_hash(cfg[k]) if k in cfg else None)
    stale = sorted(k for k in set(changes) - set(logged) if k.startswith(("module:", "config:")))
    if unlogged or stale:
        raise PlanRecordError(f"fixed by plan_record_main.md (commit {base['commit'][:7]}) but changed without a fixed_changes "
                          f"entry: {unlogged}; fixed_changes entries that do not match the current files: {stale}. "
                          "A change to a module or setting used by rendering_audit, retention, scorer_analysis or rendered_vs_natural is a change to finished "
                          "experiments: log it in the change log and list it under fixed_changes.")
    return {"plan_record_main_commit": base["commit"], "plan_record_main_sha256": sha256_file(path(cfg)),
            "plan_record_main_code_hash": combined_code_hash(base["modules"]), "plan_record_main_config_hash": stable_hash(base["config"]),
            "modules": modules, "config_sections": sections,
            "not_fixed_modules": sorted(n for n in base["modules"] if n in NOT_FIXED_MODULES),
            "not_fixed_config": sorted(k for k in base["config"] if k in NOT_FIXED_CONFIG),
            "logged_changes": sorted(logged)}


def fixed_summary(rec: dict) -> str:
    return (f"[fixed] {len(rec['modules'])} modules and {len(rec['config_sections'])} config sections match plan_record_main.md "
            f"(commit {rec['plan_record_main_commit'][:7]}); logged changes: {rec['logged_changes'] or 'none'}")


# ---------------------------------------------------------------- per-module freezing for plan_record_gen and plan_record_protection

def module_hashes(names) -> dict:
    return {n: sha256_file(PKG_DIR / n) for n in sorted(names) if (PKG_DIR / n).exists()}


def section_hashes(cfg: Config, names) -> dict:
    return {k: stable_hash(cfg[k]) for k in sorted(names) if k in cfg}


def compare_fixed(label: str, prefix: str, fixed: dict, current: dict, cfg: Config) -> list[str]:
    """Keys of `fixed` ({"module:x.py": sha, "config:sec": sha}) whose current hash differs, unless
    fixed_changes lists "<prefix>:<key>" with the current hash and a change-log entry."""
    changes = cfg.get("fixed_changes") or {}
    bad = []
    for k, h in fixed.items():
        cur = current.get(k)
        if cur == h:
            continue
        ch = changes.get(f"{prefix}:{k}", {})
        if cur is not None and isinstance(ch, dict) and ch.get("sha256") == cur and str(ch.get("decision", "")).strip():
            continue
        bad.append(k)
    return bad


def _fixed_items(cfg: Config, modules, sections) -> dict:
    return {**{f"module:{n}": h for n, h in module_hashes(modules).items()},
            **{f"config:{k}": h for k, h in section_hashes(cfg, sections).items()}}


def _read_state(p) -> dict:
    m = re.search(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))["state"]


def _write_doc(p, title: str, intro: list[str], state: dict, cfg: Config) -> None:
    meta = {"written_utc": now(), "git_commit": git_commit(), "unit_tests": _unit_tests_ok(cfg)}
    body = [f"# {title}", "", f"Written {meta['written_utc']} at git commit `{meta['git_commit']}`. " + intro[0], *intro[1:],
            "", "```json", json.dumps({"state": state, "meta": meta}, indent=1, sort_keys=True), "```", ""]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(body), encoding="utf-8")


# ---------------------------------------------------------------- second plan record (passage_only, question_aware, scale_precision)

GEN_FILE = "plan_record_gen.md"
protection_FILE = "plan_record_protection.md"
# Not fixed by plan_record_gen.md: the dispatcher and the plan record code (as for plan_record_main.md), protection's own
# modules (fixed by plan_record_protection.md) and the retention L1 window diagnostic.
GEN_NOT_FIXED_MODULES = NOT_FIXED_MODULES[:2] + ("cli.py", "plan_record.py", "protection.py", "random_protection.py", "protect.py", "window_tail.py")
GEN_NOT_FIXED_CONFIG = NOT_FIXED_CONFIG + ("protection", "random_protection")
protection_MODULES = ("protection.py", "protect.py", "random_protection.py")      # random_protection.py: added by protection amendment 1
protection_CONFIG = ("protection", "random_protection")
# protection and random_protection depend on plan_record_gen.md as it stood with its first two amendments (max_tokens; redial). The protection check hashes
# that part of the file only, so later generation amendments (3 on: redial correction, indian_english) do not lock protection and random_protection
#. The hash equals the one plan_record_protection.md
# amendment 1 recorded for the whole file at that time.
protection_GEN_ADDENDA = 2


def gen_prefix(text: str, k: int) -> str:
    """plan_record_gen.md through its amendment k: everything before the heading of amendment k + 1."""
    i = text.find(f"\n## Amendment {k + 1}\n")
    return text if i < 0 else text[:i]


def gen_prefix_sha256(cfg: Config, k: int = protection_GEN_ADDENDA) -> str:
    import hashlib
    data = gen_path(cfg).read_bytes()
    i = data.find(f"\n## Amendment {k + 1}\n".encode())
    return hashlib.sha256(data if i < 0 else data[:i]).hexdigest()


def gen_path(cfg: Config):
    return cfg.path("plan_record_dir", GEN_FILE)


def protection_path(cfg: Config):
    return cfg.path("plan_record_dir", protection_FILE)


def _gen_fixed(cfg: Config) -> dict:
    mods = [p.name for p in PKG_DIR.glob("*.py") if p.name not in GEN_NOT_FIXED_MODULES]
    return _fixed_items(cfg, mods, [k for k in cfg if not k.startswith("_") and k not in GEN_NOT_FIXED_CONFIG])


def _gen_state(cfg: Config) -> dict:
    runs = cfg.path("runs_dir")
    need = {"data/revisions_gen.json": cfg.path("data_dir", "revisions_gen.json"),
            "runs/SETUP/results/setup_check.json": runs / "SETUP" / "results" / "setup_check.json",
            "runs/passage_only/sets.json": runs / "passage_only" / "sets.json",
            "runs/SETUP/items.json": runs / "SETUP" / "items.json"}
    miss = [k for k, p in need.items() if not p.exists()]
    if miss:
        raise PlanRecordError(f"missing before the generation plan record: {miss}")
    revs = read_json(need["data/revisions_gen.json"])
    setup = read_json(need["runs/SETUP/results/setup_check.json"])
    absent = [m for m in cfg["setup_check"]["models"] if setup.get(m, {}).get("missing", m not in setup)]
    if absent:
        raise PlanRecordError(f"setup check not run for {absent}")
    mt = cfg["generate"]["max_tokens"]
    stale = [m for m in cfg["setup_check"]["models"] if setup[m].get("max_tokens") != mt]
    if stale:
        raise PlanRecordError(f"the setup check of {stale} was not run with max_tokens = {mt}: re-run setup-gen and setup-report")
    return {
        "study": cfg["study"],
        "experiments": ["passage_only", "marker_loss", "question_aware", "scale_precision"],
        "plan_record_main_sha256": sha256_file(path(cfg)),
        "answer_models": {m: {"repo": v["repo"], "revision": v["revision"]} for m, v in revs["models"].items()},
        "setup_check": {m: {k: setup[m][k] for k in ("prompts", "identical", "passed", "noise_floor_uncompressed", "flips_usable",
                                                     "max_tokens")}
                        for m in cfg["setup_check"]["models"]},
        "setup_items_sha256": read_json(need["runs/SETUP/items.json"])["checksum"],
        "sets_and_prompts_sha256": read_json(need["runs/passage_only/sets.json"])["checksums"],
        # redial (ReDial) items, recorded by amendment 2 before any redial run
        "redial_items_sha256": read_json(runs / "redial" / "items.json")["checksum"] if (runs / "redial" / "items.json").exists() else None,
        "generation": {k: cfg["generate"][k] for k in ("main_models", "dtype", "max_model_len", "tensor_parallel_size",
                                                      "temperature", "max_tokens", "seed", "batch_invariant", "margins")},
        "fixed_sha256": _gen_fixed(cfg),
        # recorded, not compared: the code and configuration as a whole, the plan text and the result of the
        # plan_record_main check at writing time (every step repeats that check)
        "fixed_check": fixed_check(cfg),
        "config_hash": cfg.hash,
        "plan_sources_sha256": cfg["plan_sources"],
        "code_hash": code_hash(),
    }


GEN_NOT_COMPARED = ("fixed_check", "config_hash", "plan_sources_sha256", "code_hash", "fixed_sha256")


def write_gen(cfg: Config, force: bool = False) -> dict:
    p = gen_path(cfg)
    if p.exists() and not force:
        raise PlanRecordError(f"{p} already exists; a change after the plan record must be logged in the change log")
    state = _gen_state(cfg)
    _write_doc(p, "Main-study plan record 2: generation experiments passage_only, question_aware and scale_precision", [
        "Committed before any passage_only, question_aware or scale_precision answer is generated and before any accuracy or flip analysis of "
        "main-study data. It fixes the code and settings of passage_only (with marker_loss), question_aware and scale_precision module by module "
        "(fixed_sha256: one SHA-256 per module and per configuration section; protection's modules and its "
        "configuration section are fixed separately by plan_record_protection.md, change log: generation plan record "
        "split) and records the result of the setup check of Mistral-7B-Instruct-v0.3, Gemma-2-9B-it and the two "
        "FP8 Llama models (200 non-study prompts twice; pass at least 196 identical; fallback as in the decisions "
        "log). The hypotheses, the H3 rule, the models, prompts and thresholds were fixed by the plan hash in "
        "plan record 1. Any change after this point is logged in the change log and reported.",
        "",
        "Plan record 1 (plan_record_main.md) is not re-written; its SHA-256 is recorded below. code_hash is the "
        "whole package at this commit. fixed_check records that the code and settings used by rendering_audit, retention, scorer_analysis and rendered_vs_natural "
        "are byte-identical to the commit plan record 1 records; every step repeats this check and stops on "
        "an unlogged difference."], state, cfg)
    return state


def _json_blocks(p) -> list[dict]:
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)]


def _fixed_state(p) -> dict:
    """A plan record's state with its amendments applied in order: each amendment replaces the top-level values
    it lists (a logged change recorded before it takes effect); the original block is never edited."""
    blocks = _json_blocks(p)
    state = dict(blocks[0]["state"])
    for b in blocks[1:]:
        if "amendment" in b:
            state.update(b["state_changes"])
    return state


def gen_fixed_state(cfg: Config) -> dict:
    return _fixed_state(gen_path(cfg))


def protection_fixed_state(cfg: Config) -> dict:
    return _fixed_state(protection_path(cfg))


def write_gen_amendment(cfg: Config, decision: str) -> dict:
    return _write_amendment(cfg, gen_path(cfg), gen_fixed_state, _gen_state, decision, "passage_only, question_aware, scale_precision and redial")


def write_protection_amendment(cfg: Config, decision: str) -> dict:
    return _write_amendment(cfg, protection_path(cfg), protection_fixed_state, _protection_state, decision, "protection and random_protection")


def _write_amendment(cfg: Config, p, fixed_fn, state_fn, decision: str, exps: str) -> dict:
    """Append an amendment to a plan record, recording every recorded value that now differs (the new
    values in full). Refuses if nothing differs."""
    if not p.exists():
        raise PlanRecordError(f"{p} not found")
    if not decision.strip():
        raise PlanRecordError("an amendment needs --decision: the change log entry it records")
    old, cur = fixed_fn(cfg), state_fn(cfg)
    changed = {k: cur[k] for k in sorted(set(old) | set(cur))
               if k not in GEN_NOT_COMPARED and k != "fixed_sha256" and old.get(k) != cur.get(k)}
    if old["fixed_sha256"] != cur["fixed_sha256"]:
        changed["fixed_sha256"] = cur["fixed_sha256"]
    if not changed:
        raise PlanRecordError("nothing differs from plan_record_gen.md and its amendments; no amendment written")
    n = 1 + sum(1 for b in _json_blocks(p)[1:] if "amendment" in b)
    diff_keys = sorted(changed) if "fixed_sha256" not in changed else sorted(
        [k for k in changed if k != "fixed_sha256"] + [k for k in cur["fixed_sha256"] if old["fixed_sha256"].get(k) != cur["fixed_sha256"][k]])
    rec = {"amendment": n, "written_utc": now(), "git_commit": git_commit(), "unit_tests": _unit_tests_ok(cfg),
           "decision": decision, "changed": diff_keys, "state_changes": changed,
           "plan_sources_sha256": cfg["plan_sources"], "code_hash": code_hash()}
    text = ["", f"## Amendment {n}", "",
            f"Written {rec['written_utc']} at git commit `{rec['git_commit']}`, before any run that uses the changed values. "
            f"Change log: {decision} Changed: {', '.join(diff_keys)}. The plan record above is unchanged; every "
            f"{exps} step checks the current code and settings against it with this amendment applied.", "",
            "```json", json.dumps(rec, indent=1, sort_keys=True), "```", ""]
    with p.open("a", encoding="utf-8") as f:
        f.write("\n".join(text))
    return rec


def _require(old: dict, require, doc: str, step: str) -> None:
    miss = [k for k in require if k not in old.get("fixed_sha256", {})]
    if miss:
        raise PlanRecordError(f"{doc} does not fix {miss} yet: write and commit the amendment ({step}) before this run")


def verify_gen(cfg: Config, require=()) -> None:
    p = gen_path(cfg)
    if not p.exists():
        raise PlanRecordError(f"{p} not found: run ./run_main.sh record-plan-gen and commit it before any generation")
    old, cur = gen_fixed_state(cfg), _gen_state(cfg)
    _require(old, require, "plan_record_gen.md", "amendment-gen")
    diffs = sorted(k for k in set(old) | set(cur) if k not in GEN_NOT_COMPARED and old.get(k) != cur.get(k))
    bad = compare_fixed("plan_record_gen.md", "gen", old["fixed_sha256"], cur["fixed_sha256"], cfg)
    if diffs or bad:
        raise PlanRecordError(f"generation plan record mismatch in {diffs + bad}; refusing to run. A change to a module "
                          "or setting it froze is logged in the change log and listed under fixed_changes as "
                          "'gen:<module or config key>'.")


# ---------------------------------------------------------------- third plan record (protection)

def _protection_state(cfg: Config) -> dict:
    if not gen_path(cfg).exists():
        raise PlanRecordError("plan_record_gen.md must be written and committed before plan_record_protection.md")
    verify_gen(cfg)
    f = cfg.path("runs_dir", "protection_check", "results", "trial.json")
    if not f.exists():
        raise PlanRecordError("runs/protection_check/results/trial.json missing: run ./run_main.sh protection-check and protection-check-report")
    trial = read_json(f)
    if not trial.get("passed"):
        raise PlanRecordError("the protection trial check did not pass; fix protection before its plan record")
    return {
        "study": cfg["study"],
        "experiments": ["protection"],
        "plan_record_main_sha256": sha256_file(path(cfg)),
        "plan_record_gen_sha256": gen_prefix_sha256(cfg),      # the original and amendments 1-2 only (protection_GEN_ADDENDA)
        "protection_check": {c: trial[c] for c in ("L1", "L2", "SC")},
        "fixed_sha256": _fixed_items(cfg, protection_MODULES, protection_CONFIG),
        "fixed_check": fixed_check(cfg),
        "config_hash": cfg.hash,
        "plan_sources_sha256": cfg["plan_sources"],
        "code_hash": code_hash(),
    }


def write_protection(cfg: Config, force: bool = False) -> dict:
    p = protection_path(cfg)
    if p.exists() and not force:
        raise PlanRecordError(f"{p} already exists; a change after the plan record must be logged in the change log")
    state = _protection_state(cfg)
    _write_doc(p, "Main-study plan record 3: the protection mitigation", [
        "Committed after the protection trial check passed and before any protection text is compressed for the study or any protection "
        "answer is generated. It fixes protection's own modules (protection.py, protect.py) and its configuration section, "
        "records the trial-check result and the SHA-256 of plan records 1 and 2, whose fixed code protection also "
        "uses. protection is exploratory. Any change after this point "
        "is logged in the change log and reported."], state, cfg)
    return state


def verify_protection(cfg: Config, require=()) -> None:
    p = protection_path(cfg)
    if not p.exists():
        raise PlanRecordError(f"{p} not found: run ./run_main.sh record-plan-protection and commit it before any protection run")
    old, cur = protection_fixed_state(cfg), _protection_state(cfg)
    _require(old, require, "plan_record_protection.md", "amendment-protection")
    diffs = sorted(k for k in set(old) | set(cur) if k not in GEN_NOT_COMPARED and old.get(k) != cur.get(k))
    bad = compare_fixed("plan_record_protection.md", "protection", old["fixed_sha256"], cur["fixed_sha256"], cfg)
    if diffs or bad:
        raise PlanRecordError(f"protection plan record mismatch in {diffs + bad}; refusing to run. A change to a module or "
                          "setting it froze is logged in the change log and listed under fixed_changes as "
                          "'protection:<module or config key>'.")
