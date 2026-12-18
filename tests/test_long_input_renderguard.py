"""Tests for scripts/long_input_renderguard.py (shard guards for the long-input rendering) and the shell entry points."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import long_input_renderguard as G  # noqa: E402


def stops(fn, *a):
    try:
        fn(*a)
    except SystemExit:
        return True
    return False


def rrow(i):
    return json.dumps({"job_id": f"paragraph:{i}:0:A", "kind": "passage", "pos": i, "k": 3000000 + i, "dialect": "A", "ok": True,
                       "text": f"text {i}", "method": "whole"}) + "\n"


def test_trim_removes_a_half_written_last_line_only():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "shard_003.jsonl"
        good = rrow(0) + rrow(1)
        f.write_text(good + rrow(2)[:25], encoding="utf-8")
        msg = G.trim(f)
        assert "removed the last line" in msg and f.read_text(encoding="utf-8") == good


def test_trim_removes_a_complete_but_wrong_last_line():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "shard_000.jsonl"
        good = rrow(0)
        f.write_text(good + json.dumps({"job_id": "paragraph:1:0:A"}) + "\n", encoding="utf-8")
        G.trim(f)
        assert f.read_text(encoding="utf-8") == good


def test_trim_leaves_a_good_file_and_an_empty_file_unchanged():
    with tempfile.TemporaryDirectory() as d:
        f, e = Path(d) / "shard_001.jsonl", Path(d) / "shard_002.jsonl"
        f.write_text(rrow(0) + rrow(1), encoding="utf-8")
        e.write_text("", encoding="utf-8")
        before = f.read_bytes()
        assert "last line complete" in G.trim(f) and f.read_bytes() == before
        assert "no rows yet" in G.trim(e) and e.read_bytes() == b""
        assert "no rows yet" in G.trim(Path(d) / "absent.jsonl")


def test_trim_stops_on_an_earlier_bad_line_and_changes_nothing():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "shard_004.jsonl"
        f.write_text(rrow(0) + "{broken\n" + rrow(2)[:10], encoding="utf-8")
        before = f.read_bytes()
        assert stops(G.trim, f) and f.read_bytes() == before


def make_render_dir(d, n_jobs, shards):
    rd = Path(d)
    (rd / "shards").mkdir(parents=True)
    (rd / "jobs.jsonl").write_text("".join(json.dumps({"job_id": f"paragraph:{i}:0:A", "text": "x"}) + "\n" for i in range(n_jobs)),
                                   encoding="utf-8")
    for t, ids in shards.items():
        (rd / "shards" / f"shard_{t:03d}.jsonl").write_text("".join(rrow(i) for i in ids), encoding="utf-8")
    return rd


def test_check_passes_when_every_text_is_present_once():
    with tempfile.TemporaryDirectory() as d:
        rd = make_render_dir(d, 6, {0: [0, 1, 2], 1: [3, 4, 5]})
        assert "missing 0, duplicate 0, unknown 0" in G.check(rd, 2)


def test_check_stops_on_missing_duplicate_unknown_or_extra_shard():
    with tempfile.TemporaryDirectory() as d:
        assert stops(G.check, make_render_dir(Path(d) / "a", 6, {0: [0, 1, 2], 1: [3, 4]}), 2)          # missing 5
        assert stops(G.check, make_render_dir(Path(d) / "b", 6, {0: [0, 1, 2], 1: [2, 3, 4, 5]}), 2)    # duplicate 2
        assert stops(G.check, make_render_dir(Path(d) / "c", 6, {0: [0, 1, 2], 1: [3, 4, 5, 9]}), 2)    # unknown 9
        assert stops(G.check, make_render_dir(Path(d) / "e", 6, {0: [0, 1, 2], 1: [3, 4, 5], 2: []}), 2)  # shard outside the split
        try:
            G.check(make_render_dir(Path(d) / "f", 6, {0: [0, 1, 2], 1: [2, 3]}), 2)
        except SystemExit as e:
            assert "missing 2, duplicate 1, unknown 0" in str(e)


def test_shell_entry_points_parse():
    for f in ("run_main.sh", "slurm/long_input_job.sbatch"):
        r = subprocess.run(["bash", "-n", f], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)
