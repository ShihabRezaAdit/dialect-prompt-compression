"""Guards for the long-input rendering shards (resource tooling; not part of the fixed study code).

  trim <shard file>
      Run before a render process resumes its shard. A process killed while writing (for example by the
      out-of-memory killer) can leave a half-written last line, which the resume would fail to read. The last line
      must be complete JSON, end with a newline and hold the fields every rendering row has; if it does not, only that
      last line is removed and the removal is printed. A bad line anywhere else stops with an error and the file is
      left unchanged.
  check <render dir> <n shards>
      Run before render-collect. Every text in <render dir>/jobs.jsonl must appear exactly once across
      shards/shard_000.jsonl ... shard_<n-1>.jsonl. Prints the missing, duplicate and unknown counts and stops unless
      all are zero (also on unreadable lines and on shard files outside the n-shard split).

Neither command changes a rendering; trim only shortens a shard file by its last, incomplete line.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

REQUIRED = ("job_id", "kind", "pos", "k", "dialect", "ok")


def good(line: bytes) -> bool:
    try:
        r = json.loads(line.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(r, dict) and all(k in r for k in REQUIRED)


def trim(path) -> str:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return f"[renderguard] {p.name}: no rows yet"
    data = p.read_bytes()
    if data.endswith(b"\n"):
        lines = data[:-1].split(b"\n")
        keep, last = lines[:-1], lines[-1]
        if good(last):
            bad = [i for i, l in enumerate(keep, 1) if not good(l)]
            if bad:
                raise SystemExit(f"[renderguard] {p}: line(s) {bad[:5]} are not complete rendering rows; file left unchanged")
            return f"[renderguard] {p.name}: {len(lines)} complete rows, last line complete"
        reason = "last line is not a complete rendering row"
    else:
        cut = data.rfind(b"\n")
        keep = data[:cut].split(b"\n") if cut >= 0 else []
        reason = "last line has no newline (half-written)"
    bad = [i for i, l in enumerate(keep, 1) if not good(l)]
    if bad:
        raise SystemExit(f"[renderguard] {p}: line(s) {bad[:5]} are not complete rendering rows; file left unchanged")
    new_len = sum(len(l) + 1 for l in keep)
    os.truncate(p, new_len)
    return f"[renderguard] {p.name}: removed the last line ({reason}; {len(data) - new_len} bytes); {len(keep)} complete rows kept"


def check(render_dir, n: int) -> str:
    d = Path(render_dir)
    jobs = [json.loads(l)["job_id"] for l in (d / "jobs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    expected = {f"shard_{t:03d}.jsonl" for t in range(n)}
    present = {f.name for f in (d / "shards").glob("shard_*.jsonl")}
    extra = sorted(present - expected)
    seen, unreadable = Counter(), 0
    for name in sorted(expected & present):
        for line in (d / "shards" / name).read_bytes().split(b"\n"):
            if not line.strip():
                continue
            if not good(line):
                unreadable += 1
                continue
            seen[json.loads(line)["job_id"]] += 1
    jobset = set(jobs)
    missing = sum(1 for j in jobset if seen[j] == 0)
    dup = sum(1 for j, c in seen.items() if j in jobset and c > 1)
    unknown = sum(1 for j in seen if j not in jobset)
    msg = (f"[renderguard] {len(jobs)} texts, {n} shard files expected ({len(expected - present)} absent, {len(extra)} extra); "
           f"present exactly once {sum(1 for j in jobset if seen[j] == 1)}, missing {missing}, duplicate {dup}, "
           f"unknown {unknown}, unreadable lines {unreadable}")
    if len(jobset) != len(jobs) or missing or dup or unknown or unreadable or extra:
        raise SystemExit(msg + "; collect stopped (re-run the missing shards; they resume)")
    return msg


def main(argv) -> int:
    if len(argv) == 2 and argv[0] == "trim":
        print(trim(argv[1]))
    elif len(argv) == 3 and argv[0] == "check":
        print(check(argv[1], int(argv[2])))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
