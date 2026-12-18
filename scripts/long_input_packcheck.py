"""Compare the Selective Context outputs of the array way and the packed way on the trial items (slurm/long_input_job.sbatch packcheck).

Usage: python scripts/long_input_packcheck.py <array SC dir> <packed SC dir> <P> <rate>

For each shard t < P, shard_<rate>_<t:03d>.jsonl must exist in both folders and hold the same lines in the same order, byte for byte,
after the "seconds" field is taken out of each line. Exit 1 otherwise.
"""
import json
import sys
from pathlib import Path


def strip_seconds(line: str) -> str:
    row = json.loads(line)
    if "seconds" not in row:
        raise ValueError("a row has no seconds field")
    del row["seconds"]
    return json.dumps(row, ensure_ascii=False)   # the writer's own format (scripts/long_input.py step_compress)


def compare(a: Path, b: Path, n: int, rate: str) -> list[str]:
    problems, rows = [], 0
    for t in range(n):
        fa, fb = a / f"shard_{rate}_{t:03d}.jsonl", b / f"shard_{rate}_{t:03d}.jsonl"
        for f in (fa, fb):
            if not f.exists():
                problems.append(f"{f} missing")
        if problems:
            continue
        la, lb = fa.read_text(encoding="utf-8").splitlines(), fb.read_text(encoding="utf-8").splitlines()
        if len(la) != len(lb):
            problems.append(f"shard {t}: {len(la)} rows (array) vs {len(lb)} rows (packed)")
            continue
        for i, (x, y) in enumerate(zip(la, lb)):
            if json.dumps(json.loads(x), ensure_ascii=False) != x or json.dumps(json.loads(y), ensure_ascii=False) != y:
                problems.append(f"shard {t} row {i}: not in the writer's format")
            elif strip_seconds(x) != strip_seconds(y):
                problems.append(f"shard {t} row {i}: differs ({json.loads(x).get('job_id')})")
        rows += len(la)
    if not problems and rows == 0:
        problems.append("no rows compared")
    return problems if problems else [f"OK {rows}"]


def main() -> int:
    a, b, n, rate = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    out = compare(a, b, n, rate)
    if out[0].startswith("OK "):
        print(f"[packcheck] identical: {n} shards, {out[0][3:]} rows, byte for byte apart from the seconds field")
        return 0
    print(f"[packcheck] FAILED: {len(out)} problems, e.g. " + "; ".join(out[:5]))
    return 1


if __name__ == "__main__":
    sys.exit(main())
