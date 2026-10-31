"""Check that the loaded STATS database reproduces STATS-CEB's published true counts.

Each workload line is `true_count||query`. Runs every `--stride`-th query with a
per-query timeout and reports matches, mismatches and timeouts.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKLOAD = ROOT / "data/cardest-bench/workloads/stats_CEB/stats_CEB.sql"


def run_count(container, sql, timeout_s):
    cmd = ["docker", "exec", "-i", container, "psql", "-U", "postgres", "-d", "stats",
           "-X", "-At", "-v", "ON_ERROR_STOP=1"]
    script = f"SET statement_timeout = '{timeout_s}s';\n{sql}\n"
    out = subprocess.run(cmd, input=script, capture_output=True, text=True)
    if out.returncode != 0:
        if "statement timeout" in out.stderr:
            return None
        raise RuntimeError(out.stderr.strip())
    return int(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default="lqo-postgres")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()

    with open(WORKLOAD) as f:
        lines = [l.strip() for l in f if l.strip()]

    ok = bad = timed_out = 0
    for i in range(0, len(lines), args.stride):
        expected, sql = lines[i].split("||", 1)
        got = run_count(args.container, sql, args.timeout)
        if got is None:
            timed_out += 1
            print(f"q{i + 1:03d} timeout  expected={expected}")
        elif got == int(expected):
            ok += 1
            print(f"q{i + 1:03d} ok       {got}")
        else:
            bad += 1
            print(f"q{i + 1:03d} MISMATCH expected={expected} got={got}")
    print(f"\n{ok} ok, {bad} mismatched, {timed_out} timed out of {len(lines)} queries (stride {args.stride})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
