"""Check cpp/subplans against the sub-plans the planner asked for, and time both.

Every relation set in results/subplans/<workload>.parquet (from the planner's log) must
come out of the C++ enumerator with the same COUNT query text. Sets the C++ side finds
that the planner never asked for are counted too. Timing: C++ parses, enumerates and
writes SQL for every connected set; Python parses and writes SQL for the same sets.

  make -C cpp && python scripts/check_cpp_subplans.py stats_ceb
"""
import argparse
import subprocess
import time

import pandas as pd

from run_queries import ROOT, WORKLOADS
from subplans import parse, subplan_sql


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    args = ap.parse_args()

    queries = {q: s for q, s, _ in WORKLOADS[args.workload][1]()}
    t = time.perf_counter()
    out = subprocess.run([ROOT / "cpp/subplans"], input="".join(f"{q}\t{s}\0" for q, s in queries.items()).encode(),
                         capture_output=True, check=True).stdout.decode()
    cpp_s = time.perf_counter() - t
    cpp = {(q, r): s for q, r, s in (rec.split("\t", 2) for rec in out.split("\0") if rec)}

    t = time.perf_counter()
    for q, sql in queries.items():
        parsed = parse(sql)
        for (qq, r) in cpp:
            if qq == q:
                subplan_sql(parsed, r.split())
    py_s = time.perf_counter() - t

    asked = pd.read_parquet(ROOT / "results/subplans" / f"{args.workload}.parquet")
    keys = list(zip(asked["qid"], asked["rels"]))
    missing = sum(k not in cpp for k in keys)
    differ = sum(k in cpp and cpp[k] != s for k, s in zip(keys, asked["sql"]))
    extra = len(cpp) - len(set(keys) & cpp.keys())
    print(f"{args.workload}: planner asked {len(keys)}, C++ found {len(cpp)}; "
          f"missing {missing}, different SQL {differ}, never asked {extra}")
    print(f"C++ {cpp_s:.3f} s, Python {py_s:.3f} s for the same sets ({py_s / cpp_s:.1f}x)")


if __name__ == "__main__":
    main()
