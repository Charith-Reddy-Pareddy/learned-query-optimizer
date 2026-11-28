# Learned Query Optimizer

Learned cardinality estimation with uncertainty-aware plan selection for PostgreSQL.

## Setup

Requires Docker.

```bash
docker compose up -d --build
./scripts/check_injection.sh
```

The server listens on `127.0.0.1:5433` (user `postgres`, password `postgres`).

### What the image contains

- PostgreSQL 16.15 built with `-O2` and no assertions, so measured runtimes reflect a normal server.
- The STATS-CEB cardinality-injection patch from the
  [End-to-End CardEst Benchmark](https://github.com/Nathaniel-Han/End-to-End-CardEst-Benchmark)
  (Han et al., VLDB 2022), ported from 13.1 to 16.15, in `docker/patches/0001-*`.
- A small follow-up patch (`docker/patches/0002-*`) that turns a missing or short
  estimate file into a query error instead of a backend crash.
- `docker/patches/0003-*` raises the per-query limit from 10,000 to 100,000 estimates;
  JOB 29a-c ask for 13,231 join estimates.
- [pg_hint_plan](https://github.com/ossc-db/pg_hint_plan) `REL16_1_6_3`, preloaded.
- GEQO, parallel query and JIT disabled for deterministic plans.

### Injecting estimates

Write one estimate per line to `estimates/` (mounted at `/estimates` in the container),
in the order the planner requests them, then in the session:

```sql
SET ml_cardest_enabled = true;   -- single-table estimates
SET ml_joinest_enabled = true;   -- join estimates
SET query_no = 0;
SET join_est_no = 0;
SET ml_cardest_fname = '/estimates/single.txt';
SET ml_joinest_fname = '/estimates/join.txt';
```

Reset `query_no` and `join_est_no` before each query. `scripts/inject.py` does all of this,
and has the server write the files; files written from the host through the mount were
sometimes read stale.

## Measuring runtimes

`scripts/run_baselines.sh` runs each query after 3 warm-ups and takes the median of 3 timed
runs, with a 300 s timeout. The vanilla reference is `results/vanilla/20261104-1807-warm3`
for JOB and `results/vanilla/20261104-1959-warm3` for STATS-CEB
([plot](results/vanilla/runtime_cdf_warm3.png)). The first baseline, `20261103-1543`, had
1 warm-up and came out far slower with the same plans (typical JOB query 2.5x), so it is
kept for the record and not compared against.

What counts as a real change in a query's runtime:

- Only runs from one session count, with the methods interleaved. Between sessions a
  13-query JOB recheck moved by up to 1.9x with the same plans. That sample is small, so
  there is no cross-session threshold yet.
- The shift has to be above 1.75x on JOB or 1.25x on STATS-CEB, the 95th percentile of
  run-to-run spread (max/min of 3 runs) on queries of at least 100 ms.
- Queries under 100 ms are not judged one at a time. `q013` went from 45 ms to 131 ms in
  the rerun, then back to 38 ms on a recheck.
- JOB `8a` and `17e` need repeats on their own: each swung more than 3x across 8 quiet
  runs (`results/noise/`).

`scripts/compare_runs.py` reports the shift between two runs.
