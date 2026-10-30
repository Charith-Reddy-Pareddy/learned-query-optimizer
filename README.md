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

- PostgreSQL 13.1 built with `-O2` and no assertions, so measured runtimes reflect a normal server.
- The STATS-CEB cardinality-injection patch from the
  [End-to-End CardEst Benchmark](https://github.com/Nathaniel-Han/End-to-End-CardEst-Benchmark)
  (Han et al., VLDB 2022), in `docker/patches/0001-*`.
- A small follow-up patch (`docker/patches/0002-*`) that turns a missing or short
  estimate file into a query error instead of a backend crash.
- [pg_hint_plan](https://github.com/ossc-db/pg_hint_plan) `REL13_1_3_9`, preloaded.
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

Reset `query_no` and `join_est_no` before each query.
