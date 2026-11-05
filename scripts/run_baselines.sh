#!/usr/bin/env bash
# Vanilla Postgres baseline on JOB and STATS-CEB (no injected estimates).
# Writes parquet + log + server settings to results/vanilla/<timestamp>/.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"
WARMUPS=${WARMUPS:-3}
RUNS=${RUNS:-3}
TIMEOUT=${TIMEOUT:-300}
OUT="$ROOT/results/vanilla/$(date +%Y%m%d-%H%M)"
mkdir -p "$OUT"

# Record what the numbers were measured against.
{
    echo "commit $(git -C "$ROOT" rev-parse --short HEAD)"
    echo "warmups $WARMUPS runs $RUNS timeout ${TIMEOUT}s"
    docker exec lqo-postgres psql -U postgres -XAt -c "SELECT version()" \
        -c "SELECT name || ' = ' || setting FROM pg_settings WHERE name IN
            ('shared_buffers','work_mem','effective_cache_size','geqo','jit',
             'max_parallel_workers_per_gather','shared_preload_libraries')"
} > "$OUT/meta.txt"

for w in job stats_ceb; do
    "$PY" "$ROOT/scripts/run_queries.py" "$w" --warmups "$WARMUPS" --runs "$RUNS" \
        --timeout "$TIMEOUT" --out "$OUT/$w.parquet" 2>&1 | tee "$OUT/$w.log"
done
