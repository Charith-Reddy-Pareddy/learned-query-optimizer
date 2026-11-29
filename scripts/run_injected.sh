#!/usr/bin/env bash
# Run the workloads with injected estimates: true counts and Postgres's own on every
# query, and each model on each split's test queries (the queries it never trained on).
# Writes <workload>_<source>[_<split>].parquet + logs + meta to results/injected/<timestamp>/.
# OUT=<that folder> resumes it: runs whose log says they finished are skipped.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"
WARMUPS=${WARMUPS:-3}
RUNS=${RUNS:-3}
TIMEOUT=${TIMEOUT:-300}
WORKLOADS=${WORKLOADS:-"stats_ceb job"}
MODELS=${MODELS:-"lightgbm xgboost mscn"}
SPLITS=${SPLITS:-"random by_template by_joins"}
OUT=${OUT:-"$ROOT/results/injected/$(date +%Y%m%d-%H%M)"}
mkdir -p "$OUT"
{
    echo "$(date '+%F %H:%M') commit $(git -C "$ROOT" rev-parse --short HEAD)"
    echo "warmups $WARMUPS runs $RUNS timeout ${TIMEOUT}s"
    docker exec lqo-postgres psql -U postgres -XAt -c "SELECT version()"
} >> "$OUT/meta.txt"

run() {  # name, then run_queries.py arguments
    local name=$1; shift
    if grep -q "^wrote" "$OUT/$name.log" 2>/dev/null; then return; fi
    "$PY" "$ROOT/scripts/run_queries.py" "$@" --warmups "$WARMUPS" --runs "$RUNS" \
        --timeout "$TIMEOUT" --out "$OUT/$name.parquet" 2>&1 | tee "$OUT/$name.log"
}

for w in $WORKLOADS; do
    for src in true postgres; do run "${w}_$src" "$w" --est "$src"; done
    for m in $MODELS; do
        for s in $SPLITS; do run "${w}_${m}_$s" "$w" --est "$m" --split "$s"; done
    done
done
