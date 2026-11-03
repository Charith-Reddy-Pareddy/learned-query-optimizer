#!/usr/bin/env bash
# Initialize the cluster on first start, then run the server.
# Any other command (psql, pg_config, ...) runs as given.
set -euo pipefail

if [ "$1" = postgres ] && [ ! -s "$PGDATA/PG_VERSION" ]; then
    pwfile=$(mktemp)
    echo "${POSTGRES_PASSWORD:-postgres}" > "$pwfile"
    initdb -D "$PGDATA" --username=postgres --pwfile="$pwfile" --auth-local=trust --auth-host=md5
    rm -f "$pwfile"

    echo "host all all all md5" >> "$PGDATA/pg_hba.conf"
    cat >> "$PGDATA/postgresql.conf" <<EOF

# Experiment settings: deterministic, single-threaded plans.
listen_addresses = '*'
shared_buffers = ${PG_SHARED_BUFFERS:-4GB}
work_mem = ${PG_WORK_MEM:-64MB}
effective_cache_size = ${PG_EFFECTIVE_CACHE_SIZE:-8GB}
max_wal_size = 8GB
geqo = off
max_parallel_workers = 0
max_parallel_workers_per_gather = 0
jit = off
shared_preload_libraries = 'pg_hint_plan'
EOF
fi

if [ "$1" = postgres ]; then
    set -- "$@" -D "$PGDATA"
fi
exec "$@"
