#!/usr/bin/env bash
# Create the `imdb` database for the Join Order Benchmark from the CWI CSV dump,
# using the JOB schema and foreign-key indexes. Drops any existing copy.
set -euo pipefail

CONTAINER=${CONTAINER:-lqo-postgres}
CSV_DIR=${CSV_DIR:-/data/imdb}
psql_c() { docker exec -i "$CONTAINER" psql -U postgres -v ON_ERROR_STOP=1 -X -q "$@"; }

TABLES="aka_name aka_title cast_info char_name comp_cast_type company_name company_type
complete_cast info_type keyword kind_type link_type movie_companies movie_info
movie_info_idx movie_keyword movie_link name person_info role_type title"

for t in $TABLES; do
    docker exec "$CONTAINER" test -f "$CSV_DIR/$t.csv" || { echo "missing $CSV_DIR/$t.csv" >&2; exit 1; }
done

psql_c -d postgres -c "DROP DATABASE IF EXISTS imdb" -c "CREATE DATABASE imdb"
psql_c -d imdb -f /data/job/schema.sql

for t in $TABLES; do
    start=$(date +%s)
    psql_c -d imdb -c "COPY $t FROM '$CSV_DIR/$t.csv' WITH (FORMAT csv, ESCAPE '\\')"
    echo "loaded $t in $(( $(date +%s) - start ))s"
done

psql_c -d imdb <<'SQL'
SET maintenance_work_mem = '2GB';
\i /data/job/fkindexes.sql
ANALYZE;
SQL
echo "indexes built and analyzed"
