#!/usr/bin/env bash
# Create the `stats` database from the simplified STATS dataset, using the
# benchmark's own schema, load order and indexes. Drops any existing copy.
set -euo pipefail

CONTAINER=${CONTAINER:-lqo-postgres}
SRC=/data/cardest-bench
psql_c() { docker exec -i "$CONTAINER" psql -U postgres -v ON_ERROR_STOP=1 -X -q "$@"; }

psql_c -d postgres -c "DROP DATABASE IF EXISTS stats" -c "CREATE DATABASE stats"
psql_c -d stats -f $SRC/datasets/stats_simplified/stats.sql

# The upstream load script uses paths relative to the repo root; point them at the mount.
docker exec "$CONTAINER" sed "s#'datasets/#'$SRC/datasets/#" $SRC/scripts/sql/stats_load.sql | psql_c -d stats
psql_c -d stats -f $SRC/scripts/sql/stats_index.sql

psql_c -d stats -At -F ' ' <<'SQL'
SELECT 'users', count(*) FROM users UNION ALL
SELECT 'posts', count(*) FROM posts UNION ALL
SELECT 'postlinks', count(*) FROM postlinks UNION ALL
SELECT 'posthistory', count(*) FROM posthistory UNION ALL
SELECT 'comments', count(*) FROM comments UNION ALL
SELECT 'votes', count(*) FROM votes UNION ALL
SELECT 'badges', count(*) FROM badges UNION ALL
SELECT 'tags', count(*) FROM tags;
SQL
