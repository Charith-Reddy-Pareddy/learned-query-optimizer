#!/usr/bin/env bash
# Sanity check that the patched planner reads injected cardinalities and that
# pg_hint_plan is active. Uses a throwaway database; safe to rerun.
set -euo pipefail

CONTAINER=${CONTAINER:-lqo-postgres}
DB=inject_check
psql_c() { docker exec -i "$CONTAINER" psql -U postgres -v ON_ERROR_STOP=1 -X -q "$@"; }

psql_c -d postgres -c "DROP DATABASE IF EXISTS $DB" -c "CREATE DATABASE $DB"
psql_c -d $DB <<'SQL'
CREATE TABLE a (id int PRIMARY KEY, x int);
CREATE TABLE b (id int, a_id int);
INSERT INTO a SELECT g, g % 100 FROM generate_series(1, 100000) g;
INSERT INTO b SELECT g, g % 100000 + 1 FROM generate_series(1, 200000) g;
ANALYZE;
SQL

# One estimate per line, consumed in the order the planner asks for them.
# Base relations come in range-table order (a, then b); every join estimate is 777.
docker exec "$CONTAINER" sh -c 'printf "111\n222\n" > /estimates/_check_single.txt'
docker exec "$CONTAINER" sh -c 'for i in $(seq 1 20); do echo 777; done > /estimates/_check_join.txt'

Q="SELECT * FROM a JOIN b ON b.a_id = a.id WHERE a.x < 10"
fail=0

default_plan=$(psql_c -d $DB -At -c "EXPLAIN $Q")
injected_plan=$(psql_c -d $DB -At <<SQL
SET ml_cardest_enabled = true;
SET ml_joinest_enabled = true;
SET query_no = 0;
SET join_est_no = 0;
SET ml_cardest_fname = '/estimates/_check_single.txt';
SET ml_joinest_fname = '/estimates/_check_join.txt';
EXPLAIN $Q;
SQL
)
echo "--- default plan";  echo "$default_plan"
echo "--- injected plan"; echo "$injected_plan"

check() { if grep -q "$3" <<<"$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
# The join's top node carries the join estimate; b stays an outer scan.
check "join uses injected 777 rows"      "$(head -1 <<<"$injected_plan")" "rows=777 "
check "scan on b uses injected 222 rows" "$injected_plan" "on b .*rows=222 "

# a can become a parameterized inner scan above (rows per loop), so check it alone.
single_plan=$(psql_c -d $DB -At <<'SQL'
SET ml_cardest_enabled = true;
SET query_no = 0;
SET ml_cardest_fname = '/estimates/_check_single.txt';
EXPLAIN SELECT * FROM a WHERE x < 10;
SQL
)
check "scan on a uses injected 111 rows" "$single_plan" "on a .*rows=111 "
check "plan changed from the default"    "$( [ "$default_plan" != "$injected_plan" ] && echo changed)" "changed"

# A missing estimate file must raise an error, not crash the backend.
if err=$(psql_c -d $DB -c "SET ml_cardest_enabled = true; SET query_no = 0;
        SET ml_cardest_fname = '/estimates/_does_not_exist.txt'; EXPLAIN $Q" 2>&1); then
    echo "FAIL missing file was not reported"; fail=1
elif grep -q "could not open single-table estimate file" <<<"$err"; then
    echo "ok   missing file raises a clean error"
else
    echo "FAIL unexpected error: $err"; fail=1
fi

# pg_hint_plan: forcing a nested loop should change the join method.
hinted=$(psql_c -d $DB -At -c "/*+ NestLoop(a b) */ EXPLAIN $Q")
if grep -q "Nested Loop" <<<"$hinted"; then echo "ok   pg_hint_plan NestLoop hint applied"; else echo "FAIL pg_hint_plan hint ignored"; fail=1; fi

docker exec "$CONTAINER" rm -f /estimates/_check_single.txt /estimates/_check_join.txt
psql_c -d postgres -c "DROP DATABASE $DB"
exit $fail
