#!/usr/bin/env bash
# Compare row counts in the loaded `imdb` database with the counts commonly
# reported for the JOB IMDB snapshot.
set -euo pipefail

CONTAINER=${CONTAINER:-lqo-postgres}

EXPECTED="aka_name 901343
aka_title 361472
cast_info 36244344
char_name 3140339
comp_cast_type 4
company_name 234997
company_type 4
complete_cast 135086
info_type 113
keyword 134170
kind_type 7
link_type 18
movie_companies 2609129
movie_info 14835720
movie_info_idx 1380035
movie_keyword 4523930
movie_link 29997
name 4167491
person_info 2963664
role_type 12
title 2528312"

fail=0
while read -r t want; do
    got=$(docker exec "$CONTAINER" psql -U postgres -d imdb -X -At -c "SELECT count(*) FROM $t")
    if [ "$got" = "$want" ]; then
        printf "ok       %-16s %10s\n" "$t" "$got"
    else
        printf "MISMATCH %-16s %10s (expected %s)\n" "$t" "$got" "$want"; fail=1
    fi
done <<<"$EXPECTED"
exit $fail
