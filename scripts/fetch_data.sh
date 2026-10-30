#!/usr/bin/env bash
# Download the STATS and IMDB datasets and their workloads into data/.
# Safe to rerun: finished steps are skipped and the IMDB download resumes.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA="$ROOT/data"
mkdir -p "$DATA"

CEB_REPO=https://github.com/Nathaniel-Han/End-to-End-CardEst-Benchmark.git
CEB_COMMIT=670cb8d4bf4cbfa32f94fdf17f33973d3fd67d1b
JOB_REPO=https://github.com/gregrahn/join-order-benchmark.git
JOB_COMMIT=a39603662e023e449cb2121997a5034df9e02ebf
IMDB_URL=https://event.cwi.nl/da/job/imdb.tgz
IMDB_BYTES=1263193115

# Sparse, blob-filtered checkout of only the paths we need.
fetch_repo() {
    local url=$1 commit=$2 dir=$3; shift 3
    if [ -f "$dir/.fetched" ]; then echo "skip $(basename "$dir")"; return; fi
    rm -rf "$dir"
    git clone -q --filter=blob:none --no-checkout "$url" "$dir"
    git -C "$dir" sparse-checkout set --no-cone "$@"
    git -C "$dir" checkout -q "$commit"
    touch "$dir/.fetched"
    echo "fetched $(basename "$dir") @ ${commit:0:8}"
}

fetch_repo "$CEB_REPO" "$CEB_COMMIT" "$DATA/cardest-bench" \
    /datasets/stats_simplified/ /workloads/ /scripts/sql/
fetch_repo "$JOB_REPO" "$JOB_COMMIT" "$DATA/job" \
    '/*.sql' '/README*'

mkdir -p "$DATA/imdb"
if [ ! -f "$DATA/imdb/.extracted" ]; then
    curl -fL --retry 5 --retry-all-errors -C - -o "$DATA/imdb.tgz" "$IMDB_URL"
    size=$(stat -f %z "$DATA/imdb.tgz" 2>/dev/null || stat -c %s "$DATA/imdb.tgz")
    [ "$size" -eq "$IMDB_BYTES" ] || { echo "imdb.tgz is $size bytes, expected $IMDB_BYTES" >&2; exit 1; }
    tar xzf "$DATA/imdb.tgz" -C "$DATA/imdb"
    touch "$DATA/imdb/.extracted"
    rm -f "$DATA/imdb.tgz"
    echo "extracted imdb"
else
    echo "skip imdb"
fi
