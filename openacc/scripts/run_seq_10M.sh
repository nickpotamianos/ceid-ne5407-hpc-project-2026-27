#!/usr/bin/env bash
# X2: sequential times per iteration at n = 10^7, for the speedups. Three
# iterations and one run per k (README Section 17). Usage, from openacc/:
#   source env.sh && make && bash scripts/run_seq_10M.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/blobs_10M.kmf
OUT=${OUT:-results/seq_10M.jsonl}
CORE=${CORE:-2}

mkdir -p data
[ -e "$DATA" ] || ./bin/gen_blobs -n 10000000 -d 28 -k 64 -s 1 -o "$DATA"
[ ! -e "$OUT" ] || { echo "$OUT exists; move it away first" >&2; exit 1; }
for k in 8 64 256; do
    taskset -c "$CORE" ./bin/kmeans_seq -i "$DATA" -k "$k" -n 3 | tee -a "$OUT"
done
