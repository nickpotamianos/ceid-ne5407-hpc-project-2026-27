#!/usr/bin/env bash
# B1: sequential baseline, n = 10^6, k = 8, 64, 256, three repetitions each.
# Runs one at a time on one fixed core. Usage, from openacc/:
#   source env.sh && make && bash scripts/run_b1.sh
# k = 256 uses 5 iterations: compare times per iteration, not totals or inertia.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/blobs_1M.kmf
OUT=${OUT:-results/b1_seq.jsonl}
CORE=${CORE:-2}

mkdir -p data
[ -e "$DATA" ] || ./bin/gen_blobs -n 1000000 -d 28 -k 64 -s 1 -o "$DATA"
[ ! -e "$OUT" ] || { echo "$OUT exists; move it away first" >&2; exit 1; }

for rep in 1 2 3; do
    for run in "8 20" "64 20" "256 5"; do
        read -r k iters <<< "$run"
        taskset -c "$CORE" ./bin/kmeans_seq -i "$DATA" -k "$k" -n "$iters" | tee -a "$OUT"
    done
done
