#!/usr/bin/env bash
# X1 check and X2 measurements of the current kmeans_acc.c, for one step.
# Usage, from openacc/:  source env.sh && make && bash scripts/run_step.sh b2
#   results/<step>_check.txt          comparison with kmeans_seq, n = 10^6, k = 64
#   results/<step>.jsonl              n = 10^7, k = 8, 64, 256, 20 iterations, 3 runs
#   results/<step>_acctime_k<k>.txt   kernel and transfer times (5 iterations)
#   results/<step>_transfers.txt      every copy with its size (k = 64, 2 iterations)
# The profiled runs are separate, so that profiling does not affect the timings.
set -euo pipefail
STEP=${1:?usage: run_step.sh <step>}
cd "$(dirname "$0")/.."
BIN=./bin/kmeans_acc_gpu
CORE=${CORE:-2}
OUT=results/$STEP.jsonl
[ ! -e "$OUT" ] || { echo "$OUT exists; move it away first" >&2; exit 1; }

mkdir -p data
[ -e data/blobs_1M.kmf ]  || ./bin/gen_blobs -n 1000000  -d 28 -k 64 -s 1 -o data/blobs_1M.kmf
[ -e data/blobs_10M.kmf ] || ./bin/gen_blobs -n 10000000 -d 28 -k 64 -s 1 -o data/blobs_10M.kmf

{
    ./bin/kmeans_seq -i data/blobs_1M.kmf -k 64 -n 20 -o results/seq_1M
    "$BIN" -i data/blobs_1M.kmf -k 64 -n 20 -o "results/${STEP}_1M"
    python3 tools/compare.py results/seq_1M "results/${STEP}_1M" --d 28
} | tee "results/${STEP}_check.txt"

for rep in 1 2 3; do
    for k in 8 64 256; do
        taskset -c "$CORE" "$BIN" -i data/blobs_10M.kmf -k "$k" -n 20 | tee -a "$OUT"
    done
done

for k in 8 64 256; do
    NVCOMPILER_ACC_TIME=1 taskset -c "$CORE" "$BIN" -i data/blobs_10M.kmf -k "$k" -n 5 \
        > "results/${STEP}_acctime_k$k.txt" 2>&1
done

NVCOMPILER_ACC_NOTIFY=2 "$BIN" -i data/blobs_10M.kmf -k 64 -n 2 2>&1 \
    | sed 's/file=[^ ]*\///' > "results/${STEP}_transfers.txt"
