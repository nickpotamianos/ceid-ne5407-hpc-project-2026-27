#!/usr/bin/env python3
"""Table of medians from the JSON lines of the Part B programs.

    python3 scripts/summarize.py results/b1_seq.jsonl
    python3 scripts/summarize.py results/b2.jsonl --seq results/seq_10M.jsonl

One row per (impl, n, k). Times are per iteration; the median is taken over the
runs. "spread" is (max - min) / median of the time per iteration. The FLOP rate
counts 3 n k d operations for the assignment step. "transfer" is the explicit
transfers the program times; B2 has none, its copies are inside the assignment.
Standard library only.
"""

import argparse
import json
from collections import defaultdict
from statistics import median


def load(path):
    groups = defaultdict(list)
    with open(path, encoding = "utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                groups[r["impl"], r["n"], r["k"]].append(r)
    return groups


def main():
    ap = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    ap.add_argument("results", help = "JSON lines file of the runs to summarize")
    ap.add_argument("--seq", help = "sequential runs with the same n and k, for the speedup")
    a = ap.parse_args()

    seq = {(n, k): median(r["t_per_iter"] for r in runs)
           for (_, n, k), runs in load(a.seq).items()} if a.seq else {}

    print("| impl | n | k | runs | time/iter (s) | spread | assignment (s) | update (ms) | transfer (ms) "
          "| assignment share | assignment GFLOP/s | speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (impl, n, k), runs in sorted(load(a.results).items()):
        total = [r["t_per_iter"] for r in runs]
        t = median(total)
        assign = median(r["t_assign"] / r["iters"] for r in runs)
        update = median(r["t_update"] / r["iters"] for r in runs)
        transfer = median(r["t_transfer"] / r["iters"] for r in runs)
        share = median(r["t_assign"] / r["t_total"] for r in runs)
        rate = 3 * n * k * runs[0]["d"] / assign / 1e9
        speedup = f"{seq[n, k] / t:.1f}x" if (n, k) in seq else "-"
        print(f"| {impl} | {n} | {k} | {len(runs)} | {t:.4f} | {(max(total) - min(total)) / t:.1%} "
              f"| {assign:.4f} | {update * 1e3:.1f} | {transfer * 1e3:.1f} | {share:.1%} | {rate:.1f} | {speedup} |")


if __name__ == "__main__":
    main()
