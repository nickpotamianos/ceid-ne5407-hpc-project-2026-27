"""T1: turn HIGGS.csv.gz into shuffled float32 binary splits.

    python prepare_data.py --csv data/raw/HIGGS.csv.gz --out data

The CSV is parsed once. In that single pass every training row goes to a
random bucket file, the validation and test rows are written directly, and the
normalization statistics are accumulated. A second pass over the buckets, not
over the CSV, loads one bucket at a time, permutes it in memory and appends it
to train.f32. An independent uniform bucket per row followed by a uniform
permutation inside each bucket gives a uniform permutation of all rows.

Memory is bounded by one CSV chunk plus one bucket and does not grow with the
number of rows as long as --buckets grows with it.

Output (format of hpo/data.py): train.f32, val.f32, test.f32 and meta.json,
which also holds the running times and the peak memory.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import resource
import shutil
import time

import numpy as np
import pandas as pd

from hpo.data import N_COLS, SplitInfo, iter_chunks

ROW_BYTES = N_COLS * 4


class HashingReader(io.RawIOBase):
    """Raw file that hashes the bytes it delivers, to avoid an extra pass."""

    def __init__(self, path):
        self._f = open(path, "rb", buffering = 0)
        self.sha = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buf):
        n = self._f.readinto(buf)
        self.sha.update(memoryview(buf)[:n])
        return n

    def drain(self):
        while self.read(1 << 20):
            pass

    def close(self):
        self._f.close()
        super().close()


class RunningStats:
    """Mean and standard deviation per column, merged chunk by chunk."""

    def __init__(self, n_features):
        self.n = 0
        self.mean = np.zeros(n_features)
        self.m2 = np.zeros(n_features)

    def update(self, x):
        x = x.astype(np.float64)
        n, mean = len(x), x.mean(axis = 0)
        delta = mean - self.mean
        total = self.n + n
        self.m2 += ((x - mean) ** 2).sum(axis = 0) + delta**2 * self.n * n / total
        self.mean += delta * n / total
        self.n = total

    def std(self):
        s = np.sqrt(self.m2 / self.n)
        return np.where(s > 0, s, 1.0)          # a constant column stays finite


def split_csv(csv, out, bucket_dir, rows, n_buckets, chunk_rows, rng, t):
    """First pass: parse, split, distribute to buckets, accumulate statistics."""
    stats = RunningStats(N_COLS - 1)
    ends = np.cumsum([rows["train"], rows["val"], rows["test"]])
    raw = HashingReader(csv)
    buffered = io.BufferedReader(raw, 1 << 20)
    text = gzip.open(buffered) if csv.endswith(".gz") else buffered
    buckets = [open(os.path.join(bucket_dir, f"{b:04d}"), "wb") for b in range(n_buckets)]
    seen = 0
    with open(os.path.join(out, "val.f32.tmp"), "wb") as f_val, \
         open(os.path.join(out, "test.f32.tmp"), "wb") as f_test:
        reader = pd.read_csv(text, header = None, dtype = np.float32,
                             chunksize = chunk_rows, nrows = int(ends[-1]))
        while True:
            t0 = time.perf_counter()
            frame = next(reader, None)
            t["parse"] += time.perf_counter() - t0
            if frame is None:
                break
            a = frame.to_numpy(dtype = np.float32)
            if a.shape[1] != N_COLS:
                raise ValueError(f"expected {N_COLS} columns, found {a.shape[1]}")
            if not np.isfinite(a).all():
                raise ValueError(f"missing or infinite value in rows {seen}..{seen + len(a)}")
            cut = np.clip(ends - seen, 0, len(a))
            train = a[:cut[0]]
            if len(train):
                t0 = time.perf_counter()
                stats.update(train[:, 1:])
                t["stats"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                b = rng.integers(n_buckets, size = len(train))
                order = np.argsort(b, kind = "stable")
                grouped, starts = train[order], np.searchsorted(b[order], np.arange(n_buckets + 1))
                for i in range(n_buckets):
                    grouped[starts[i]:starts[i + 1]].tofile(buckets[i])
                t["distribute"] += time.perf_counter() - t0
            a[cut[0]:cut[1]].tofile(f_val)
            a[cut[1]:cut[2]].tofile(f_test)
            seen += len(a)
    for f in buckets:
        f.close()
    if seen != ends[-1]:
        raise ValueError(f"{csv} has {seen} rows, {ends[-1]} are needed")
    raw.drain()                                 # hash the bytes the parser left
    sha = raw.sha.hexdigest()
    raw.close()
    return stats, sha


def shuffle_buckets(out, bucket_dir, n_buckets, rng):
    """Second pass: permute each bucket in memory and append it to train.f32."""
    with open(os.path.join(out, "train.f32.tmp"), "wb") as f:
        for b in range(n_buckets):
            path = os.path.join(bucket_dir, f"{b:04d}")
            a = np.fromfile(path, dtype = np.float32).reshape(-1, N_COLS)
            a[rng.permutation(len(a))].tofile(f)
            os.remove(path)
        f.flush()
        os.fsync(f.fileno())


def sequential_pass(split, chunk_rows, cold):
    """Seconds for one pass over a split; cold drops it from the page cache."""
    if cold:
        with open(split.path, "rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    t0 = time.perf_counter()
    for _ in iter_chunks(split, split.rows, chunk_rows):
        pass
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    ap.add_argument("--csv", default = "data/raw/HIGGS.csv.gz")
    ap.add_argument("--out", default = "data")
    ap.add_argument("--n-train", type = int, default = 10_000_000)
    ap.add_argument("--n-val", type = int, default = 500_000)
    ap.add_argument("--n-test", type = int, default = 500_000)
    ap.add_argument("--seed", type = int, default = 0, help = "seed of the shuffle")
    ap.add_argument("--buckets", type = int, default = 64)
    ap.add_argument("--chunk-rows", type = int, default = 100_000)
    a = ap.parse_args()

    rows = {"train": a.n_train, "val": a.n_val, "test": a.n_test}
    os.makedirs(a.out, exist_ok = True)
    bucket_dir = os.path.join(a.out, "buckets.tmp")
    shutil.rmtree(bucket_dir, ignore_errors = True)
    os.makedirs(bucket_dir)
    # Independent streams for the two random steps, both derived from one seed.
    rng_bucket, rng_perm = (np.random.default_rng(s) for s in np.random.SeedSequence(a.seed).spawn(2))

    t = {"parse": 0.0, "stats": 0.0, "distribute": 0.0}
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        stats, sha = split_csv(a.csv, a.out, bucket_dir, rows, a.buckets, a.chunk_rows, rng_bucket, t)
        t1 = time.perf_counter()
        shuffle_buckets(a.out, bucket_dir, a.buckets, rng_perm)
    finally:
        shutil.rmtree(bucket_dir, ignore_errors = True)
    t["first_pass"] = t1 - t0
    t["second_pass"] = time.perf_counter() - t1
    t["total"] = time.perf_counter() - t0
    t["cpu"] = time.process_time() - c0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    for name, n in rows.items():
        tmp = os.path.join(a.out, f"{name}.f32.tmp")
        if os.path.getsize(tmp) != n * ROW_BYTES:
            raise RuntimeError(f"{tmp} has the wrong size")
        os.replace(tmp, os.path.join(a.out, f"{name}.f32"))

    train = SplitInfo(os.path.join(a.out, "train.f32"), rows["train"])
    t["sequential_read_cold"] = sequential_pass(train, a.chunk_rows, cold = True)
    t["sequential_read_warm"] = sequential_pass(train, a.chunk_rows, cold = False)

    meta = {"n_cols": N_COLS, "rows": rows, "mean": stats.mean.tolist(), "std": stats.std().tolist(),
            "seed": a.seed, "buckets": a.buckets, "chunk_rows": a.chunk_rows, "source_sha256": sha,
            "seconds": {k: round(v, 3) for k, v in t.items()}, "peak_memory_mb": round(peak_mb, 1)}
    tmp = os.path.join(a.out, "meta.json.tmp")
    with open(tmp, "w", encoding = "utf-8") as f:
        json.dump(meta, f, indent = 1)
    os.replace(tmp, os.path.join(a.out, "meta.json"))
    print(json.dumps({k: meta[k] for k in ("rows", "seconds", "peak_memory_mb", "source_sha256")}, indent = 1))


if __name__ == "__main__":
    main()
