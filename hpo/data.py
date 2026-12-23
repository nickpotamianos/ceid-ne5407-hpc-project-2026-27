"""Binary splits and chunked readers.

Requirements (README, Section 7.4):
  * prepare_data.py parses the CSV once and writes each split as float32 binary;
  * training rows are shuffled once, uniformly, with a fixed seed, without
    loading all of them;
  * resource r means the first r rows of the shuffled training file, read
    sequentially in chunks, with memory that does not grow with r;
  * no worker holds a private copy of a whole split;
  * normalization statistics come from the training rows only;
  * read time is measured separately from compute time.

On-disk format, written by prepare_data.py:

    data/
      train.f32      rows x 29 float32, row-major, label in column 0, shuffled
      val.f32        500,000 x 29
      test.f32       500,000 x 29
      meta.json      {"n_cols": 29, "rows": {...}, "mean": [...], "std": [...],
                      "seed": ..., "source_sha256": ..., "seconds": {...}, ...}

The training file is read with plain sequential reads, one chunk at a time, so
the memory of a worker is one chunk whatever r is. Workers that read the same
file share it through the page cache of the operating system.
"""

import json
import os
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np

N_COLS = 29          # label + 28 features


@dataclass(frozen = True)
class SplitInfo:
    path: str
    rows: int
    n_cols: int = N_COLS


def load_meta(data_dir: str) -> dict:
    """Read meta.json: row counts and normalization statistics (as arrays)."""
    with open(os.path.join(data_dir, "meta.json"), encoding = "utf-8") as f:
        meta = json.load(f)
    for key in ("mean", "std"):
        meta[key] = np.asarray(meta[key], dtype = np.float64)
    return meta


def split_info(data_dir: str, name: str) -> SplitInfo:
    """Describe the split `name` ("train", "val" or "test") of a data directory."""
    meta = load_meta(data_dir)
    return SplitInfo(os.path.join(data_dir, f"{name}.f32"), meta["rows"][name], meta["n_cols"])


def iter_chunks(split: SplitInfo, r: int, chunk_rows: int) -> Iterator[tuple[np.ndarray, np.ndarray, float]]:
    """Yield (x, y, t_read) for the first r rows of `split`, chunk by chunk.

    x has shape (k, 28), y has shape (k,), both float32, k <= chunk_rows.
    t_read is the time spent reading this chunk, in seconds.
    Memory use does not depend on r: every chunk is a new array that is freed
    when the caller drops it. x and y are views of that array.
    """
    if not 0 <= r <= split.rows:
        raise ValueError(f"r = {r} is outside 0..{split.rows}")
    with open(split.path, "rb", buffering = 0) as f:
        for start in range(0, r, chunk_rows):
            k = min(chunk_rows, r - start)
            t0 = time.perf_counter()
            a = np.fromfile(f, dtype = np.float32, count = k * split.n_cols)
            t_read = time.perf_counter() - t0
            if a.size != k * split.n_cols:
                raise ValueError(f"{split.path} ends before row {start + k}")
            a = a.reshape(k, split.n_cols)
            yield a[:, 1:], a[:, 0], t_read


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply the training-set statistics to x in place and return x."""
    x -= np.asarray(mean, dtype = x.dtype)
    x /= np.asarray(std, dtype = x.dtype)
    return x
