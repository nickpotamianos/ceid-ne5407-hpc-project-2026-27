"""Tests for prepare_data.py and hpo/data.py on a small synthetic CSV."""

import gzip
import os
import subprocess
import sys

import numpy as np
import pytest

from hpo.data import N_COLS, SplitInfo, iter_chunks, load_meta, normalize, split_info

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_TRAIN, N_VAL, N_TEST = 5000, 300, 200


def prepare(csv, out, *extra):
    subprocess.run([sys.executable, os.path.join(ROOT, "prepare_data.py"), "--csv", str(csv), "--out", str(out),
                    "--n-train", str(N_TRAIN), "--n-val", str(N_VAL), "--n-test", str(N_TEST),
                    "--buckets", "7", "--chunk-rows", "617", *extra], check = True, cwd = ROOT, capture_output = True)
    return out


def read(path):
    return np.fromfile(path, dtype = np.float32).reshape(-1, N_COLS)


@pytest.fixture(scope = "module")
def source(tmp_path_factory):
    d = tmp_path_factory.mktemp("higgs")
    rng = np.random.default_rng(1)
    a = rng.normal(3.0, 2.0, size = (N_TRAIN + N_VAL + N_TEST, N_COLS)).astype(np.float32)
    a[:, 0] = rng.integers(2, size = len(a))
    a[:, 1] = np.arange(len(a))                 # identifies the original row
    with gzip.open(d / "h.csv.gz", "wt") as f:
        np.savetxt(f, a, delimiter = ",", fmt = "%.9e")
    return d / "h.csv.gz", a


@pytest.fixture(scope = "module")
def data(source, tmp_path_factory):
    return prepare(source[0], tmp_path_factory.mktemp("out"))


def test_training_rows_are_a_permutation(source, data):
    got, want = read(data / "train.f32"), source[1][:N_TRAIN]
    assert np.array_equal(got[np.argsort(got[:, 1])], want)


def test_training_rows_are_shuffled(data):
    ids = read(data / "train.f32")[:, 1]
    assert abs(np.corrcoef(ids, np.arange(N_TRAIN))[0, 1]) < 0.06          # about 4 sigma
    # every prefix is a random sample: its mean id is close to the overall mean
    assert abs(ids[:500].mean() - N_TRAIN / 2) < 4 * N_TRAIN / np.sqrt(12 * 500)


def test_validation_and_test_rows_keep_their_order(source, data):
    assert np.array_equal(read(data / "val.f32"), source[1][N_TRAIN:N_TRAIN + N_VAL])
    assert np.array_equal(read(data / "test.f32"), source[1][N_TRAIN + N_VAL:])


def test_statistics_come_from_training_rows_only(source, data):
    meta, x = load_meta(data), source[1][:N_TRAIN, 1:].astype(np.float64)
    assert np.allclose(meta["mean"], x.mean(axis = 0), rtol = 1e-9)
    assert np.allclose(meta["std"], x.std(axis = 0), rtol = 1e-9)


def test_seed_determines_the_order(source, data, tmp_path):
    same, other = prepare(source[0], tmp_path / "a"), prepare(source[0], tmp_path / "b", "--seed", "1")
    assert (same / "train.f32").read_bytes() == (data / "train.f32").read_bytes()
    assert (other / "train.f32").read_bytes() != (data / "train.f32").read_bytes()


@pytest.mark.parametrize("r, chunk", [(1, 64), (1000, 1000), (1001, 1000), (N_TRAIN, 777)])
def test_chunks_are_the_first_r_rows(data, r, chunk):
    parts = list(iter_chunks(split_info(data, "train"), r, chunk))
    want = read(data / "train.f32")[:r]
    assert all(len(x) <= chunk and x.shape[1] == N_COLS - 1 and t >= 0 for x, _, t in parts)
    assert np.array_equal(np.concatenate([x for x, _, _ in parts]), want[:, 1:])
    assert np.array_equal(np.concatenate([y for _, y, _ in parts]), want[:, 0])


def test_reading_too_many_rows_is_an_error(data):
    with pytest.raises(ValueError):
        list(iter_chunks(split_info(data, "train"), N_TRAIN + 1, 100))
    with pytest.raises(ValueError):             # file shorter than its description
        list(iter_chunks(SplitInfo(str(data / "val.f32"), N_VAL + 1), N_VAL + 1, 100))


def test_normalize_is_in_place(data):
    meta = load_meta(data)
    x, _, _ = next(iter_chunks(split_info(data, "train"), N_TRAIN, N_TRAIN))
    out = normalize(x, meta["mean"], meta["std"])
    assert out is x and x.dtype == np.float32
    assert np.allclose(x.mean(axis = 0), 0, atol = 1e-3) and np.allclose(x.std(axis = 0), 1, atol = 1e-3)
