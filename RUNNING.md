# How to run each task

The exact commands for every task finished so far, the files each one uses, and what it writes.
The task descriptions are in the [course README](README.md). Each task has a Git tag (`b1`, `b2`, `b3`, `t1`).

| Task | Command | Time on our PC | Results |
|---|---|---|---|
| B1 sequential baseline | `bash scripts/run_b1.sh` | 1 min | `openacc/results/b1_seq.jsonl` |
| B2 assignment on the GPU | `bash scripts/run_step.sh b2` | 8 min | `openacc/results/b2*` |
| B3 data kept on the GPU | `bash scripts/run_step.sh b3` | 8 min | `openacc/results/b3*` |
| Sequential times for the speedups | `bash scripts/run_seq_10M.sh` | 1 min | `openacc/results/seq_10M.jsonl` |
| T1 data preparation | `python prepare_data.py` | 1 min | `data/`, `results/t1_prepare_data.json` |

Our PC: Ryzen 9 7900X, RTX 5070, Ubuntu 24.04 on WSL2, hard disk.

## Part B

### Setup

Install the NVIDIA HPC SDK 26.9. Then, in every new terminal:

```bash
cd openacc
source env.sh       # our PC: compiler path and CC_GPU=cc120
make                # builds the four programs into bin/
```

On Krylov, do not source `env.sh`. Use the two commands of README Section 14.1 and then `make`; GPU
programs start through `run_gpu`. We have not run our scripts on Krylov yet.

### B1: sequential baseline

```bash
bash scripts/run_b1.sh                                  # nine runs
python3 scripts/summarize.py results/b1_seq.jsonl       # table of medians
```

The script does not overwrite results. To repeat the measurement next to the submitted one:

```bash
OUT=results/b1_rerun.jsonl bash scripts/run_b1.sh
python3 scripts/summarize.py results/b1_rerun.jsonl
```

A single run by hand (8 seconds):

```bash
./bin/kmeans_seq -i data/blobs_1M.kmf -k 64 -n 20       # -k clusters, -n iterations
```

What the script does: creates the data set if it is missing (10^6 points, 28 dimensions, 64 blobs, seed 1),
then runs `kmeans_seq` for k = 8, 64 and 256, three times each, one run at a time on one fixed CPU core.
k = 256 uses 5 iterations instead of 20, so compare times per iteration.

| File (in `openacc/`) | Role in B1 | Origin |
|---|---|---|
| `src/kmeans_seq.c` | The program measured: `assign()` finds the nearest centroid of every point, `update()` moves the centroids | course, unchanged |
| `src/common.c`, `common.h` | Options, reading the data, initial centroids, timer, inertia, the JSON line | course, unchanged |
| `tools/gen_blobs.c` | Generates the data set | course, unchanged |
| `Makefile` | Builds with `nvc -O3 -fast` | course, unchanged |
| `env.sh` | Compiler path on our PC | ours |
| `scripts/run_b1.sh` | Runs the nine measurements | ours |
| `scripts/summarize.py` | Medians, shares and FLOP rates from the JSON lines | ours |
| `results/b1_seq.jsonl` | One JSON line per run | measured |

Fields of a JSON line: `n` points, `d` dimensions, `k` clusters, `iters` iterations; `t_read` reading the
file (not part of the total); `t_total` the iteration loop; `t_assign` and `t_update` its two steps;
`t_per_iter` = `t_total` / `iters`; `inertia` the sum of squared distances, equal in repeated runs.

### B2: assignment step on the GPU

```bash
bash scripts/run_step.sh b2                             # check, nine timed runs, three profiled runs
bash scripts/run_seq_10M.sh                             # sequential times at n = 10^7
python3 scripts/summarize.py results/b2.jsonl --seq results/seq_10M.jsonl
```

To repeat it without touching the submitted results, use another name (`run_step.sh b2_rerun`) and
`OUT=results/seq_10M_rerun.jsonl` for the sequential script. `run_step.sh` measures the current
`kmeans_acc.c`; for the B2 code after later steps, check out the tag `b2`.

The check alone (15 seconds):

```bash
./bin/kmeans_seq     -i data/blobs_1M.kmf -k 64 -n 20 -o results/seq_1M
./bin/kmeans_acc_gpu -i data/blobs_1M.kmf -k 64 -n 20 -o results/acc_1M
python3 tools/compare.py results/seq_1M results/acc_1M --d 28       # must end with OK
```

| File (in `openacc/`) | Role in B2 | Origin |
|---|---|---|
| `src/kmeans_acc.c` | The OpenACC version; B2 adds the directive on the loop over points in `assign()` | course skeleton, our directives |
| `tools/compare.py` | Compares centroids and labels with the sequential version | course, unchanged |
| `scripts/run_step.sh` | Check at n = 10^6, timings at n = 10^7, profile | ours |
| `scripts/run_seq_10M.sh` | Sequential times at n = 10^7, one run of 3 iterations per k | ours |
| `results/b2_check.txt` | Output of the check | measured |
| `results/b2.jsonl`, `seq_10M.jsonl` | Timings | measured |
| `results/b2_acctime_k*.txt` | Kernel and transfer times from `NVCOMPILER_ACC_TIME=1` | measured |

### B3: data kept on the GPU

```bash
bash scripts/run_step.sh b3                             # check, nine timed runs, profile, list of copies
python3 scripts/summarize.py results/b3.jsonl --seq results/seq_10M.jsonl
```

To repeat it next to the submitted results, use another name (`run_step.sh b3_rerun`). For the B3 code
after later steps, check out the tag `b3`.

To see every copy between CPU and GPU with its size (10 seconds):

```bash
NVCOMPILER_ACC_NOTIFY=2 ./bin/kmeans_acc_gpu -i data/blobs_1M.kmf -k 64 -n 2
```

`t_transfer` in the JSON line is the time of the copies inside the iteration loop. The points are copied
once, before the timer starts; that time is in `b3_acctime_k*.txt` (line "data copyin", 0.06 to 0.08 s).

| File (in `openacc/`) | Role in B3 | Origin |
|---|---|---|
| `src/kmeans_acc.c` | Data region and `update` directives in `main()`, `present` in `assign()` | course skeleton, our directives |
| `scripts/run_step.sh` | As in B2; now also saves the list of copies | ours |
| `scripts/summarize.py` | Now also shows the transfer time | ours |
| `results/b3_check.txt` | Output of the check | measured |
| `results/b3.jsonl` | Timings | measured |
| `results/b3_acctime_k*.txt` | Kernel and transfer times from `NVCOMPILER_ACC_TIME=1` | measured |
| `results/b3_transfers.txt` | Every copy with its size, from `NVCOMPILER_ACC_NOTIFY=2` | measured |

## Part A

### Setup

```bash
sudo apt install openmpi-bin libopenmpi-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1              # one core per evaluation (README 5.4)
pip install -r requirements.txt
```

### T1: data preparation

Download `HIGGS.csv.gz` into `data/raw/` with the commands of README Section 7.2, then:

```bash
(ulimit -v 8388608; python prepare_data.py)             # under an 8 GB memory limit
python -m pytest tests/test_data.py                     # synthetic data, no download needed
```

| File | Role in T1 | Origin |
|---|---|---|
| `prepare_data.py` | One pass over the CSV: splits, statistics, buckets; then shuffles the buckets into `train.f32` | ours |
| `hpo/data.py` | Reads the first r rows of a split in chunks; normalization | course interface, our code |
| `tests/test_data.py` | Tests of both files | ours |
| `data/train.f32`, `val.f32`, `test.f32`, `meta.json` | The splits, and the statistics and running times (not committed) | generated |
| `results/t1_prepare_data.json` | Running times, peak memory and read times of our runs | measured |
