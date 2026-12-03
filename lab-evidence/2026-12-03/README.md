# Lab GPU run, 3 December 2026

Both experiments of this repository (the preliminary protocol of `hypotheses.md` and the improved
protocol of `hypotheses_v2.md`) were run again from scratch on a lab GPU. NB2 §13 analyses the
results, NB3 teaches the final experiment with them beside ours, and this folder holds the
evidence.

| Item | Value |
|---|---|
| Machine | `feng-glinux-02.leeds.ac.uk`: NVIDIA Quadro RTX 6000 (23,040 MiB), 2 × Intel Xeon Silver 4216, 376 GiB RAM, Red Hat Enterprise Linux 9.8 |
| Software | Course module `condaenv/dl2026/2026-11-03`: Python 3.14.10, PyTorch 2.14.1+cu130 (CUDA 13.0, cuDNN 92400), torchvision 0.29.1, NumPy 2.5.4, Matplotlib 3.11.2 |
| Code | Branch `v2-improved-experiment`, commit `c93f4337a5d2232d5ce2e87c657cb67d96eeb0d2` (the launch script stops if the checkout differs) |
| Protocols | SHA-256 recorded before the run: `hypotheses.md` `89b996fc…`, `hypotheses_v2.md` `fb5eb99c…` (both equal to the repository files) |
| Data | The four Fashion-MNIST files from the dataset's official repository, each checked against the MD5 that torchvision lists |
| Threads | `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` |
| Tests | `python utils.py` (smoke test) passed. The course environment has no pytest, so the 22 tests ran under `unittest`, and all passed. |

## What was run

1. **QUICK mode** (`quick/`). NB1–NB3 executed unchanged in fresh kernels, reading the
   repository's cached results, which are our runs on Apple MPS. End-to-end times, including
   kernel start and shutdown: NB1 55.3 s, NB2 197.4 s, NB3 19.0 s, against a limit of 300 s. The
   timing cells inside the notebooks report 25 s, 190 s and 10 s.
2. **Full run** (`full/`). `results/` and the two `selected_lr*.json` files were moved aside,
   and NB1–NB3 were executed with `QUICK = False`. Every learning rate was selected again and
   every run was trained again: 595 runs. The end-to-end times were 2,806.2 s for NB1,
   36,023.2 s for NB2 and 18.8 s for NB3. The [run record](run-record.md) gives the details.

`environment/execute.py` made these changes to the executed copies of the full run. The
repository notebooks were not changed by it.

- **NB1.** It trained the three 12-epoch baseline runs (seeds 1–3) before the cell that reads
  them, at the selected baseline rate. That rate was 0.005 in the lab. At commit `c93f433` no
  cell trained these runs. The repository notebook now trains them itself when `QUICK = False`,
  at the pinned rate 0.005.
- **NB1.** The figure title used the selected rate instead of a fixed "0.002" (now also in the
  repository).
- **NB2.** It trained the six pilot runs of §12.1 before the pilot table (now also in the
  repository). The lab's pilot files carry the protocol hash. The repository's pilot files do not,
  because they were trained before `hypotheses_v2.md` was written.
- **NB2.** It exported `full/control_records.json`, the 156 networks of §3 (13 conditions × 12
  networks), and the 39 Jacobian arrays of §7 (13 conditions × 3 seeds).
- **All notebooks.** It added a first Markdown cell saying that the code outputs come from this run.
  Its phrase "the original authors' Markdown" means the text we wrote for our runs on Apple MPS,
  which the executed copies keep unchanged. In the full-run copies, read the code outputs, not the
  Markdown. NB2 §13 compares the two.

## Checks on the returned files

- **The archive.** `lab-full.tar.gz` has the same SHA-256 on the lab machine and here:
  `e61aa3c21f2af5dc25e639b667ab1ba5328603405f08a9767a9c7c4bbd651be0`. Each of its 650 files is
  identical to the extracted copy in this folder (`environment/`, `full/`, `project/`, the logs).
- **The runs.** All 595 run files parse. Every one records PyTorch 2.14.1+cu130, CUDA and commit
  `c93f433`. All 339 v2 runs (6 pilot, 278 tuning, 55 final) carry the current hash of
  `hypotheses_v2.md`.
- **The finals.** Both protocols have 55 final runs each, one per condition and seed, with complete
  loss curves and test accuracy. The 40 runs marked as diverged are all tuning or sweep runs. They
  are kept as they are.
- **Reproducibility.** In this environment the same seed and rate reproduce a run exactly. NB2 §13
  checks 18 runs.

## Files

| Path | Contents |
|---|---|
| `full/` | NB1–NB3 with the outputs of the full run; `control_records.json`; `jacobian_*.npz` |
| `quick/` | NB1–NB3 with the outputs of the QUICK run |
| `project/results/` | The 595 run files of the full run (read by NB2 §13 and NB3) |
| `project/selected_lr.json`, `project/selected_lr_v2.json` | The learning rates selected in the lab under the two protocols (read by NB2 §13; NB3 reads the v2 file) |
| `environment/` | `gpu-environment.txt` (host, GPU, driver, versions, commit, protocol hashes), `packages.txt`, `environment-probe.txt` (the desktop host used to reach the GPU host), `smoke.txt`, `unittest.txt`, `tests.txt` (the pytest attempt), `run.sh`, `execute.py`, `clone.log`, `access.log` |
| `gpu-environment-startup.txt` | An earlier copy of `environment/gpu-environment.txt`, taken before the version report at its end was written |
| `run.log`, `progress.json`, `progress.jsonl` | The run log and the progress monitor (a status line every minute or two) |
| `figures/` | The figures of the full-run notebooks as PNG files, with an index (`figures/README.md`) |
| `lab-full.tar.gz` | The full run as packed on the lab machine |
| `lab-quick.tar.gz` | The QUICK run (SHA-256 `e4bdcc56…`) |
| `recovery-0518.tar.gz` | An intermediate backup at 05:18 UK time, after the full NB1 run and early in the full NB2 run (SHA-256 `d7142096…`) |
| `lab-first-runs.tar.gz`, `lab-environment.tar.gz` | The first two runs with the progress file, and the environment files, copied early |
| `original-repository-outputs.zip` | The repository's results, notebooks and selected rates at commit `c93f433`, before the run |
| `run-record.md` | The detailed run record: access, checks, timings, completion and results |
