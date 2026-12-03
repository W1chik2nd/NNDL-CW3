# Lab GPU replication: run record

On 3 December 2026 the lab machines were reached through a University of Leeds noVNC session
already open in Safari. That session ran on the desktop host `feng-linux-07`, and from there we
logged in to the GPU host named in the project records, `feng-glinux-02.leeds.ac.uk`. The run
directory in the university account was `~/cw3-lab-runs/run-IVQnzbfD/`.

## Environment and checks

| Item | Measured value |
|---|---|
| Operating system | Red Hat Enterprise Linux 9.8, Linux 5.14.0-687.64.1.el9_8.x86_64 |
| Hardware | NVIDIA Quadro RTX 6000, Intel Xeon Silver 4216, 376 GiB host memory |
| Course module | `condaenv/dl2026/2026-11-03` |
| Python / PyTorch / torchvision | 3.14.10 / 2.14.1+cu130 / 0.29.1+cu130 |
| CUDA / cuDNN | PyTorch CUDA 13.0, cuDNN 92400; a real CUDA tensor addition succeeded |
| NumPy / Matplotlib | 2.5.4 / 3.11.2 |
| Code | `v2-improved-experiment`, commit `c93f4337a5d2232d5ce2e87c657cb67d96eeb0d2` |
| Threads | The run script sets `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` |
| Tests | `python utils.py` passed. The course environment has no pytest, so the 22 tests ran under `unittest`, which the project's test classes use, and all passed. |

[GPU hardware, driver, versions and protocol SHA-256](environment/gpu-environment.txt) ·
[Python package list](environment/packages.txt) ·
[Desktop host environment](environment/environment-probe.txt) ·
[Data read/write test](environment/smoke.txt) ·
[Raw output of the 22 tests](environment/unittest.txt) ·
[Run launch script](environment/run.sh) ·
[Notebook execution script](environment/execute.py)

## Data and scope

The four gzip files from the official Fashion-MNIST repository were each checked against the MD5
that torchvision lists, then unpacked. The split is fixed: 50,000 training, 10,000 validation and
10,000 test images, with a fixed calibration batch of 512. After standardisation the training set
has mean 0.000 and standard deviation 1.000.

The study design has 13 conditions: six values of α at 32 blocks and seven at 16 blocks,
including four pairs matched in effective depth. The preliminary protocol trains for 6 epochs at
a constant learning rate, with a 12-epoch sensitivity check and a parameter-matched control of
width 362. The improved protocol trains for 12 epochs with a cosine learning-rate schedule. Each
protocol should give 55 final records. The per-seed results, the diverged trials, and the
selection rules and thresholds of both protocols were checked separately. The replication follows
the frozen protocols of the commit. The statistical method given as an example in the original
study brief differs from these protocols. The verdicts use the seed-paired t intervals and the
practical margin implemented in the notebooks.

## Sources of the outputs

The [repository outputs before the run](original-repository-outputs.zip) hold the 633 per-run
JSON files, the three notebooks with their outputs, the two learning-rate selection files, and
the configuration, protocols and a SHA-256 list. These records come from our earlier runs, and
QUICK mode reads them as a cache. The full retraining in the lab started from a separate, empty
results directory. The explanatory Markdown in the executed copies is the text written in the
repository for the local MPS runs. For the lab results, read each cell's output and the new JSON
files.

The video, the meeting records, the trial feedback from students outside the group and the
members' individual reviews named in the task allocation belong to the team's submission. This
record covers only the running of the experiments and its evidence.

## QUICK run in the lab

Each notebook was executed cell by cell, with no unusual output. The end-to-end times include
starting and shutting down a fresh kernel. Every notebook stays under the 300-second limit.

| Notebook | End to end | Timing cell | Executed file |
|---|---:|---:|---|
| NB1 baseline | 55.3 s | 25 s | [NB1](quick/nb1_baseline.ipynb) |
| NB2 experiment | 197.4 s | 190 s | [NB2](quick/nb2_experiment.ipynb) |
| NB3 teaching | 19.0 s | 10 s | [NB3](quick/nb3_teaching.ipynb) |

The [raw archive from the lab machine](lab-quick.tar.gz) holds the three notebooks and the run
logs of each stage. Its SHA-256 is
`e4bdcc56f51638f2e69c0214f52492168a1a738cc5704340ddb27dd9ea539e9b`.

## Full retraining and the reconnection check

At 05:17 UK time, after the remote desktop had been reset, we checked the run again. The shared
directory still held the 4 compressed data files and their 4 unpacked files. On the GPU host the
training process and the Jupyter kernel were both still running. 64 CUDA result files existed at
that point, and the backup taken at 05:18 contains 65 parseable per-run JSON files. At 05:19 the
lab machine had 66, and the background progress monitor was still working.

The [full baseline NB1](full/nb1_baseline.ipynb) executed all 18 code cells, in 2,806.2 s end to
end. The six-epoch baseline at 32 blocks and α = 1/√2 selected the learning rate 0.005. The three
independent final seeds reached training losses of 0.2570, 0.2514 and 0.2418 (mean 0.2501, sample
standard deviation 0.0077), with test accuracies of 87.12%, 87.21% and 87.71%. The last two
epochs carried 31.0% of the total decrease, above the pre-set plateau threshold of 5%. On
held-out samples the final-layer variance ratio of single networks was 0.952–1.050. NB1 completed
the control and the range check. The verdicts on the matched depths are given below.

The [raw outputs at 05:18](recovery-0518.tar.gz) contain NB1, 65 raw JSON files, the
reconnection check and the run log at that time. The archive has the same SHA-256 on the lab
machine and here: `d7142096565a0e4e09c83a5ce442a25ab9db3e87ec1dc828eff0c415c35c7bd4`.

## Completion check on the lab machine

At 15:26 UK time the status of the full run on the lab machine was `complete: true`,
`error: false`, `invalid: []`. The lab machine held 595 CUDA per-run training JSON files, 55 of
them final runs for each protocol. The others are 8 baseline tuning runs, 6 baseline final runs,
18 range-check runs, 124 learning-rate sweep runs, 22 re-checks of candidate rates, 18
sensitivity runs, 5 parameter-matched control runs, 6 v2 pilot runs and 278 v2 tuning runs.

The lab machine created `~/cw3-lab-runs/run-IVQnzbfD/lab-full.tar.gz` at 14:52, with SHA-256
`e61aa3c21f2af5dc25e639b667ab1ba5328603405f08a9767a9c7c4bbd651be0`. All 3,633,384 bytes were
copied back, and the SHA-256 of the copy here is the same.

## Results measured in the lab

| Measure | Preliminary: 6 epochs, constant rate | Improved: 12 epochs, cosine schedule |
|---|---:|---:|
| Conditions that meet the pre-set plateau criterion | 0 / 13 | 13 / 13 |
| 32 blocks, α from 0 to 0.97, mean test accuracy | 86.27% → 88.10% | 87.84% → 89.19% |
| 32 blocks, neighbouring α with a clear fall in training loss | 4 / 5 | 5 / 5 |
| Effective-depth errors whose 95% paired interval excludes 0 | 1 / 6 | 2 / 6 |
| Largest absolute mean prediction error / practical margin ε | 0.59 | 0.18 |
| Effective-depth verdict under the frozen protocol | Not sure | Not enough (H2), a small systematic error |

**Effect of path structure.** After calibration at initialisation, the ratio of the final-layer
to the input second moment on held-out samples, averaged within each condition, lies between
0.9878 and 1.0030 across the 13 conditions. Under the improved protocol, as α at 32 blocks rises
from 0 to 0.97, the mean final training loss falls from 0.1833 to 0.0932 and the test accuracy
rises by 1.35 percentage points. The second-moment ratio of the backward gradient across the
whole network still ranges from 1.034 to 2.010, so these data alone cannot identify the causal
contribution of path structure.

**How much effective depth explains.** When the 32-block results predict the 16-block results,
all six errors under the improved protocol are below the pre-set practical margin ε = 0.01802.
At effective depth 6.08, a direct match, the error is +0.00230, with 95% paired interval
[+0.00120, +0.00339]. At effective depth 3.04, an interpolated point, it is +0.00323, with
interval [+0.00056, +0.00590]. The error is the observed minus the predicted loss. Two intervals
exclude zero in the same direction, which meets the registered rule for H2. Only one of the four
direct matches has an interval that excludes zero, so the H2 verdict depends on the interpolated
comparisons that the protocol includes. Each direct match has 5 paired seeds and each
interpolated point has 3. Under the improved protocol no rise in loss was seen at the high-α end
of the tested range.

**Completeness.** All 595 JSON files parse, and every one is marked CUDA and this commit. Each
protocol has 55 unique combinations of depth, α and seed, covering all 13 conditions. All 110
final records have complete per-epoch losses and test accuracy. Another 40 non-final trials are
recorded as diverged and are kept as they are. The 156 initialisation-control records and the
archive of 39 Jacobian arrays were copied back. In each mode all 69 code cells have an execution
count, and no unusual output was found. The full-mode notebooks took 2,806.2 s, 36,023.2 s and
18.8 s end to end.

**Setup of the replication.** In full mode the execution script also trained the 12-epoch
baseline seeds and the six v2 pilot runs, and exported the control records and the Jacobian
arrays. The full run used an empty results directory. The QUICK timings used the repository's
cached results, in fresh kernels. The explanatory text in the notebooks describes the local MPS
runs, so when citing the lab replication, use this run's cell outputs and raw JSON files. NB2 §13
of the repository compares the two environments. The overview of this folder is in
[README.md](README.md).

[Full archive from the lab machine](lab-full.tar.gz) ·
[Executed NB1](full/nb1_baseline.ipynb) ·
[Executed NB2](full/nb2_experiment.ipynb) ·
[Executed NB3](full/nb3_teaching.ipynb) ·
[Per-run training JSON files](project/results/) ·
[Preliminary learning rates](project/selected_lr.json) ·
[Improved learning rates](project/selected_lr_v2.json) ·
[Figure index](figures/README.md) ·
[Run log](run.log) ·
[Final status](progress.json)
