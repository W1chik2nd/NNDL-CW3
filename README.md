# COMP3620 CW3 · Residual paths and effective depth

Can a 32-block residual MLP predict the training loss of a 16-block MLP at the same effective depth, after checking signal scale at initialisation?

## Current work

| Member | Responsibility |
|---|---|
| A | Initialisation, calibration, variance and Jacobian checks; freeze the hypotheses; conclusions with D |
| B | Model and training pipeline, baseline, NB2 integration, QUICK mode and submission checks |
| C | Learning-rate selection, 32-block runs, results figures, sensitivity check and optional control |
| D | 16-block runs, effective-depth prediction test (NB2 §8), conclusions with A |
| E | Teaching notebook, meeting and AI logs, video and reader feedback |

## Handoff

1. Run a short end-to-end training job on the lab machine.
2. After the baseline and range check, freeze [hypotheses.md](hypotheses.md) before the main sweep. Record the commit in NB2 §0; label later additions *post hoc*.
3. C and D run the 32- and 16-block conditions in parallel using [config.py](config.py). Push real run JSONs to `results/` the day they finish. B integrates NB2.
4. Use the selected learning rate for each condition and the configured final seeds. Report missing or diverged finals rather than silently averaging the remaining seeds.
5. Validate QUICK mode on a clean lab kernel (under five minutes per notebook) before submission. Record meetings and AI use in `logs/`.

| Experiment record | Value |
|---|---|
| Pre-registration commit | `8381cc9` (see NB2 §0) |
| Preliminary experiment: final runs | All 55 six-epoch final runs completed across 13 conditions. At 32 blocks, the lowest mean final training loss was 0.1949 at α = 0.97 (NB2 §6). |
| Preliminary: effective-depth verdict | **Not sure** under the pre-registered rule. All six absolute mean prediction errors were below ε = 0.01851. One paired 95% t interval lay below zero and the other five included zero (NB2 §8). |
| Preliminary: H3 (upturn at the smallest effective depth) | **Supported** by the pre-registered test on the effective-depth axis, but weakly: it rests on one condition (16 blocks, α = 0.97) with three seeds, crosses depths, and is partly a learning-rate effect within 16 blocks (NB2 §8b). No upturn within the 32-block curve. |
| Preliminary: H0 (variance is enough) | **Rejected.** The 32-block curve goes down: 4 of 5 neighbouring differences are clear (NB2 §6). |
| Audit of the preliminary experiment | Seven weaknesses of the method (NB2 §11.4). The first two, an unconverged six-epoch budget and a 5% learning-rate tie-break that is too wide, are addressed by the improved experiment. |
| Improved experiment: protocol | [hypotheses_v2.md](hypotheses_v2.md), written before any v2 run apart from a six-run pilot. Each v2 result file stores the file's SHA-256 under `protocol_sha256`, and NB2 §12 checks it. 12 epochs with a cosine learning-rate schedule. The rate is chosen by the lowest two-seed score with no tolerance. The selected rates are in [selected_lr_v2.json](selected_lr_v2.json), and the runs are tagged `v2_pilot`, `v2_tune` and `v2_final`. |
| Improved experiment: final runs | All 55 twelve-epoch final runs completed. Every condition is flat by the end of the budget: the last two epochs carry 2.5–3.3% of the decrease. At 32 blocks, the lowest mean final training loss was 0.0914 at α = 0.97 (NB2 §12.3–§12.4). |
| Improved experiment: verdicts | On our machine: H0 **rejected**: the 32-block curve goes down, with 3 of 5 neighbouring differences clear. Effective depth **enough**: every interval includes zero and every \|error\| ≤ 0.42 ε_v2 (ε_v2 = 0.01949). H3 **not supported**: there is no upturn on any curve. NB2 §12.5–§12.6 say which verdicts changed, and why. The lab replication (next row) gives **not enough** for effective depth. |
| Lab replication | Both experiments run again from scratch on a lab GPU (feng-glinux-02, Quadro RTX 6000, PyTorch 2.14.1+cu130) at commit `c93f433` on 3 December 2026: 595 runs, every learning rate selected again. H0 is rejected under both protocols, and H3 is not supported under either. Effective depth is **not sure** under the preliminary protocol. Under the improved protocol it is **not enough**: two errors (+0.0023 and +0.0032) lie clearly above zero, although every \|error\| ≤ 0.18 ε. In every condition the improved rule picked the same learning rate as on our machine, or a neighbouring one. NB2 §13 analyses the run; the evidence is in [lab-evidence/2026-12-03](lab-evidence/2026-12-03/). |
| Training environments | PyTorch 2.15.0 on Apple MPS: main sweep, final runs, tie-breaks, control, range check and NB1's three 12-epoch baseline runs. PyTorch 2.8.0: NB1's six-epoch baseline sweep, the 12-epoch sensitivity runs and every run of the improved experiment (on Apple MPS). PyTorch 2.14.1+cu130 on an NVIDIA Quadro RTX 6000: every run of the lab replication (`lab-evidence/2026-12-03/project/results/`). Each run's JSON records its version under `_meta.torch`. The same seed does not reproduce exactly across versions (NB2 §9, §11.4). Across devices it gives a different network, because the weights are drawn with the device's random-number generator. |
| Result files no notebook reads | 17 untagged 12-epoch seed-0 runs (32 blocks, α = 1/√2 and 0.9, PyTorch 2.15.0). They are left over from a switch of the main budget to 12 epochs (commit `c0f4f9a`) that was later reversed. Note also that the NB1 tags `baseline_*_v2` are older than the improved experiment and belong to the preliminary one. |
| Local QUICK timings (macOS, MPS) | NB1: 9 s; NB2: 29 s; NB3: 1 s |
| Lab QUICK timings | Fresh kernels on feng-glinux-02 (Quadro RTX 6000, 2026-12-03), end to end including kernel startup and shutdown. NB1 55.3 s, NB2 197.4 s, NB3 19.0 s. The notebook timing cells report 25 s, 190 s and 10 s respectively. Measured at commit `c93f433`. NB2 §13 was added afterwards and only reads result files: on our machine NB2 went from 26 s to 29 s. [Executed notebooks](lab-evidence/2026-12-03/quick/) |
