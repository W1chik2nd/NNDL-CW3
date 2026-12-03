# COMP3620 CW3 · Residual paths and effective depth

Can a 32-block residual MLP predict the training loss of a 16-block MLP at the same effective depth, after checking signal scale at initialisation?

The networks are pre-activation residual MLPs, `h ← αh + W·ReLU(h)`, of width 256, trained on Fashion-MNIST. The skip weight α is the manipulated variable. Each network is initialised with σ² = 2(1 − α²)/D and calibrated so that the forward second moment stays constant through the blocks. A 16-block and a 32-block network with the same effective depth L(1 − α²) form a matched pair.

There are two experiments, each fixed in a protocol before its runs:

- **Preliminary experiment** ([hypotheses.md](hypotheses.md), commit `8381cc9`): 6 epochs at a constant learning rate.
- **Improved experiment** ([hypotheses_v2.md](hypotheses_v2.md)): 12 epochs with a cosine schedule and a stricter learning-rate rule, written after an audit of the first experiment.

Both experiments were also run again from scratch on a lab GPU ([lab-evidence/2026-12-03](lab-evidence/2026-12-03/)).

## Repository

| Path | Contents |
|---|---|
| [nb1_baseline.ipynb](nb1_baseline.ipynb) | Baseline: initialisation and calibration checks, the 32-block baseline at α = 1/√2, and the range check |
| [nb2_experiment.ipynb](nb2_experiment.ipynb) | The experiment: both protocols, all results and verdicts (§0–§12), and the lab replication (§13) |
| [nb3_teaching.ipynb](nb3_teaching.ipynb) | Teaching notebook on the final experiment, with predictions to make before each result |
| [config.py](config.py), [utils.py](utils.py) | Shared design constants; data, evaluation and result-file helpers |
| `results/` | One JSON file per training run (17 untagged 12-epoch seed-0 runs are not read by any notebook) |
| [selected_lr.json](selected_lr.json), [selected_lr_v2.json](selected_lr_v2.json) | Learning rates selected under each protocol |
| [lab-evidence/2026-12-03](lab-evidence/2026-12-03/) | Environment, executed notebooks, run files and logs of the lab replication |
| `tests/` | Offline tests of the analysis code: `python -m unittest discover -s tests` |
| `logs/` | Project log: meetings, and the feedback from trials of NB3 by students outside the group |

## Running

Install the packages in [requirements.txt](requirements.txt), then run the notebooks in order. With `QUICK = True` (the default) each notebook replays the saved runs and finishes well under five minutes: about 7 s, 26 s and 1 s on our machine, and 55 s, 197 s and 19 s end to end on the lab GPU. `QUICK = False` trains every run again.
