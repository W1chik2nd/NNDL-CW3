# Improved experiment (v2): protocol and decision rules

We wrote this file before training any v2 run except the pilot described under Change 1, and we
do not change it afterwards. Every v2 result file stores the SHA-256 of this file under
`protocol_sha256`, and NB2 §12 checks that the file is still the one the runs were trained under.
Anything added after the runs is labelled *post hoc* in NB2.

**Date:** 3 December 2026

## Why a second protocol

We first ran the experiment of [hypotheses.md](hypotheses.md) on our own computers (NB2 §4–§11;
we call it the preliminary experiment). Auditing its results, we found two weaknesses in the method.
They are written up as items 1 and 2 of NB2 §11.4:

1. **Six epochs is far from convergence.** In every 32-block condition the last two of the six
   epochs still carry 22–29% of the loss decrease. The final loss is a snapshot of a run that is
   still moving fast, so the comparison measures training speed under a fixed budget, and small
   differences between conditions can change order when the budget changes.
2. **The 5% tie-break is too wide.** "If two learning rates are within 5%, take the smaller one"
   can raise a condition's loss by about 0.01 (32 blocks, α = 0.5: 0.2902 against 0.2781). That is
   the same order as ε (0.0185) and as the prediction errors of the effective-depth test
   (0.006–0.012). In addition, one seed (seed 0) decides most of the choices.

The improved experiment repeats the main comparison with two changes, one for each weakness.
Everything else stays as in hypotheses.md, so the verdicts of the two experiments can be compared.

## What stays the same

- The question, H0–H3, the loss-curve shape criteria, the rule for ε (20% of the amplitude of the
  32-block curve, now computed from the v2 final runs), the interval method (95% t interval), the
  pairing by seed, the prediction test, the overall verdict rules and the rules for diverged or
  incomplete runs: all as in hypotheses.md.
- The model, width 256, initialisation and calibration, the 13 conditions, SGD with momentum 0.9,
  batch size 128, the data split, the calibration batch and the final seeds (1–3; 1–5 for the
  eight matched-pair conditions).
- The primary metric is still the final training loss, recomputed in `eval` mode on the whole
  training set; the secondary metrics are still the epoch-1 loss, the width of the usable
  learning-rate range and the test accuracy.

## Change 1: complete training runs (weakness 1)

- **Budget:** 12 epochs. The learning rate follows a cosine schedule from the selected rate down to
  0 at the end of the budget. It is updated before every mini-batch step t:
  lr_t = lr · (1 + cos(π t / T)) / 2, where T is the total number of steps.
- **Why:** with a constant learning rate, the 5% flatness rule of NB1 §7.1 is only met after about
  50 epochs. Annealing to zero makes the end of the budget the end of a complete training run: the
  last steps are very small, so the final loss no longer depends on exactly when the run stops.
- **Pilot:** these are the only v2 runs trained before this file was fixed. Tag `v2_pilot`;
  baseline condition (32 blocks, α = 1/√2), seed 0, learning rates 0.002, 0.005 and 0.01. With the
  cosine schedule over 6 epochs, the last two epochs still carried 12.5–17.8% of the decrease;
  over 12 epochs they carried 2.0–2.5%. Hence 12 epochs.
- **Convergence check:** for every condition, the share of the decrease of the mean final-run curve
  from epoch 1 to epoch 12 that falls in the last two epochs. Below 5% counts as flat by the end of
  the budget. Conditions that fail the check are reported, not dropped.
- **What this does not change:** the result is still about a fixed budget (12 epochs with this
  schedule), not about the lowest loss a network could reach. The v2 loss values are not
  comparable with the 6-epoch values of the preliminary experiment; only the verdicts are.

## Change 2: learning-rate selection without the 5% tie-break (weakness 2)

- **Two tuning seeds at every rate:** seeds 0 and 6 (neither is a final seed). The score of a
  learning rate is the mean final training loss of the two seeds. If either seed diverges, the rate
  fails.
- **Grid and extension:** `config.LR_GRID`, extended outward (×3 and ÷3) until both ends fail,
  exactly as before, but judged on the two-seed scores.
- **Refinement:** with lr* the rate with the lowest score on the extended grid, add the geometric
  midpoints between lr* and each of its neighbours (rounded to 3 significant digits) and train them
  with both seeds.
- **Selection:** the lowest two-seed score among lr* and the midpoints. There is no tolerance and no
  preference for the smaller rate. An exact tie, which we do not expect, goes to the smaller rate.
- **τ:** τ_v2 = 1.25 × the lowest two-seed score of the baseline condition (32 blocks, α = 1/√2)
  on `config.LR_GRID`. It is computed by the code from the v2 tuning runs before any other condition
  is tuned, and is not typed into this file.
- **Usable rate (secondary metric 2):** on the extended grid, a rate is usable when both seeds
  finish and the score is at most τ_v2. The midpoints are left out, so every condition is measured
  at the same grid resolution. Width in decades, as before.

## Environment

All v2 runs are trained in one software environment on one computer. Every result file records the
PyTorch version and the device. Inside v2 this also removes the cross-version problem of NB2 §11.4,
item 3.

## What v2 does not address

The number of seeds (still 3 for the conditions outside the matched pairs), the approximate match
of the backward scale, the pairing across depths, and the fact that effective depth describes the
network at initialisation (NB2 §11.4, items 4–7). The measurements at initialisation (NB2 §3 and
§7) do not depend on training and are not repeated. The 12-epoch sensitivity check and the
parameter-matched control are not repeated either.

## Comparing the two experiments

Descriptive only, with no new test: for every verdict (the shape of the 32-block curve, the
effective-depth test, H3 and the secondary metrics) NB2 §12 puts the preliminary and the improved
result side by side and says which ones changed.

## What we will not do after this file is fixed

- Change ε, the interval method, the grid, the schedule, the budget or the seeds because the results
  look awkward.
- Add or drop a condition.
- Anything else we add later is marked post hoc.
