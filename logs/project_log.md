# COMP3620 CW3 — Project log
 
**Project:** Does path structure still matter once variance is fixed? Skip weight α and effective
depth L(1−α²) in deep residual MLPs.
 
**Members and roles** (agreed at the meeting of 20 November 2026)
 
| Role | Member | Responsibility |
|---|---|---|
| A | Weiming Chen | Weight initialisation, variance derivation and calibration, Jacobian analysis, theoretical explanations |
| B | Peijun Gu | ResMLP model and training pipeline, notebook integration, QUICK mode |
| C | Jiaming Li | Learning-rate selection, 32-block experiments, result figures, sensitivity checks |
| D | Weize Zheng | 16-block experiments, effective-depth tests, statistical analysis |
| E | Zihan Zhu | NB3 teaching notebook, meeting and AI-use logs, final video |

 
## Part 1 — Meeting log
 
All five members attended all four meetings. Each entry gives the chair and scribe, what was
decided, and who is responsible for what by when.
 
### Meeting 1 — 9 November 2026
**Attended:** all five members · **Chair:** Weiming Chen · **Scribe:** Zihan Zhu
 
- **Decided:** (1) Project topic: *After controlling variance, how much does path structure matter
  in residual networks?* (2) Individual responsibilities to be discussed and assigned at the next
  meeting.
- **Actions:** responsibilities and deadlines to be assigned at the next meeting.
 
### Meeting 2 — 20 November 2026
**Attended:** all five members · **Chair:** Weiming Chen · **Scribe:** Zihan Zhu
 
- **Decided:** (1) Individual responsibilities confirmed from the agreed research plan (roles A–E in
  the table above). (2) Every member completes at least 50% of their assigned work before the next
  meeting. (3) Work in parallel where possible, and integrate the results once the required
  experiments are complete.
- **Actions:** each member (A–E): their responsibilities in the role table, at least 50% done by
  Friday 27 November.
 
### Meeting 3 — 27 November 2026
**Attended:** all five members · **Chair:** Weize Zheng · **Scribe:** Zihan Zhu
 
- **Decided:** (1) Reviewed progress and identified the remaining tasks for each member. (2) NB1 and
  NB2 to be completed by the end of the week (29 November). (3) NB3 to start the following week,
  using the results and explanations from NB1 and NB2. (4) Reviewed the AI-use log entries completed
  so far.
- **Actions:** Weiming Chen, Peijun Gu, Weize Zheng and Jiaming Li: finish the remaining NB1 and NB2
  work by 29 November. Zihan Zhu: start NB3 in the week beginning 30 November.
 
### Meeting 4 — 1 December 2026
**Attended:** all five members · **Chair:** Weiming Chen · **Scribe:** Zihan Zhu
 
- **Decided:** (1) Most of the content of NB1, NB2 and NB3 is complete. (2) Discussed the work
  remaining before the final submission. (3) Reviewed the email about the formative feedback
  session, and agreed to wait for the lecturer's reply before making further changes.
- **Actions:** all members: review the remaining notebook content and prepare for the formative
  feedback session (2–3 December). All members: make improvements based on the feedback by 4 December.
 
### Meeting 5 — 3 December 2026

**Attended:** all five members · **Chair:** Weiming Chen · **Scribe:** Zihan Zhu

- **Decided:** (1) Reviewed all three notebooks together to check the overall project content and progress. (2) Checked whether each member had completed their AI-use log and reviewed the existing entries for accuracy and completeness. (3) Discussed the preparation for the final group video and arranged the speaking order for all five members.
- **Actions:** all members: finalise their AI-use log entries and make any necessary corrections. All members: prepare their individual speaking parts for the final video according to the agreed order before recording.


## Part 2 - NB3 trial feedback

Students outside the group worked through NB3 before submission. One row per point they raised:
what they asked or found hard, and what we changed in NB3 in response.
- **Date:** 03/12/2026, 18:34
- **Tester:** Hanning Lu (outside the group)
- **Point raised:**
  - Asked what happens to the backward signal.
  - NB3 showed that the forward second moments are matched across α, but not whether the gradients are matched too (his question, in our words).

- **Changes to NB3:**
  - **Section 3:** Added a new part, "What about the backward signal?".
    - Shows the backward ratio E[(∂L/∂h₀)²] / E[(∂L/∂h_L)²] at initialisation for the six 32-block networks on both machines (NB2 §3).
    - Each block changes the ratio by at most 2%, but over 32 blocks it reaches 1.57 (our machine) and 2.01 (lab GPU) at α = 0, compared with about 1.1 at α = 0.97.

  - **Section 4:**
    - Notes that the network that trains worst (α = 0) also starts with the largest backward ratio.

  - **Section 5:**
    - In the matched pairs, backward ratios that differ by up to 27% go with losses that differ by at most 0.0081.
    - The network with the larger backward ratio trained worse in only 4 of 8 comparisons.
    - For the smallest α, the backward difference cannot be ruled out.

  - **Section 6 and the answers:**
    - Updated Finding 1 and the answer to Prediction 1.
    - Added a new limitation stating that the backward scale is matched only approximately (NB2 §11.4, item 4).

 
## Part 3 — AI-use log
 
The entries below show four kinds of use: reviewing and debugging code; checking derivations and
the wording of the decision rules; explaining concepts and drafting teaching text; and operating
the lab machine for the GPU replication. Our group established clear rules for AI use: AI tools were not permitted to conduct experiments independently or generate complex code containing more than one compound statement. All AI-generated content was required to be explicitly labelled as “AI-generated”. This label could only be removed after the content had been reviewed and approved by another group member, ensuring that all AI-assisted contributions were subject to human verification before being incorporated into the final notebook.
 

### Weiming Chen (A) — Claude Opus 5.5 — 23 November 2026, stages 0–1
 
- **Used for:** reviewing the plan for NB1 §2–§4; helping to find one bug; checking the variance
  derivation; reading the decision rules back to find unclear wording. No training runs and no
  experiment results were produced with it.
- **Output rejected or corrected:** the assistant's first version of `calibrate` computed the block
  moments as float64 tensors, which fails on the MPS development machine, so the device-side
  reduction was kept. Two sentences of the decision rules claimed more than the calibration
  guarantees and were rewritten. A post hoc note was added to `hypotheses.md` recording that the
  t-interval helpers are `_t_crit` in NB1 and `paired_t_ci95` in NB2, not a helper in `utils.py`.
- **How it was checked:** re-derived σ²(α) = 2(1−α²)/D by hand and compared it with NB1 §3. Re-ran
  the NB1 §2 and §4 cells and checked the calibrated forward ratio (worst deviation 2×10⁻⁶) and the
  backward per-block factor (0.99–1.01) against the printed table. Checked the epoch-1 and final
  losses that the cells report against `results/`.
- **How effective it was:** It helped narrow down the MPS calibration bug and flag wording that overstated what the calibration guarantees. The proposed fix did not work on MPS, so I revised it and verified the final implementation myself.


### Peijun Gu (B) — OpenAI Codex — 22 November–3 December 2026 — NB1 baseline and NB2 integration

- **Used For** — I used Codex to help diagnose notebook errors while setting up the shared training pipeline and running the 32-block baseline in NB1. I also asked it to check the wording and grammar of my results summaries and compare the NB2 §3 text with the saved output table.
- **What AI did** — Codex interpreted the tracebacks for `init_weights` and `calibrate`, explained which definitions the training call depended on, and suggested an initialisation code snippet and an order for rerunning the cells. During the NB2 review, it pointed out three discrepancies between the written summary and the output table and suggested revised wording.
- **How it was checked** — I applied the notebook edits and ran a short training check with two blocks, one epoch and 256 training examples. The run completed without divergence and returned one training-loss value. I then ran the three final baseline seeds and checked their saved training losses and test accuracies. For NB2 §3, I checked the revised text against the saved table and updated the maximum calibration deviation to `1.87e-6`, the held-out forward ratio range to `0.9687–1.0055`, and the backward per-block factor range to `0.9910–1.0122`.
- **How effective it was** — The troubleshooting advice helped me locate the missing definitions and get the short training run working. The wording review helped me catch stale numbers in NB2 §3. I made that correction in a single Markdown cell using the existing output table.


### Jiaming Li (C) — DeepSeek V41 Flash — 24 November 2026, stage 1
 
- **Used for:** refining `sweep()` and `select_lr()`: extending the learning-rate grid, checking
  which learning rates are usable, breaking ties with an additional random seed, and caching
  results. Also asked how to keep the usable-rate threshold τ consistent across machines, and for
  a suggestion on implementing the optional parameter-matched control.
- **Output rejected or corrected, and why:** AI-generated code suggestions were adapted to the existing project structure and configuration rather than used verbatim. No major suggestions were rejected.
- **How it was checked; how effective it was:** The suggested implementations were reviewed against the experimental plan and existing code interfaces. Correctness was checked by running the relevant functions and inspecting the saved results.
 
 
### Weize Zheng (D) — OpenAI Codex — 3 December 2026 — NB2 seed-pairing verification

- **Used For:** The two interpolated 16-block conditions have final losses for seeds 1–3, but their neighbouring 32-block conditions have seeds 1–5. Interpolating the 32-block condition means first would let seeds 4 and 5 move the predictions even though neither seed has a corresponding observation in the 16-block conditions. This could create an apparent prediction error unrelated to effective depth.
- **What AI did:** Codex traced the two calculations in NB2 §8 and identified where to keep them separate: interpolate between the neighbouring 32-block losses for each target seed on the log-effective-depth axis, then subtract the prediction from that seed's observed loss. Use all planned 32-block seeds when computing the condition means for the practical margin ε. This confirmed the approach already implemented in `ca9cfbf`; no notebook code was changed.
- **How it was checked:** Codex reran the existing `test_interpolation_uses_only_matching_seeds` offline. Adding 0.15 only to the synthetic 32-block losses for seeds 4 and 5 left both interpolated errors at 0.00000. All four exact-pair errors moved from 0.00000 to −0.06000, as two of their five predicted losses rose by 0.15 each. The margin ε also changed, from 0.0337423 to 0.0256245. These are synthetic verification values, not training results.
- **How effective it was:** The check showed why using pre-averaged losses is wrong for paired predictions and why dropping seeds 4 and 5 everywhere is also wrong. No training was run.
 

### Weize Zheng (D) — Claude Opus 5.5 — 3 December 2026 — Pre-submission review  
- **Used for:** reviewing the `main` branch against the 70–100% marking band. From the result files
  it recomputed the matched-pair prediction errors, the correlation between seeds across the two
  depths, unpaired (Welch-type) intervals for the effective-depth test, and a decomposition of
  matched pair A using the parameter-matched control.
- **What we did with it:** After we reran the experiments under the revised protocol, Claude flagged sections of NB3 that still referred to the earlier experiment. We accepted the suggestion and asked Zihan, who was responsible for NB3, to update those sections to reflect the revised experiment.  


### Zihan Zhu (E) — ChatGPT (OpenAI, GPT-6) — 1 December 2026, NB3
 
- **Used for:** Assisting with the teaching structure of NB3, refining exercises and prediction questions, and providing guidance on plotting the experimental results from NB1/NB2. AI was also used to help identify coding issues and improve the clarity of the notebook.
- **Output corrected:** The first AI-generated suggestion  asked Prediction 1 both before and after the figure in Section 3, making the teaching sequence confusing. I removed the repeated question and kept a single prediction after the figure. Another plotting suggestion used Matplotlib's automatic axis scaling, which made very small differences in the second moments appear more significant than they were. I noticed this when reviewing the figure and adjusted the y-axis limits and formatting to make the results clearer.
- **How effective it was:** ChatGPT was helpful in organising the teaching material and making the exercises and figures easier to follow. It provided useful suggestions for presenting the experimental findings from NB1/NB2, although not all suggestions were suitable for the final notebook. The final content was reviewed for consistency with the project results, and NB3 was tested successfully in QUICK mode.
 