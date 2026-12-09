Students outside the group worked through NB3 before submission. One row per point they raised:
what they asked or found hard, and what we changed in NB3 in response.
- **Date:** 03/12/2026, 18:34
- **Tester:** Participant 1 (outside the group)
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