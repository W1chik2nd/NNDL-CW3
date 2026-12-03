# NB3 trial feedback

Students outside the group worked through NB3 before submission. One row per point they raised:
what they asked or found hard, and what we changed in NB3 in response.

| Date | Tester | Point raised | Changes to NB3 |
| --- | --- | --- | --- |
| 03/12/2026, 18:34 | Hanning Lu (outside the group) | Asked what happens to the backward signal. NB3 showed that the forward second moments are matched across α, but not whether the gradients are matched too (his question, in our words). | **Section 3:** new part "What about the backward signal?". It shows the backward ratio E[(∂L/∂h₀)²] / E[(∂L/∂h_L)²] at initialisation for the six 32-block networks on both machines (NB2 §3). Each block changes it by at most 2%, but over 32 blocks it reaches 1.57 (our machine) and 2.01 (lab GPU) at α = 0, against about 1.1 at α = 0.97.<br>**Section 4:** notes that the network that trains worst (α = 0) also starts with the largest backward ratio.<br>**Section 5:** in the matched pairs, backward ratios that differ by up to 27% go with losses that differ by at most 0.0081. The network with the larger backward ratio trained worse in only 4 of 8 comparisons. For the smallest α the backward difference cannot be ruled out.<br>**Section 6 and the answers:** finding 1, the answer to Prediction 1 and a new limitation say that the backward scale is matched only approximately (NB2 §11.4, item 4). |
