# Numerical results

## Scalar transport

- [Equations by condition](scalar_equations.csv) contains the terms and coefficients returned in the 15 uniform-flow and six prescribed-profile conditions. Each row records the numbers of matching, missing and extra terms. A missing equation counts as a failed recovery. Coefficient errors include extra terms and are summarized over returned equations.
- [Prescribed velocity profiles](flux_profiles.csv) gives the ten methods in Extended Data Fig. 1b and Supplementary Table S1. The DEDUCE rows give the coefficients in Supplementary Table S2.
- [Recursive search](transport_recursive.csv) pairs the two searches within each trial. [Fixed candidates](transport_fixed.csv) records the selection for a free, symmetry-constrained or reversed flux coefficient.
- [Transfer across speeds](transport_forecasts.csv) gives Supplementary Table S3. For each fitted law and speed, divide the sum of squared forecast errors by the sum of squared reference values, take the square root and multiply by 100. The sums pool five new initial fields over 80 frames after the initial time.
- [Transport averages](transport_summary.csv) and [flux averages](flux_summary.csv) summarize the broader trial series. [Method summaries](method_summary.csv) distinguish the experiments by case and protocol.

## Compressible flow

[Candidate selection](compressible_flow_candidates.csv), [equation-level errors](compressible_flow_equations.csv), [system errors](compressible_flow_system.csv), [transfer to flow C](compressible_flow_heldout.csv) and [scores across flows and noise realizations](compressible_flow_scores.csv) accompany Fig. 3.

## Gravitation

[Analytical observations](gravity_selection.csv) and [tensor amplitudes](gravity_term_amplitudes.csv) accompany Fig. 4. [Second-order convergence](gravity_convergence.csv) contains 15 models at four resolutions. [Fourth-order selection](gravity_fourth_order.csv) contains 63 models at three resolutions for the two proper times fitted jointly. The eight finest-grid models containing the metric, rescaled Einstein tensor and matter tensor give Supplementary Table S16.
