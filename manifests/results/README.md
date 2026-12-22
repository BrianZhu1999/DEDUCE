## Prescribed velocity profiles

[flux_profiles.csv](flux_profiles.csv) contains the ten methods compared in Extended Data Fig. 1b and Supplementary Table S1. Each method has one row for each of the six [profile and noise combinations](../../configs/flux.json) at diffusivity 0.04. The DEDUCE coefficients also give Supplementary Table S2.

The five outcomes are an exact term set, all target terms with extra terms, a partial match, no target terms and no returned equation. The recovery rate counts exact matches across all six conditions. The median coefficient error uses returned equations and includes every extra term in the error norm.

The corresponding rows in [method_summary.csv](method_summary.csv) are labelled `profiles_0_1pct`. [flux_summary.csv](flux_summary.csv) covers the separate recursive search across grids and diffusivities.
