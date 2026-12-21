# Baseline adapters

The case workflows use protocol adapters with a common input and output schema. Each adapter records its method name, version, candidate-space definition, stopping rule and returned equation terms in the case record.

The transport comparison uses DISCOVER, DeepMoD, E-WSINDy, PIGP, SGA-PDE, SINDy-PI, Weak-SINDy and WeakIdent. The compressible-flow comparison uses PDE-FIND, OMP, LASSO, SR3 and STLSQ. The adapter interface is:

```text
fit(observations, config) -> equation_record
```

Published implementations remain attributable to their original authors. The case record reserves fields for the exact package version or commit used by each adapter.
