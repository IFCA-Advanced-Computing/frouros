# Detectors

The {mod}`frouros.detectors` module contains the drift detection algorithms, split into:

- {doc}`Concept drift detectors <detectors/concept_drift>`, which monitor a stream of model
  errors or performance values.
- {doc}`Data drift detectors <detectors/data_drift>`, which compare the distribution of new data
  with a reference sample.

All detectors can be imported from {mod}`frouros.detectors.concept_drift` and
{mod}`frouros.detectors.data_drift`. For example:

```python
from frouros.detectors.concept_drift import DDM
from frouros.detectors.data_drift import KSTest
```

See {doc}`choosing a detector <../user_guide/choosing_detector>` for help deciding which one
to use.

```{toctree}
:maxdepth: 2

detectors/concept_drift
detectors/data_drift
```
