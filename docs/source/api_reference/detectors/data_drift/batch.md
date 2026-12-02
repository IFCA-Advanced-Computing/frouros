# Batch

The {mod}`frouros.detectors.data_drift.batch` module contains batch data drift detection
algorithms. Fit them with a reference sample and compare new samples against it:

```python
detector = KSTest()
detector.fit(X=X_ref)
result, callbacks_logs = detector.compare(X=X_test)
```

There are two families, which differ in what `result` contains:

- **Statistical tests** return a `StatisticalResult` with `statistic` and `p_value`. Flag drift
  when `p_value <= alpha`.
- **Distance-based** detectors return a `DistanceResult` with `distance`. Attach the
  {class}`PermutationTestDistanceBased <frouros.callbacks.batch.PermutationTestDistanceBased>`
  callback to obtain a p-value.

Every class listed here can also be imported directly from
{mod}`frouros.detectors.data_drift`.

```{eval-rst}
.. automodule:: frouros.detectors.data_drift.batch
    :no-members:
    :no-inherited-members:
```

```{currentmodule} frouros.detectors.data_drift.batch
```

## Distance Based

```{eval-rst}
.. automodule:: frouros.detectors.data_drift.batch.distance_based
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    BhattacharyyaDistance
    EMD
    EnergyDistance
    HellingerDistance
    HINormalizedComplement
    JS
    KL
    MMD
    PSI
```

## Statistical Test

```{eval-rst}
.. automodule:: frouros.detectors.data_drift.batch.statistical_test
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    AndersonDarlingTest
    BWSTest
    ChiSquareTest
    CVMTest
    KSTest
    KuiperTest
    MannWhitneyUTest
    WelchTTest
```
