# Streaming

The {mod}`frouros.detectors.data_drift.streaming` module contains streaming data drift
detection algorithms. They are fitted with a reference sample, then receive new samples one at
a time and compare a sliding window of the last `window_size` samples with the reference:

```python
detector = IncrementalKSTest(window_size=200)
detector.fit(X=X_ref)
for x in stream:
    # result is None until the window is full
    result, callbacks_logs = detector.update(value=x)
```

Both detectors can also be imported from {mod}`frouros.detectors.data_drift`. The streaming
`MMD` detector is exported there as `MMDStreaming`, to distinguish it from the batch `MMD`.

```{eval-rst}
.. automodule:: frouros.detectors.data_drift.streaming
    :no-members:
    :no-inherited-members:
```

```{currentmodule} frouros.detectors.data_drift.streaming
```

## Distance Based

```{eval-rst}
.. automodule:: frouros.detectors.data_drift.streaming.distance_based
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    MMD
```

## Statistical Test

```{eval-rst}
.. automodule:: frouros.detectors.data_drift.streaming.statistical_test
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    IncrementalKSTest
```
