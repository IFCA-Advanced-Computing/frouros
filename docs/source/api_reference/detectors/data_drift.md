# Data drift

The {mod}`frouros.detectors.data_drift` module contains data drift detection algorithms. They
compare the distribution of new data with the distribution of a reference sample, usually the
training data, and need no labels.

- {doc}`Batch detectors <data_drift/batch>` compare a whole sample at once, using `fit` and
  `compare`.
- {doc}`Streaming detectors <data_drift/streaming>` receive one sample at a time, using `fit`
  and `update`.

See {doc}`getting started <../../getting_started>` for a short introduction.

```{toctree}
:maxdepth: 2

data_drift/batch
data_drift/streaming
```
