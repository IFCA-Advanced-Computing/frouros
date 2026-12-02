# Callbacks

The {mod}`frouros.callbacks` module contains callbacks: optional add-ons that you attach to a
detector through its `callbacks` argument to extend what it does, without changing the
detector itself. Their output is returned in the `callbacks_logs` dictionary, under each
callback's `name`.

- {doc}`Batch callbacks <callbacks/batch>` work with batch data drift detectors, for example to
  compute a p-value for a distance-based detector.
- {doc}`Streaming callbacks <callbacks/streaming>` work with concept drift detectors, for
  example to record their history.

All callbacks can be imported from {mod}`frouros.callbacks`. See
{doc}`how Frouros works <../user_guide/core_api>` for an introduction.

```{toctree}
:maxdepth: 2

callbacks/batch
callbacks/streaming
```
