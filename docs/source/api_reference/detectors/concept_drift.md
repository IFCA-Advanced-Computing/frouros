# Concept drift

The {mod}`frouros.detectors.concept_drift` module contains concept drift detection
algorithms. They monitor a stream of values that measure how well a model is doing, usually
the error of each prediction, and signal when it changes significantly.

All concept drift detectors in Frouros work in a streaming manner: call `update(value=...)`
once per new value and check `status`. See
{doc}`getting started <../../getting_started>` for a short introduction.

```{toctree}
:maxdepth: 2

concept_drift/streaming
```
