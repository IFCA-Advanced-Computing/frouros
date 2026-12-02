# Metrics

The {mod}`frouros.metrics` module contains streaming metrics. {class}`PrequentialError <frouros.metrics.prequential_error.PrequentialError>` computes a model's error over a stream, optionally giving more weight to recent errors with a fading factor `alpha`. It is useful to track performance alongside a concept drift detector.

```{eval-rst}
.. automodule:: frouros.metrics
    :no-members:
    :no-inherited-members:
```

```{currentmodule} frouros.metrics
```

## Prequential Error

```{eval-rst}
.. automodule:: frouros.metrics.prequential_error
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    PrequentialError
```
