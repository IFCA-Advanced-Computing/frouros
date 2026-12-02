# API Reference

This section documents every public class and function in `frouros`: their parameters,
methods, return values and a short usage example.

If you are looking for an introduction rather than a reference, start with
{doc}`getting started <getting_started>` and the {doc}`user guide <user_guide>`. To find the
right detector for your problem, see {doc}`choosing a detector <user_guide/choosing_detector>`.

The library is organised in the following modules:

- {doc}`Detectors <api_reference/detectors>`: the drift detection algorithms. This is
  where most users will spend their time.
- {doc}`Callbacks <api_reference/callbacks>`: optional add-ons for detectors, such as
  permutation tests or history tracking.
- {doc}`Metrics <api_reference/metrics>`: streaming performance metrics to feed concept drift
  detectors.
- {doc}`Datasets <api_reference/datasets>`: real and synthetic datasets used in the examples.
- {doc}`Utils <api_reference/utils>`: persistence (save and load), kernels and other helpers.

```{toctree}
:maxdepth: 2

api_reference/callbacks
api_reference/datasets
api_reference/detectors
api_reference/metrics
api_reference/utils
```
