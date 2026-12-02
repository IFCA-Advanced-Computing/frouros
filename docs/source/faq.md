# FAQ

## Getting started

### What is the difference between *concept drift* and *data drift*?

*Data drift* is a change in the model's inputs: the data looks different from the training
data. *Concept drift* is a change in the relationship between inputs and the correct output:
the same inputs now call for a different answer. See {doc}`concepts <concepts>` for examples
and formal definitions.

### Which detector should I use?

It depends on whether you have labels, what kind of data you have, and how it arrives. The
{doc}`detector guide <user_guide/choosing_detector>` walks you through the choice. If you
just want a default: use `KSTest` on each numerical feature, `ChiSquareTest` on each
categorical feature, and `DDM` on the stream of errors of a classifier if you get labels.

### How can I detect *concept drift* without access to the ground-truth labels?

You cannot detect it directly, because concept drift is defined by a change in the correct
answers. What you can do is monitor the model's inputs with
{doc}`data drift detectors <user_guide/choosing_detector>`. A significant change in the inputs
is a strong hint that performance may be affected, even if it does not prove it. You can also
monitor the model's output scores or predicted class frequencies with a data drift detector,
which often reacts when the model becomes less confident.

### Can Frouros be used with TensorFlow, PyTorch or scikit-learn?

Yes. Frouros is framework-agnostic: detectors take NumPy arrays, so they work with any model.
The {doc}`MNIST example <examples/data_drift/MMD_advance>` uses a PyTorch model, and the
{doc}`DDM example <examples/concept_drift/DDM_advance>` uses scikit-learn.

## Using detectors

### Why does my distance-based detector not return a p-value?

Distance-based detectors (`MMD`, `EMD`, `PSI`, `JS`, ...) only measure how different two
samples are. To find out whether that difference is statistically significant, attach the
`PermutationTestDistanceBased` callback, which adds a `p_value` to the callbacks' logs. See
{doc}`getting started <getting_started>`.

### What does `compare` return?

A tuple `(result, callbacks_logs)`. `result` has `statistic` and `p_value` for statistical
tests, or `distance` for distance-based detectors. `callbacks_logs` is a dictionary with the
output of each attached callback, keyed by the callback's name. See
{doc}`how Frouros works <user_guide/core_api>`.

### My concept drift detector keeps reporting drift. Why?

Concept drift detectors stay in the drift state once drift is detected. Call
`detector.reset()` after you have reacted to the drift, for example after retraining the
model.

### I get a `MismatchDimensionError`. What does it mean?

The reference and test data have a different number of features, or you passed a 2D array to
a univariate detector. Univariate detectors such as `KSTest` take a single feature as a 1D
array: use `X[:, i]` to select feature `i`.

### How many samples do I need?

A few hundred to a few thousand samples per comparison works well in most cases. With very
few samples only large changes can be detected, and with very many samples even tiny changes
become statistically significant. See
{doc}`using detectors in practice <user_guide/practical_guide>`.

### I monitor many features. Why do I get so many false alarms?

Every test has a chance of a false alarm, so running one test per feature multiplies that
chance. Correct the significance level for the number of tests (for example, divide `alpha`
by the number of features), or use a single multivariate detector. See
{doc}`using detectors in practice <user_guide/practical_guide>`.

### How do I choose `sigma` for MMD?

Either standardise your features and keep the default (`sigma=1.0`), or use the median
distance between reference samples. See
{doc}`using detectors in practice <user_guide/practical_guide>`.

### How frequently should I run drift detection?

It depends on how quickly your data changes and how much data you receive. A common choice
is to run batch data drift detection on a schedule (hourly or daily) over the inputs received
since the last run, making sure each run has enough samples. Concept drift detectors are
updated each time a true label becomes available.

### How can I save a detector or callback for later use?

Use {func}`frouros.utils.persistence.save` and {func}`frouros.utils.persistence.load`. See the
{doc}`save and load example <examples/utils/save_load>`. Persistence uses `pickle`, so only
load files you trust.

### Does Frouros provide visualisation tools?

Not at the moment. The results and callbacks' logs are plain numbers and NumPy arrays, so they
are easy to plot with matplotlib or any other library. The `HistoryConceptDrift` callback
records everything you need to plot a concept drift detector over time. Most
{doc}`examples <examples>` include plots you can reuse.

## Drift in general

### What is the difference between *out-of-distribution* detection and *data drift* detection?

Out-of-distribution detection decides whether a **single sample** is unlike the training data,
for example to reject an unusual input. Data drift detection decides whether a **whole set of
samples** comes from a different distribution than the training data. A few unusual samples
do not mean the distribution has drifted, and a distribution can drift without any individual
sample looking unusual.

### Why do I need a drift detector?

A deployed model silently assumes that future data will resemble its training data. When that
stops being true, the model's performance can degrade without any error being raised. Drift
detectors monitor the inputs or the model's performance so that you find out when the model
needs attention, before your users do.

### Is *model drift* the same as *concept drift*?

Not exactly. *Model drift* is an informal term for a model's performance degrading over time.
Concept drift is one possible cause; data drift and problems in the data pipeline are others.

### What should I do if drift is detected?

First check whether the model's performance is affected, then look for the cause (which
features changed, and why) before retraining. See
{doc}`what to do when drift is detected <user_guide/practical_guide>`.

### What are common causes of drift?

Changes in user behaviour or population, seasonality, new products or markets, changes in
upstream data sources or sensors, and bugs in data pipelines, such as changed units, encodings
or schemas.

## Contributing

### How can I contribute or report an issue?

See the {doc}`contributing guide <contribute>`.
