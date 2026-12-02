# How Frouros works

All Frouros detectors share a small, consistent API. Once you know the patterns on this page,
you can use any detector in the library.

## The three kinds of detectors

Frouros organises its detectors along two questions: **what** they detect (data drift or
concept drift) and **how** they receive data (batch or streaming).

| Kind | Receives | Main methods | Module |
|------|----------|--------------|--------|
| Data drift, batch | a whole sample of inputs at once | `fit`, `compare` | {mod}`frouros.detectors.data_drift.batch` |
| Data drift, streaming | one input at a time | `fit`, `update` | {mod}`frouros.detectors.data_drift.streaming` |
| Concept drift, streaming | one error or metric value at a time | `update`, `status` | {mod}`frouros.detectors.concept_drift.streaming` |

All detectors can be imported from two short paths:

```python
from frouros.detectors.data_drift import KSTest, MMD, IncrementalKSTest, MMDStreaming
from frouros.detectors.concept_drift import DDM, DDMConfig, ADWIN, ADWINConfig
```

### Data drift, batch: `fit` and `compare`

Use these when you periodically have a batch of production data, for example every hour or
every day, and want to compare it with the reference data.

```python
detector = KSTest()
detector.fit(X=X_ref)  # store the reference sample
result, callbacks_logs = detector.compare(X=X_test)  # compare a new sample against it
```

- `fit` can be called again at any time to replace the reference data.
- `compare` can be called as many times as you want with different test samples. The
  reference data is not modified.
- Input arrays must be NumPy arrays. **Univariate** detectors take a 1D array with a single
  feature, of shape `(n_samples,)`. **Multivariate** detectors take a 2D array of shape
  `(n_samples, n_features)`. The reference and test samples must have the same number of
  features, but they may have different numbers of samples.

### Data drift, streaming: `fit` and `update`

Use these when inputs arrive one at a time and you want an answer after each one. The
detector keeps a sliding window of the most recent `window_size` values and compares it with
the reference data.

```python
detector = IncrementalKSTest(window_size=200)
detector.fit(X=X_ref)

for x in stream:
    result, callbacks_logs = detector.update(value=x)
    if result is not None and result.p_value <= 0.01:
        print("Data drift detected")
```

`update` returns `None` as the result until the window is full (that is, for the first
`window_size - 1` values), and a result after that.

### Concept drift, streaming: `update` and `status`

Concept drift detectors monitor a stream of values that measure the model's performance,
usually the error of each prediction. They need no reference data, because they learn what is
normal from the first values they see.

Each detector is configured with a matching `*Config` class that holds its parameters. If you
do not pass a configuration, sensible defaults are used.

```python
detector = DDM(
    config=DDMConfig(warning_level=2.0, drift_level=3.0, min_num_instances=30)
)

for error in errors:
    callbacks_logs = detector.update(value=error)
    if detector.status["drift"]:
        ...
```

- `update(value=...)` returns a dictionary with the callbacks' logs (empty if there are no
  callbacks).
- `detector.status` returns a dictionary with a `drift` key. Detectors in the *statistical
  process control* family (`DDM`, `ECDDWT`, `EDDM`, `HDDMA`, `HDDMW`, `RDDM`) also have a
  `warning` key.
- `detector.drift` (and `detector.warning`, where available) give the same information as
  attributes.

What value you feed depends on the detector. See
{doc}`choosing a detector <choosing_detector>`. Some expect a binary error (`0` = correct,
`1` = wrong); others accept any real-valued metric, such as an absolute error.

## What detectors return

### Statistical tests: `StatisticalResult`

Statistical tests return a result with two attributes:

- `statistic`: the value of the test statistic. Its scale depends on the test.
- `p_value`: the probability of seeing a difference at least this large if both samples came
  from the same distribution.

Decide on a significance level `alpha` before looking at the result, and flag drift when
`result.p_value <= alpha`.

### Distance-based detectors: `DistanceResult`

Distance-based detectors return a result with a single attribute, `distance`. The distance is
`0` (or close to it) when the samples are identical and grows as they become more different.
Distances are useful for tracking *how much* the data has changed over time, but a raw
distance has no universal threshold.

To decide whether a distance is significant, attach the
{class}`PermutationTestDistanceBased <frouros.callbacks.batch.PermutationTestDistanceBased>`
callback. It adds a p-value to the callbacks' logs (see below).

## Callbacks

Callbacks add extra behaviour to a detector without changing the detector itself. You pass one
callback, or a list of callbacks, through the `callbacks` argument. The output of each
callback is returned in the `callbacks_logs` dictionary, under the callback's `name`.

| Callback | Use with | What it does |
|----------|----------|--------------|
| {class}`PermutationTestDistanceBased <frouros.callbacks.batch.PermutationTestDistanceBased>` | Batch distance-based data drift detectors | Computes a p-value for the distance using a permutation test. Logs `observed_statistic`, `permuted_statistics` and `p_value`. |
| {class}`ResetStatisticalTest <frouros.callbacks.batch.ResetStatisticalTest>` | Batch statistical test data drift detectors | Resets the detector (forgets the reference data) when `p_value <= alpha`. |
| {class}`HistoryConceptDrift <frouros.callbacks.streaming.HistoryConceptDrift>` | Concept drift detectors | Records, at every step, the value received, the drift and warning flags and the detector's internal statistics. Useful for plotting. |

```python
from frouros.callbacks import HistoryConceptDrift
from frouros.detectors.concept_drift import DDM

detector = DDM(callbacks=[HistoryConceptDrift(name="history")])
for error in errors:
    callbacks_logs = detector.update(value=error)

history = callbacks_logs["history"]
# history["value"], history["drift"], history["warning"], history["error_rate"], ...
```

If you do not set `name`, the callback's class name is used as the key.

## Resetting a detector

Every detector has a `reset()` method that returns it to its initial state:

- For **concept drift** detectors, `reset()` forgets all the values seen so far. This
  matters because **a concept drift detector keeps reporting drift until it is reset**. Reset
  it once you have reacted to the drift, for example after retraining the model, so that it
  learns the new normal behaviour.
- Resetting a detector also clears the logs of its callbacks, such as the history recorded by
  `HistoryConceptDrift`.
- For **data drift** detectors, `reset()` removes the reference data. Call `fit` again
  before the next `compare` or `update`.

## Saving and loading detectors

Detectors and callbacks can be saved to disk and loaded later with
{mod}`frouros.utils.persistence`. This is useful to fit a detector once, for example during
model training, and then use it in a separate monitoring job.

```python
from frouros.utils import load, save

save(obj=detector, filename="detector.pkl")
detector = load(filename="detector.pkl")
```

```{warning}
Persistence uses Python's `pickle` module. Only load files you trust: loading a malicious
pickle file can execute arbitrary code.
```

See the {doc}`save and load example <../examples/utils/save_load>` for a complete example.
