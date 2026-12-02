# Getting started

This page walks you through your first drift detection with Frouros. It takes about ten
minutes and only needs `frouros` itself ({doc}`installation <installation>`).

By the end you will know:

- the two kinds of drift Frouros detects, and which one applies to you;
- how to run a **data drift** detector (`fit` and `compare`);
- how to run a **concept drift** detector (`update` and `status`);
- how to read what the detectors return.

## Which kind of drift do you need to detect?

Ask yourself one question: **after the model makes a prediction, do you get to know the
right answer?**

- **No, or only much later.** For example, a credit model whose loans are repaid (or not)
  months later, or images that nobody labels. You can only look at the model's *inputs*.
  Use a **data drift** detector: it compares the distribution of recent inputs with the
  distribution of the training data.
- **Yes, soon after.** For example, a demand forecast that you can check the next day, or a
  click prediction that you can check seconds later. You can measure the model's *errors*.
  Use a **concept drift** detector: it watches the stream of errors and raises an alarm when
  they start to rise.

The {doc}`concepts <concepts>` page gives the formal definitions, but this rule of thumb is
enough to get started.

## Your first data drift detector

A data drift detector compares two samples: a **reference** sample, usually your training
data, and a **test** sample, for example the inputs your model received last week. It answers
the question *"do these two samples come from the same distribution?"*.

All data drift detectors that work on a whole sample at once (the *batch* detectors) follow
the same two steps:

1. `fit(X=X_ref)` stores the reference data.
2. `compare(X=X_test)` compares new data against the reference.

Let's simulate a feature whose mean shifts in production:

```python
import numpy as np
from frouros.detectors.data_drift import KSTest

rng = np.random.default_rng(seed=31)

X_ref = rng.normal(loc=0.0, scale=1.0, size=1000)  # training data
X_same = rng.normal(loc=0.0, scale=1.0, size=1000)  # production data, no drift
X_drift = rng.normal(loc=0.5, scale=1.0, size=1000)  # production data, mean has shifted

detector = KSTest()  # Kolmogorov-Smirnov test
detector.fit(X=X_ref)

alpha = 0.01  # significance level: how much evidence we need before raising an alarm

for name, X_test in [("same", X_same), ("drift", X_drift)]:
    result, _ = detector.compare(X=X_test)
    drift = result.p_value <= alpha
    print(
        f"{name}: statistic={result.statistic:.3f}, p-value={result.p_value:.4f}, drift={drift}"
    )
```

Output:

```text
same: statistic=0.040, p-value=0.4006, drift=False
drift: statistic=0.170, p-value=0.0000, drift=True
```

### Reading the result

`compare` always returns a tuple of two elements:

```python
result, callbacks_logs = detector.compare(X=X_test)
```

- `result` is what the detector measured. Its type depends on the detector family:
  - **Statistical tests** (`KSTest`, `ChiSquareTest`, `CVMTest`, ...) return a
    `StatisticalResult` with a `statistic` and a `p_value`. A small p-value means the test
    sample is unlikely to come from the reference distribution. You decide what "small" is
    by choosing a significance level `alpha` (`0.05` and `0.01` are common choices). Drift
    is flagged when `p_value <= alpha`.
  - **Distance-based detectors** (`MMD`, `EMD`, `PSI`, `JS`, ...) return a `DistanceResult`
    with a `distance`. A larger distance means the samples are more different. A distance on
    its own does not tell you whether the difference is significant. See the next section.
- `callbacks_logs` is a dictionary with the output of any {doc}`callbacks <user_guide/core_api>`
  you attached to the detector. It is empty (`{}`) if you did not attach any.

### Getting a p-value from a distance

To turn a distance into a yes/no decision, attach the `PermutationTestDistanceBased`
callback. It repeatedly shuffles the reference and test samples to estimate how large the
distance would be by pure chance, and from that computes a p-value:

```python
from frouros.callbacks import PermutationTestDistanceBased
from frouros.detectors.data_drift import MMD

# MMD is multivariate: it compares whole samples with several features at once.
X_ref = rng.normal(loc=0.0, scale=1.0, size=(500, 3))  # 500 samples, 3 features
X_test = rng.normal(loc=0.3, scale=1.0, size=(500, 3))

detector = MMD(
    callbacks=[
        PermutationTestDistanceBased(
            num_permutations=1000,
            random_state=31,
            name="permutation_test",  # key used in callbacks_logs
        ),
    ],
)
detector.fit(X=X_ref)
result, callbacks_logs = detector.compare(X=X_test)

p_value = callbacks_logs["permutation_test"]["p_value"]
print(
    f"distance={result.distance:.4f}, p-value={p_value:.4f}, drift={p_value <= alpha}"
)
```

Output:

```text
distance=0.0148, p-value=0.0010, drift=True
```

### Univariate or multivariate?

- **Univariate** detectors, such as `KSTest`, look at **one feature at a time**. Pass a 1D
  array. If your data has several features, run one detector per feature (see the
  {doc}`tabular monitoring example <examples/data_drift/tabular_monitoring>`).
- **Multivariate** detectors, such as `MMD`, look at **all features together** and can
  catch changes in how features relate to each other. Pass a 2D array of shape
  `(n_samples, n_features)`.

The {doc}`detector guide <user_guide/choosing_detector>` lists which detectors are which.

## Your first concept drift detector

A concept drift detector does not look at the inputs. Instead you feed it, one value at a
time, a measure of how well the model is doing, typically `0` if a prediction was correct
and `1` if it was wrong. The detector keeps track of the error rate and raises an alarm when
it rises significantly.

Concept drift detectors follow a different pattern from data drift detectors, because they
work on a stream:

1. `update(value=...)` feeds one new value to the detector.
2. `detector.status` (or `detector.drift`) tells you whether drift has been detected.

Let's simulate a model that is wrong 10% of the time, until the concept changes at step 1000
and it becomes wrong 30% of the time:

```python
from frouros.detectors.concept_drift import DDM, DDMConfig

rng = np.random.default_rng(seed=31)

detector = DDM(
    config=DDMConfig(
        warning_level=2.0,  # how sensitive the warning signal is
        drift_level=3.0,  # how sensitive the drift signal is
        min_num_instances=30,  # number of values to see before raising any alarm
    ),
)

for step in range(2000):
    error_probability = 0.1 if step < 1000 else 0.3
    error = int(rng.random() < error_probability)  # 1 = wrong prediction, 0 = correct

    detector.update(value=error)

    if detector.status["drift"]:
        print(f"Concept drift detected at step {step}")
        break
```

Output:

```text
Concept drift detected at step 1228
```

### Reading the status

`detector.status` is a dictionary:

- `drift` is `True` once the detector is confident that the error rate has changed.
- Some detectors, such as `DDM`, `EDDM`, `RDDM`, `HDDMA` and `HDDMW`, also report a `warning`
  that comes on *before* `drift`. It is a good moment to start collecting recent data in case
  you need to retrain.

```{important}
Once a concept drift detector has detected drift, it **keeps reporting drift** until you
call `detector.reset()`. Reset the detector after you have dealt with the drift (for
example, after retraining the model), so that it starts learning the new normal.
```

In a real application you would not simulate the errors: you compute them by comparing each
prediction with the true label when it arrives:

```python
y_pred = model.predict(x)
# ... later, when the true label y_true is known:
error = int(y_pred != y_true)
detector.update(value=error)
```

## Next steps

- Read the {doc}`user guide <user_guide>` to learn how detectors are structured, which one
  to choose and how to use them in production.
- Work through the {doc}`examples <examples>`, starting with the beginner ones.
- Browse the {doc}`API reference <api_reference>` for the full list of detectors and their
  parameters.
