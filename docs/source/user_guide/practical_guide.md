# Using detectors in practice

Running a detector is easy. Getting answers you can trust in a real system takes a few more
decisions. This page collects practical advice for those decisions.

## Choosing the reference data

Data drift detectors compare new data with a **reference** sample, so the reference defines
what "normal" means.

- **Use data the model is known to work well on.** The natural choice is a held-out part of
  the training data, or a period of production data during which the model was validated.
- **Do not use the exact samples the model was trained on** if you can avoid it. Keep part of
  your data aside for the detector, as the examples do.
- **Apply the same preprocessing** to the reference and test data. If the model receives
  scaled or encoded features, monitor the same scaled or encoded features.
- **Update the reference when you retrain the model.** After retraining on recent data, call
  `fit` again with data that represents the new model's training distribution.

## How many samples?

Statistical power, the ability to detect a real change, grows with the number of samples.

- With **too few samples** (a few dozen), only large changes are detected.
- With **very many samples** (hundreds of thousands), tests become so sensitive that tiny,
  harmless changes produce very small p-values.

A few hundred to a few thousand samples per comparison is a reasonable range for most tabular
problems. If you have a lot of data, compare a random subsample, or complement the p-value
with a distance (such as `EMD` or `PSI`) that tells you how *large* the change is, and only
act on changes that are both significant and large enough to matter.

The cost of some detectors grows quickly with the sample size. `MMD` is quadratic in the
number of samples. Use its `chunk_size` parameter to limit memory use, and keep
`num_permutations` moderate (a few hundred to a few thousand) when using the permutation test.

## Choosing a significance level

The significance level `alpha` is the false alarm rate you are willing to accept for a single
test: with `alpha = 0.01`, about 1 in 100 comparisons between samples that really come from
the same distribution will still be flagged as drift.

- `alpha = 0.05` is common in statistics, but in monitoring it produces frequent false alarms.
- `alpha = 0.01` or lower is usually a better starting point for automated monitoring.

Choose `alpha` before looking at the results, and keep it fixed.

## Testing many features: multiple comparisons

If you run a univariate test on each of 50 features with `alpha = 0.01`, the chance that *at
least one* of them raises a false alarm is about 40%, even when nothing has changed. To
control this, correct the significance level for the number of tests. The simplest correction
is **Bonferroni**: divide `alpha` by the number of features.

```python
import numpy as np
from frouros.detectors.data_drift import KSTest

alpha = 0.01
n_features = X_ref.shape[1]
alpha_corrected = alpha / n_features  # Bonferroni correction

drifted_features = []
for i in range(n_features):
    detector = KSTest()
    detector.fit(X=X_ref[:, i])
    result, _ = detector.compare(X=X_test[:, i])
    if result.p_value <= alpha_corrected:
        drifted_features.append(i)
```

Bonferroni is conservative. Less conservative alternatives, such as the Holm or
Benjamini-Hochberg procedures, are available in
[statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html).
Alternatively, use a single multivariate detector such as `MMD`, which runs one test for all
features. The {doc}`tabular monitoring example <../examples/data_drift/tabular_monitoring>`
shows both approaches.

## Choosing the kernel bandwidth for MMD

`MMD` uses a radial basis function (RBF) kernel with a bandwidth `sigma`, which is `1.0` by
default. The right value depends on the scale of your data. If features are in very different
units, or much larger or smaller than 1, the default can make MMD almost blind to drift.

Two common options:

1. **Standardise the features** (for example, with scikit-learn's `StandardScaler` fitted on
   the reference data) and keep the default `sigma`.
2. **Use the median heuristic**: set `sigma` to the median distance between pairs of
   reference samples.

```python
from functools import partial

from scipy.spatial.distance import pdist

from frouros.detectors.data_drift import MMD
from frouros.utils.kernels import rbf_kernel

sigma = np.median(pdist(X_ref, metric="euclidean"))
detector = MMD(kernel=partial(rbf_kernel, sigma=sigma))
```

Compute `sigma` from the reference data only, not from the test data, because in production
you do not have the test data in advance.

## Tuning concept drift detectors

Concept drift detectors trade **detection delay** (how many samples pass before a real change
is detected) against **false alarms**. Their parameters, such as `warning_level` and
`drift_level` in `DDM`, or `delta` in `ADWIN`, control this trade-off.

- **Replay historical data.** Run the detector over a period of historical predictions and
  errors, and check how often it raises an alarm when nothing important happened.
- **Use a warm-up period.** Detectors need some samples to learn the normal error rate. The
  `min_num_instances` parameter of the statistical process control detectors sets how many
  samples to see before raising any alarm. You can also feed the detector predictions on a
  validation set before going live, as the
  {doc}`DDM example <../examples/concept_drift/DDM_advance>` does.
- **Use the warning signal.** Where it is available, start collecting recent labelled data
  when `warning` is raised, so you can retrain quickly if `drift` follows.
- **Remember to reset.** A detector keeps reporting drift until you call `reset()`.

## What to do when drift is detected

Detecting drift is the start of an investigation, not the end of one. A typical response:

1. **Check whether performance is affected.** Data drift does not always hurt the model. A
   feature the model barely uses can drift without consequences. If labels are available,
   check the model's recent accuracy or error.
2. **Find the cause.** Univariate detectors tell you which features changed. Look for
   upstream causes: a broken data pipeline, a change in units or encoding, a new user
   population, seasonality.
3. **Fix data problems at the source.** If the drift comes from a bug, such as a sensor
   failure or a changed schema, retraining the model on bad data makes things worse.
4. **Retrain if the change is real and lasting.** Retrain on recent data, then re-fit (data
   drift) or reset (concept drift) the detectors.

## Running detectors on a schedule

In production, drift detection usually runs as a periodic job, separate from the model
server:

1. When the model is trained, fit the data drift detectors on the reference data and
   {doc}`save them <core_api>` alongside the model.
2. A scheduled job (for example, a cron job or a step in your workflow orchestrator) loads the
   detectors, collects the inputs received since the last run, calls `compare`, and records or
   reports the results.
3. For concept drift, keep the detector in the service that receives the true labels, call
   `update` for each one, and save the detector's state regularly so that it survives
   restarts.
