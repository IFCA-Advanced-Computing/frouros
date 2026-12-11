# Choosing a detector

Frouros includes more than thirty detectors. This page helps you narrow them down to the few
that fit your problem.

## Step 1: data drift or concept drift?

**Do you get the true label (or target value) for your model's predictions, soon enough to
be useful?**

- **No** → you need a **data drift** detector. It monitors the model's inputs (or any other
  data, such as the model's embeddings or output scores) and needs no labels. Go to
  [step 2a](#step-2a-choosing-a-data-drift-detector).
- **Yes** → you can use a **concept drift** detector. It monitors the model's errors and
  tells you directly when performance degrades. Go to
  [step 2b](#step-2b-choosing-a-concept-drift-detector).

You can, and often should, use both: data drift detectors give an early signal before labels
arrive, while concept drift detectors confirm whether performance has actually been affected.

## Step 2a: choosing a data drift detector

Answer three questions:

1. **Batch or streaming?** Do you check data periodically, in batches (for example, all of
   yesterday's requests), or after every single input? Most applications work in batches.
   Streaming detectors are only needed if you must react after each new sample.
2. **Numerical or categorical?** Is the feature a number (age, price, pixel intensity,
   embedding value) or a category (country, product type)?
3. **Univariate or multivariate?** Do you want to test each feature separately, or all
   features together?
   - **Univariate** detectors tell you *which* feature drifted, and are fast and easy to
     interpret. They cannot see changes in the relationship between features.
   - **Multivariate** detectors can detect changes in the joint distribution, such as a change
     in the correlation between two features, and give a single answer for the whole input.
     They are a good fit for high-dimensional data such as images or text embeddings,
     usually after reducing dimensionality (see the
     {doc}`MNIST example <../examples/data_drift/MMD_advance>`).

### Recommended starting points

| Situation | Start with |
|-----------|------------|
| Tabular data, numerical features, checked in batches | {class}`KSTest <frouros.detectors.data_drift.batch.statistical_test.KSTest>` on each feature |
| Tabular data, categorical features, checked in batches | {class}`ChiSquareTest <frouros.detectors.data_drift.batch.statistical_test.ChiSquareTest>` on each feature |
| Several numerical features that should be tested together, or embeddings | {class}`MMD <frouros.detectors.data_drift.batch.distance_based.MMD>` with the {class}`PermutationTestDistanceBased <frouros.callbacks.batch.PermutationTestDistanceBased>` callback |
| You need a drift *score* to track over time, as is common in credit scoring | {class}`PSI <frouros.detectors.data_drift.batch.distance_based.PSI>` or {class}`JS <frouros.detectors.data_drift.batch.distance_based.JS>` |
| One numerical feature, checked after every sample | {class}`IncrementalKSTest <frouros.detectors.data_drift.streaming.statistical_test.IncrementalKSTest>` |
| Several numerical features, checked after every sample | {class}`MMDStreaming <frouros.detectors.data_drift.streaming.distance_based.MMD>` |

### All data drift detectors

**U** = univariate (1D input, one feature), **M** = multivariate (2D input).
**N** = numerical data, **C** = categorical data.

#### Batch, statistical tests

These return a `p_value`, so they give you a yes/no answer directly.

| Detector | Type | Data | Detects | Notes |
|----------|------|------|---------|-------|
| {class}`KSTest <frouros.detectors.data_drift.batch.statistical_test.KSTest>` | U | N | Any change in the distribution | Good general-purpose default. Most sensitive to changes near the centre of the distribution. |
| {class}`CVMTest <frouros.detectors.data_drift.batch.statistical_test.CVMTest>` | U | N | Any change in the distribution | Similar to KS, but uses the whole distribution rather than only the largest gap. |
| {class}`AndersonDarlingTest <frouros.detectors.data_drift.batch.statistical_test.AndersonDarlingTest>` | U | N | Any change in the distribution | Gives more weight to the tails than KS. SciPy caps the p-value to the range 0.001 to 0.25. |
| {class}`KuiperTest <frouros.detectors.data_drift.batch.statistical_test.KuiperTest>` | U | N | Any change in the distribution | Variant of KS that is equally sensitive in the tails and the centre. |
| {class}`BWSTest <frouros.detectors.data_drift.batch.statistical_test.BWSTest>` | U | N | Any change in the distribution | Baumgartner-Weiss-Schindler rank test. Often more powerful than KS. |
| {class}`MannWhitneyUTest <frouros.detectors.data_drift.batch.statistical_test.MannWhitneyUTest>` | U | N | Shift in location (median) | Does not detect changes in spread. |
| {class}`WelchTTest <frouros.detectors.data_drift.batch.statistical_test.WelchTTest>` | U | N | Shift in the mean | Does not detect changes in spread or shape. Best for roughly normal data. |
| {class}`ChiSquareTest <frouros.detectors.data_drift.batch.statistical_test.ChiSquareTest>` | U | C | Change in category frequencies | The only detector for categorical data. |

#### Batch, distance-based

These return a `distance`. Attach
{class}`PermutationTestDistanceBased <frouros.callbacks.batch.PermutationTestDistanceBased>` to get
a p-value.

| Detector | Type | Data | Notes |
|----------|------|------|-------|
| {class}`MMD <frouros.detectors.data_drift.batch.distance_based.MMD>` | M | N | Maximum Mean Discrepancy. Kernel-based, works in many dimensions. The default RBF kernel uses `sigma=1.0`, so scale your features first or choose `sigma` with the median heuristic (see {doc}`practical_guide`). |
| {class}`BhattacharyyaDistance <frouros.detectors.data_drift.batch.distance_based.BhattacharyyaDistance>` | M | N | Histogram-based, with `num_bins` bins per dimension. The number of cells grows as `num_bins ** n_features`, so only use it with a few features. |
| {class}`EMD <frouros.detectors.data_drift.batch.distance_based.EMD>` | U | N | Earth Mover's (Wasserstein) distance. Expressed in the units of the feature, so it is easy to interpret. |
| {class}`EnergyDistance <frouros.detectors.data_drift.batch.distance_based.EnergyDistance>` | U | N | No binning required. |
| {class}`PSI <frouros.detectors.data_drift.batch.distance_based.PSI>` | U | N | Population Stability Index. Widely used in finance. Histogram-based (`num_bins`). |
| {class}`JS <frouros.detectors.data_drift.batch.distance_based.JS>` | U | N | Jensen-Shannon distance. Symmetric and bounded. Histogram-based (`num_bins`). |
| {class}`KL <frouros.detectors.data_drift.batch.distance_based.KL>` | U | N | Kullback-Leibler divergence. Not symmetric. Histogram-based (`num_bins`). |
| {class}`HellingerDistance <frouros.detectors.data_drift.batch.distance_based.HellingerDistance>` | U | N | Bounded between 0 and 1. Histogram-based (`num_bins`). |
| {class}`HINormalizedComplement <frouros.detectors.data_drift.batch.distance_based.HINormalizedComplement>` | U | N | Complement of the normalised histogram intersection. Bounded between 0 and 1. Histogram-based (`num_bins`). |

#### Streaming

These keep a sliding window of the last `window_size` samples and compare it with the
reference data after each `update`.

| Detector | Type | Data | Returns |
|----------|------|------|---------|
| {class}`IncrementalKSTest <frouros.detectors.data_drift.streaming.statistical_test.IncrementalKSTest>` | U | N | `statistic` and `p_value` |
| {class}`MMDStreaming <frouros.detectors.data_drift.streaming.distance_based.MMD>` | M | N | `distance` |

## Step 2b: choosing a concept drift detector

All concept drift detectors in Frouros are streaming: you call `update` once per prediction.
The main difference between them is **what value you feed them**.

### Detectors for binary errors

Feed `1` when the prediction was wrong and `0` when it was right. These are the natural
choice for **classification** models.

| Detector | Warning signal | Notes |
|----------|:--------------:|-------|
| {class}`DDM <frouros.detectors.concept_drift.streaming.statistical_process_control.DDM>` | ✔ | Drift Detection Method. The classic, simple baseline. Good at detecting abrupt changes. |
| {class}`EDDM <frouros.detectors.concept_drift.streaming.statistical_process_control.EDDM>` | ✔ | Early DDM. Watches the distance between errors. Better than DDM at gradual changes. |
| {class}`RDDM <frouros.detectors.concept_drift.streaming.statistical_process_control.RDDM>` | ✔ | Reactive DDM. Periodically discards old data so it stays responsive in long streams. |
| {class}`HDDMA <frouros.detectors.concept_drift.streaming.statistical_process_control.HDDMA>` | ✔ | Uses Hoeffding bounds on moving averages. Suited to abrupt changes. |
| {class}`HDDMW <frouros.detectors.concept_drift.streaming.statistical_process_control.HDDMW>` | ✔ | Uses Hoeffding bounds on weighted moving averages. Suited to gradual changes. |
| {class}`ECDDWT <frouros.detectors.concept_drift.streaming.statistical_process_control.ECDDWT>` | ✔ | Uses an exponentially weighted moving average (EWMA) chart. |
| {class}`STEPD <frouros.detectors.concept_drift.streaming.window_based.STEPD>` | | Compares the accuracy of a recent window with the overall accuracy. |

### Detectors for real-valued metrics

These accept any numeric value, such as the absolute or squared error of a **regression**
model, a loss value or a confidence score. They also work with binary errors.

| Detector | Notes |
|----------|-------|
| {class}`ADWIN <frouros.detectors.concept_drift.streaming.window_based.ADWIN>` | Adaptive windowing. Automatically adjusts the window size. Values must be non-negative. A popular, robust choice. |
| {class}`OptimisticADWIN <frouros.detectors.concept_drift.streaming.window_based.OptimisticADWIN>` | Parallel optimistic variant of ADWIN that decouples histogram updates from asynchronous cut detection with rollback and redo logging. Values must be non-negative. |
| {class}`KSWIN <frouros.detectors.concept_drift.streaming.window_based.KSWIN>` | Runs a Kolmogorov-Smirnov test between a recent window and an older one. |
| {class}`PageHinkley <frouros.detectors.concept_drift.streaming.change_detection.PageHinkley>` | Detects a change in the mean of the stream. |
| {class}`CUSUM <frouros.detectors.concept_drift.streaming.change_detection.CUSUM>` | Cumulative sum control chart. Detects a change in the mean of the stream. |
| {class}`GeometricMovingAverage <frouros.detectors.concept_drift.streaming.change_detection.GeometricMovingAverage>` | Geometric moving average control chart. |
| {class}`BOCD <frouros.detectors.concept_drift.streaming.change_detection.BOCD>` | Bayesian online changepoint detection. Estimates the probability that a change has just occurred. |

### Where to start

- **Classification:** start with `DDM`, which is easy to understand and has a warning signal.
  Try `EDDM` or `HDDMW` if changes in your data tend to be gradual.
- **Regression, or any other metric:** start with `ADWIN` or `PageHinkley`.

Every concept drift detector has parameters that trade sensitivity (detecting drift quickly)
against false alarms. Always try them on historical data before using them in production. See
{doc}`practical_guide`.
