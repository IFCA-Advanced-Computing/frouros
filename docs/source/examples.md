# Examples

The examples are Jupyter notebooks that you can read here or download and run yourself. Each
one starts with a box that gives its level, what you will learn and what it requires. Most
examples only need scikit-learn and matplotlib, which you can install with
`pip install "frouros[notebooks]"` (see {doc}`installation <installation>`).

If you are new to Frouros, read {doc}`getting started <getting_started>` first, then follow
the examples in the order suggested below.

## Suggested learning path

| Level | Example | Topic |
|-------|---------|-------|
| Beginner | {doc}`Univariate data drift detection <examples/data_drift/univariate_detector>` | One `KSTest` per feature on a tabular dataset |
| Beginner | {doc}`Multivariate data drift detection <examples/data_drift/multivariate_detector>` | One `MMD` detector for all features |
| Beginner | {doc}`Data drift between two distributions <examples/data_drift/MMD_simple>` | MMD with a permutation test, and the kernel bandwidth |
| Beginner | {doc}`Concept drift on a real dataset <examples/concept_drift/DDM_simple>` | Feeding a classifier's errors to `DDM` |
| Beginner | {doc}`Save and load a detector <examples/utils/save_load>` | Persisting a fitted detector |
| Intermediate | {doc}`Monitoring a tabular model <examples/data_drift/tabular_monitoring>` | Numerical and categorical features, multiple testing, multivariate tests, size of a change |
| Intermediate | {doc}`Streaming data drift detection <examples/data_drift/streaming_detectors>` | `IncrementalKSTest`, `MMDStreaming` and choosing a threshold |
| Intermediate | {doc}`Concept drift in a regression model <examples/concept_drift/regression_retraining>` | `PageHinkley`, callbacks, and a retrain-and-reset loop |
| Intermediate | {doc}`Concept drift with DDM: warm-up and visualisation <examples/concept_drift/DDM_advance>` | Warm-up, warning and drift signals, prequential error |
| Advanced | {doc}`Data drift in images <examples/data_drift/MMD_advance>` | MMD on autoencoder embeddings of MNIST, with PyTorch |

## All examples by topic

```{toctree}
:maxdepth: 2

examples/data_drift
examples/concept_drift
examples/utils
```
