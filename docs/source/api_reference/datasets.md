# Datasets

The {mod}`frouros.datasets` module contains datasets that are useful to experiment with
drift detectors.

- {doc}`Real datasets <datasets/real>` are downloaded from the internet the first time they are
  used.
- {doc}`Synthetic datasets <datasets/synthetic>` are generated on the fly, with drift at known
  points, which makes them useful to check how a detector behaves.

```{toctree}
:maxdepth: 2

datasets/real
datasets/synthetic
```
