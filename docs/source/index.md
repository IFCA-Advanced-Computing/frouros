# Welcome to Frouros

```{include} ../../README.md
:start-after: <!-- badges-start -->
:end-before: <!-- badges-end -->
```

Frouros is an open-source Python library for **drift detection** in machine learning systems.
It tells you when the data your model sees in production no longer looks like the data it was
trained on (*data drift*), or when the relationship the model learned stops holding
(*concept drift*), so that you know when to investigate, retrain or replace the model.

Frouros is framework-agnostic: detectors work on plain NumPy arrays, so they can sit next to a
scikit-learn, PyTorch, TensorFlow or any other model.

## Where to start

If you are new to Frouros, follow these pages in order:

1. {doc}`Installation <installation>`: install the library (one `pip` command).
2. {doc}`Getting started <getting_started>`: detect your first data drift and concept drift
   in a few lines of code, and learn how to read the results.
3. {doc}`User guide <user_guide>`: how detectors work, how to choose one for your problem,
   and practical advice for using them in a real pipeline.
4. {doc}`Examples <examples>`: complete notebooks, ordered from beginner to advanced.

Once you are familiar with the basics, the {doc}`concepts <concepts>` page covers the theory
behind drift detection, the {doc}`FAQ <faq>` answers common questions, and the
{doc}`API reference <api_reference>` documents every detector, callback and utility.

## A first taste

```python
import numpy as np
from frouros.detectors.data_drift import KSTest

rng = np.random.default_rng(seed=31)
X_ref = rng.normal(loc=0.0, scale=1.0, size=1000)  # data the model was trained on
X_new = rng.normal(loc=0.5, scale=1.0, size=1000)  # data seen in production

detector = KSTest()
detector.fit(X=X_ref)
result, _ = detector.compare(X=X_new)

if result.p_value <= 0.01:
    print("Data drift detected")
```

The {doc}`getting started <getting_started>` page explains every line of this snippet.

## What Frouros is, and what it is not

Frouros has a single purpose: **drift detection**. It does not do outlier or anomaly
detection, adversarial detection or model retraining. It provides the detection algorithms,
classical and recent, under one consistent API, and leaves it to you what to do when drift is
found.

## Citing Frouros

```{include} ../../README.md
:start-after: <!-- citation-start -->
:end-before: <!-- citation-end -->
```

## Acknowledgements

```{include} ../../README.md
:start-after: <!-- acknowledgements-start -->
:end-before: <!-- acknowledgements-end -->
```

```{toctree}
:maxdepth: 1
:hidden:

installation
getting_started
user_guide
examples
concepts
faq
api_reference
contribute
```
