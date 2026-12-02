# Installation

`frouros` supports Python 3.11 to 3.14 on Linux, macOS and Windows.

```{tip}
We recommend installing `frouros` inside a
[virtual environment](https://docs.python.org/3/tutorial/venv.html):

    python3 -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

## From PyPI (recommended)

`frouros` releases are published on [PyPI](https://pypi.org/project/frouros/):

```{code-block} bash
pip install frouros
```

This installs the library and its core dependencies (NumPy, SciPy and a few small
utilities). That is all you need to use any detector.

## Optional extras

Some parts of the documentation need additional packages. They are available as optional
*extras*:

| Extra | Installs | Use it when |
|-------|----------|-------------|
| `notebooks` | scikit-learn, PyTorch, torchvision, ipywidgets | You want to run the {doc}`example notebooks <examples>` |
| `docs` | Sphinx and its plugins, and scikit-learn to run the examples | You want to build this documentation locally |
| `dev` | Everything above, plus test and lint tools | You want to {doc}`contribute <contribute>` to Frouros |

For example, to run the examples:

```{code-block} bash
pip install "frouros[notebooks]"
```

```{note}
Most examples only need scikit-learn. PyTorch is only used by the
{doc}`MNIST example <examples/data_drift/MMD_advance>`. If you do not want to install it,
`pip install frouros scikit-learn matplotlib` is enough for the other examples.
```

## From GitHub

The latest, unreleased changes on the `main` branch can be installed directly from GitHub:

```{code-block} bash
pip install git+https://github.com/IFCA-Advanced-Computing/frouros.git
```

## Check the installation

```{code-block} bash
python -c "import frouros; print(frouros.__version__)"
```

You are ready to go. Continue with {doc}`getting started <getting_started>`.
