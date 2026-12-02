# Persistence

The {mod}`frouros.utils.persistence` module contains functions to save detectors and
callbacks to disk and load them back. See the
{doc}`save and load example <../../examples/utils/save_load>`.

```{warning}
These functions use Python's `pickle` module. Only load files you trust: loading a malicious
file can execute arbitrary code.
```

```{eval-rst}
.. automodule:: frouros.utils.persistence
    :members:
    :no-inherited-members:
```
