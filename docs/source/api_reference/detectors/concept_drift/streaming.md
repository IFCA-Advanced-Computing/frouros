# Streaming

The {mod}`frouros.detectors.concept_drift.streaming` module contains streaming concept drift
detection algorithms. Each detector has a matching `*Config` class with its parameters:

```python
detector = DDM(config=DDMConfig(warning_level=2.0, drift_level=3.0))
for error in errors:
    detector.update(value=error)
    if detector.status["drift"]:
        ...
        detector.reset()  # detectors keep reporting drift until they are reset
```

- **Change detection** detectors accept real-valued inputs and look for a change in their mean
  or distribution.
- **Statistical process control** detectors expect binary errors (`1` = wrong prediction,
  `0` = correct) and also provide a `warning` signal.
- **Window based** detectors compare recent and older windows of values. `STEPD` expects
  binary values, while `ADWIN`, `OptimisticADWIN` and `KSWIN` accept real values.

Every class listed here can also be imported directly from
{mod}`frouros.detectors.concept_drift`.

```{eval-rst}
.. automodule:: frouros.detectors.concept_drift.streaming
    :no-members:
    :no-inherited-members:
```

```{currentmodule} frouros.detectors.concept_drift.streaming
```

## Change Detection

```{eval-rst}
.. automodule:: frouros.detectors.concept_drift.streaming.change_detection
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    BOCD
    BOCDConfig
    CUSUM
    CUSUMConfig
    GeometricMovingAverage
    GeometricMovingAverageConfig
    PageHinkley
    PageHinkleyConfig
```

## Statistical Process Control

```{eval-rst}
.. automodule:: frouros.detectors.concept_drift.streaming.statistical_process_control
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    DDM
    DDMConfig
    ECDDWT
    ECDDWTConfig
    EDDM
    EDDMConfig
    HDDMA
    HDDMAConfig
    HDDMW
    HDDMWConfig
    RDDM
    RDDMConfig
```

## Window Based

```{eval-rst}
.. automodule:: frouros.detectors.concept_drift.streaming.window_based
    :no-members:
    :no-inherited-members:
```

```{eval-rst}
.. autosummary::
    :toctree: auto_generated/
    :template: class.md

    ADWIN
    ADWINConfig
    KSWIN
    KSWINConfig
    OptimisticADWIN
    OptimisticADWINConfig
    STEPD
    STEPDConfig
```
