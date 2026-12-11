"""Optimistic ADWIN (ADaptive WINdowing) module."""

import contextlib
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from typing import Any, Optional, Union

from frouros.callbacks.streaming.base import BaseCallbackStreaming
from frouros.detectors.concept_drift.streaming.window_based.adwin import (
    ADWINConfig,
    ADWINHistogram,
    BaseADWIN,
)


def _run_cut_check(
    snapshot: ADWINHistogram,
    delta: float,
    min_window_size: int,
) -> tuple[bool, ADWINHistogram]:
    """Run ADWIN cut detection on a snapshot histogram.

    :param snapshot: deep copy of the primary histogram
    :type snapshot: ADWINHistogram
    :param delta: confidence value
    :type delta: float
    :param min_window_size: minimum window size parameter
    :type min_window_size: int
    :return: tuple of (cut_detected, manipulated_snapshot)
    :rtype: tuple[bool, ADWINHistogram]
    """
    cut_detected = snapshot.detect_cuts(
        delta=delta,
        min_window_size=min_window_size,
        include_last_bucket_item=True,
    )
    return cut_detected, snapshot


class OptimisticADWINConfig(ADWINConfig):
    """Optimistic ADWIN [grulich2018scalable]_ configuration.

    :param clock: clock value (interval between cut-check launches when idle), defaults to 1
    :type clock: int
    :param delta: confidence value, defaults to 0.002
    :type delta: float
    :param m: controls the amount of memory used and the closeness of the cutpoints checked, defaults to 5
    :type m: int
    :param min_window_size: minimum numbers of instances per window to start looking for changes, defaults to 5
    :type min_window_size: int
    :param min_num_instances: minimum numbers of instances to start looking for changes, defaults to 10
    :type min_num_instances: int

    :References:

    .. [grulich2018scalable] Grulich, Philipp M., et al.
        "Scalable Detection of Concept Drifts on Data Streams with Parallel
        Adaptive Windowing." Proceedings of the 21st International Conference
        on Extending Database Technology (EDBT). 2018.
    """  # noqa: E501  # pylint: disable=line-too-long

    def __init__(  # noqa: D107
        self,
        clock: int = 1,
        delta: float = 0.002,
        m: int = 5,
        min_window_size: int = 5,
        min_num_instances: int = 10,
    ) -> None:
        super().__init__(
            clock=clock,
            delta=delta,
            m=m,
            min_window_size=min_window_size,
            min_num_instances=min_num_instances,
        )

    @property
    def clock(self) -> int:
        """Clock value property.

        :return: check interval in instances
        :rtype: int
        """
        return self._clock

    @clock.setter
    def clock(self, value: int) -> None:
        """Clock value setter.

        :param value: value to be set
        :type value: int
        :raises ValueError: Value error exception
        """
        if value < 1:
            raise ValueError("clock value must be greater than 0.")
        self._clock = value


class OptimisticADWIN(BaseADWIN):
    """Optimistic ADWIN [grulich2018scalable]_ detector.

    Decouples histogram maintenance from cut detection by performing cut checks
    asynchronously on a snapshot copy of the histogram while incoming values
    continue to update the primary histogram and a redo log. When a cut is
    detected, the primary histogram is rolled back to the trimmed snapshot and
    the redo log entries are replayed.

    :param config: configuration object of the detector, defaults to None. If None, the default configuration of :class:`OptimisticADWINConfig` is used.
    :type config: Optional[OptimisticADWINConfig]
    :param callbacks: callbacks, defaults to None
    :type callbacks: Optional[Union[BaseCallbackStreaming, list[BaseCallbackStreaming]]]

    :References:

    .. [grulich2018scalable] Grulich, Philipp M., et al.
        "Scalable Detection of Concept Drifts on Data Streams with Parallel
        Adaptive Windowing." Proceedings of the 21st International Conference
        on Extending Database Technology (EDBT). 2018.

    :Example:

    >>> from frouros.detectors.concept_drift import OptimisticADWIN
    >>> import numpy as np
    >>> np.random.seed(seed=31)
    >>> dist_a = np.random.normal(loc=0.2, scale=0.01, size=1000)
    >>> dist_b = np.random.normal(loc=0.8, scale=0.04, size=1000)
    >>> stream = np.concatenate((dist_a, dist_b))
    >>> detector = OptimisticADWIN()
    >>> for value in stream:
    ...     _ = detector.update(value=value)
    ...     if detector.drift:
    ...         print("Change detected")
    ...         break
    ... else:
    ...     detector.wait()
    ...     if detector.drift:
    ...         print("Change detected")
    Change detected
    """  # noqa: E501  # pylint: disable=line-too-long

    config_type = OptimisticADWINConfig

    def __init__(  # noqa: D107
        self,
        config: Optional[OptimisticADWINConfig] = None,
        callbacks: Optional[
            Union[BaseCallbackStreaming, list[BaseCallbackStreaming]]
        ] = None,
    ) -> None:
        super().__init__(
            config=config,
            callbacks=callbacks,
        )
        self._redo_log: list[float] = []
        self._executor: Optional[ThreadPoolExecutor] = None
        self._future: Optional[Future[tuple[bool, ADWINHistogram]]] = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1)
        return self._executor

    def _maybe_submit_task(self) -> None:
        opt_config: OptimisticADWINConfig = self.config  # type: ignore[assignment]
        if (
            self.num_instances % opt_config.clock == 0
            and self._histogram.width > opt_config.min_num_instances
        ):
            snapshot = self._histogram.copy()
            self._future = self._get_executor().submit(
                _run_cut_check,
                snapshot,
                opt_config.delta,
                opt_config.min_window_size,
            )

    def _apply_future_result(self) -> None:
        if self._future is None:
            return
        future = self._future
        self._future = None
        cut_detected, snapshot = future.result()
        if cut_detected:
            self.drift = True
            snapshot.num_max_buckets = max(
                self._histogram.num_max_buckets,
                snapshot.num_max_buckets,
            )
            self._histogram = snapshot
            for redo_value in self._redo_log:
                self._histogram.insert(value=redo_value)

    def _cancel_pending_task(self) -> None:
        if self._future is not None:
            self._future.cancel()
            with contextlib.suppress(CancelledError):
                self._future.result()
            self._future = None

    def _update(self, value: Union[int, float], **kwargs: Any) -> None:
        self.num_instances += 1
        value_float = float(value)

        if self._future is not None and self._future.done():
            self._apply_future_result()
            self._redo_log.clear()

        self._histogram.insert(value=value_float)

        if self._future is not None:
            self._redo_log.append(value_float)
        else:
            self._maybe_submit_task()

        self._sync_additional_vars()

    def wait(self) -> None:
        """Wait for any pending cut-check task and check remaining instances."""
        if self._future is not None:
            had_redo = len(self._redo_log) > 0
            self._apply_future_result()
            self._redo_log.clear()
            opt_config: OptimisticADWINConfig = self.config  # type: ignore[assignment]
            if (
                had_redo
                and self._histogram.width > opt_config.min_num_instances
                and self._histogram.detect_cuts(
                    delta=opt_config.delta,
                    min_window_size=opt_config.min_window_size,
                    include_last_bucket_item=True,
                )
            ):
                self.drift = True
            self._sync_additional_vars()

    def reset(self) -> None:
        """Reset method."""
        self._cancel_pending_task()
        self._redo_log.clear()
        super().reset()

    def close(self) -> None:
        """Shut down the background worker executor."""
        self._cancel_pending_task()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __getstate__(self) -> dict[str, Any]:
        """Return state for pickling after synchronizing pending tasks.

        :return: object state dictionary
        :rtype: dict[str, Any]
        """
        self.wait()
        state = self.__dict__.copy()
        state["_executor"] = None
        state["_future"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state from pickling.

        :param state: object state dictionary
        :type state: dict[str, Any]
        """
        self.__dict__.update(state)
        self._executor = None
        self._future = None

    def __del__(self) -> None:
        """Clean up executor threads on garbage collection."""
        if hasattr(self, "_executor") and self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
