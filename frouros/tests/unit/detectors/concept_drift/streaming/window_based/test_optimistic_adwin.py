"""Test Optimistic ADWIN."""

import threading
from collections import deque
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from frouros.callbacks import HistoryConceptDrift
from frouros.detectors.concept_drift import OptimisticADWIN, OptimisticADWINConfig
from frouros.detectors.concept_drift.streaming.window_based.adwin import (
    ADWINHistogram,
    Bucket,
)
from frouros.detectors.concept_drift.streaming.window_based.optimistic_adwin import (
    _run_cut_check,
)
from frouros.utils import load, save


def test_optimistic_adwin_config_defaults() -> None:
    """Test default OptimisticADWINConfig values."""
    config = OptimisticADWINConfig()
    assert config.clock == 1
    assert config.delta == 0.002
    assert config.m == 5
    assert config.min_window_size == 5
    assert config.min_num_instances == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"clock": 0},
        {"clock": -1},
        {"delta": 0.0},
        {"delta": 1.0},
        {"delta": -0.5},
        {"m": 0},
        {"min_window_size": 0},
        {"min_num_instances": 0},
    ],
)
def test_optimistic_adwin_config_invalid(kwargs: dict[str, Any]) -> None:
    """Test OptimisticADWINConfig validation errors.

    :param kwargs: invalid config arguments
    :type kwargs: dict[str, Any]
    """
    with pytest.raises(ValueError):
        OptimisticADWINConfig(**kwargs)


def test_histogram_copy_and_reset() -> None:
    """Test ADWINHistogram copy independence, reset, and negative total error."""
    histogram = ADWINHistogram(m=5)
    for val in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        histogram.insert(value=val)

    copied = histogram.copy()
    assert copied.width == histogram.width
    assert np.isclose(copied.total, histogram.total)
    assert copied.num_buckets == histogram.num_buckets

    copied.insert(value=0.9)
    copied.delete_bucket()
    assert copied.width != histogram.width

    histogram.reset()
    assert histogram.width == 0
    assert histogram.total == 0.0
    assert histogram.variance == 0.0
    assert histogram.num_buckets == 0
    assert histogram.num_max_buckets == 0

    with pytest.raises(ValueError):
        histogram.insert(value=-1.0)


def test_optimistic_adwin_no_drift() -> None:
    """Test OptimisticADWIN does not detect drift on a stationary stream."""
    np.random.seed(seed=31)
    stream = np.random.normal(loc=0.5, scale=0.01, size=200)
    detector = OptimisticADWIN()
    try:
        for val in stream:
            detector.update(value=val)
        detector.wait()
        assert not detector.drift
        assert detector.width == 200
        assert detector.num_instances == 200
    finally:
        detector.close()


def test_optimistic_adwin_detects_drift_and_resets() -> None:
    """Test OptimisticADWIN detects abrupt drift and resets cleanly."""
    np.random.seed(seed=31)
    dist_a = np.random.normal(loc=0.1, scale=0.01, size=500)
    dist_b = np.random.normal(loc=0.9, scale=0.01, size=500)
    stream = np.concatenate((dist_a, dist_b))

    detector = OptimisticADWIN()
    try:
        for val in stream:
            detector.update(value=val)
        detector.wait()
        assert detector.drift
        assert detector.width < 600

        detector.reset()
        assert not detector.drift
        assert detector.width == 0
        assert detector.num_instances == 0
        assert detector.total == 0.0

        for val in np.random.normal(loc=0.5, scale=0.01, size=100):
            detector.update(value=val)
        detector.wait()
        assert not detector.drift
    finally:
        detector.close()


def test_optimistic_adwin_rollback_and_redo_replay() -> None:
    """Test rollback and redo log replay when a background cut check finds a cut."""
    started = threading.Event()
    release = threading.Event()
    captured_snapshots: list[ADWINHistogram] = []

    def gated_cut_check(
        snapshot: ADWINHistogram,
        delta: float,
        min_window_size: int,
    ) -> tuple[bool, ADWINHistogram]:
        started.set()
        release.wait(timeout=5.0)
        cut_detected, trimmed = _run_cut_check(
            snapshot=snapshot,
            delta=delta,
            min_window_size=min_window_size,
        )
        captured_snapshots.append(trimmed.copy())
        return cut_detected, trimmed

    detector = OptimisticADWIN(
        config=OptimisticADWINConfig(
            clock=1,
            delta=0.1,
            min_num_instances=65,
        )
    )
    try:
        # Insert 50 low values + 15 high values (below min_num_instances=65)
        for _ in range(50):
            detector.update(value=0.0)
        for _ in range(15):
            detector.update(value=1.0)
        assert not detector.drift

        with patch(
            "frouros.detectors.concept_drift.streaming.window_based."
            "optimistic_adwin._run_cut_check",
            side_effect=gated_cut_check,
        ):
            # Step 66 triggers gated cut check on snapshot (50 zeros + 16 ones)
            detector.update(value=1.0)
            assert started.wait(timeout=5.0)

            # While worker is blocked, feed 4 more values into redo log
            redo_values = [0.8, 0.8, 0.8, 0.8]
            for val in redo_values:
                detector.update(value=val)
            assert len(detector._redo_log) == 4
            assert not detector.drift

            # Release worker; wait for future completion
            release.set()
            assert detector._future is not None
            detector._future.result(timeout=5.0)

            # Next update applies rollback + redo replay + new value
            detector.update(value=0.8)
            assert detector.drift
            expected = captured_snapshots[-1].copy()
            for rv in [*redo_values, 0.8]:
                expected.insert(value=rv)
            assert detector.width == expected.width
            assert np.isclose(detector.total, expected.total)
    finally:
        release.set()
        detector.close()


def test_optimistic_adwin_no_cut_clears_redo_log() -> None:
    """Test redo log is cleared without rollback when no cut is detected."""
    started = threading.Event()
    release = threading.Event()

    def gated_no_cut(
        snapshot: ADWINHistogram,
        delta: float,
        min_window_size: int,
    ) -> tuple[bool, ADWINHistogram]:
        started.set()
        release.wait(timeout=5.0)
        return _run_cut_check(
            snapshot=snapshot,
            delta=delta,
            min_window_size=min_window_size,
        )

    detector = OptimisticADWIN(
        config=OptimisticADWINConfig(clock=1, min_num_instances=10)
    )
    try:
        with patch(
            "frouros.detectors.concept_drift.streaming.window_based."
            "optimistic_adwin._run_cut_check",
            side_effect=gated_no_cut,
        ):
            for _ in range(11):
                detector.update(value=0.5)
            assert started.wait(timeout=5.0)

            for _ in range(5):
                detector.update(value=0.5)
            assert len(detector._redo_log) == 5

            release.set()
            assert detector._future is not None
            detector._future.result(timeout=5.0)

            detector.update(value=0.5)
            assert not detector.drift
            assert len(detector._redo_log) == 0
            assert detector.width == 17
    finally:
        release.set()
        detector.close()


def test_optimistic_adwin_reset_while_pending() -> None:
    """Test reset cancels/drains pending background tasks cleanly."""
    started = threading.Event()
    release = threading.Event()

    def gated_task(
        snapshot: ADWINHistogram,
        delta: float,
        min_window_size: int,
    ) -> tuple[bool, ADWINHistogram]:
        started.set()
        release.wait(timeout=5.0)
        return True, snapshot

    detector = OptimisticADWIN(
        config=OptimisticADWINConfig(clock=1, min_num_instances=10)
    )
    try:
        with patch(
            "frouros.detectors.concept_drift.streaming.window_based."
            "optimistic_adwin._run_cut_check",
            side_effect=gated_task,
        ):
            for _ in range(11):
                detector.update(value=0.5)
            assert started.wait(timeout=5.0)
            detector.update(value=0.5)
            assert len(detector._redo_log) == 1

            timer = threading.Timer(0.05, release.set)
            timer.start()
            detector.reset()
            timer.join()

            assert not detector.drift
            assert detector.width == 0
            assert detector.num_instances == 0
            assert len(detector._redo_log) == 0
    finally:
        release.set()
        detector.close()


def test_optimistic_adwin_wait_checks_remaining_redo() -> None:
    """Test wait() checks instances accumulated in redo log after snapshot."""
    started = threading.Event()
    release = threading.Event()

    def gated_task(
        snapshot: ADWINHistogram,
        delta: float,
        min_window_size: int,
    ) -> tuple[bool, ADWINHistogram]:
        started.set()
        release.wait(timeout=5.0)
        return _run_cut_check(
            snapshot=snapshot,
            delta=delta,
            min_window_size=min_window_size,
        )

    detector = OptimisticADWIN(
        config=OptimisticADWINConfig(clock=1, delta=0.1, min_num_instances=49)
    )
    try:
        with patch(
            "frouros.detectors.concept_drift.streaming.window_based."
            "optimistic_adwin._run_cut_check",
            side_effect=gated_task,
        ):
            for _ in range(50):
                detector.update(value=0.0)
            assert started.wait(timeout=5.0)

            for _ in range(30):
                detector.update(value=1.0)

            release.set()
            detector.wait()
            assert detector.drift
    finally:
        release.set()
        detector.close()


def test_optimistic_adwin_close_reopen_and_persistence(tmp_path: Any) -> None:
    """Test close, lazy reopen, and pickle persistence.

    :param tmp_path: pytest temporary directory fixture
    :type tmp_path: Any
    """
    detector = OptimisticADWIN(callbacks=[HistoryConceptDrift(name="history")])
    for val in [0.1] * 80:
        logs = detector.update(value=val)
    assert "history" in logs
    assert logs["history"]["width"][-1] == 80

    detector.close()
    assert detector._executor is None

    # Calling update again lazily recreates executor
    detector.update(value=0.1)
    assert detector.width == 81

    pkl_path = tmp_path / "optimistic_adwin.pkl"
    save(obj=detector, filename=str(pkl_path))
    loaded = load(filename=str(pkl_path))
    assert isinstance(loaded, OptimisticADWIN)
    try:
        for _ in range(80):
            loaded.update(value=0.9)
        loaded.wait()
        assert loaded.drift
    finally:
        loaded.close()
        detector.close()


def test_optimistic_adwin_properties_and_errors() -> None:
    """Test ADWIN property getters and validation setters."""
    detector = OptimisticADWIN()
    try:
        detector.update(value=1.0)
        assert isinstance(detector.buckets, deque)
        assert detector.total == 1.0
        assert detector.variance == 0.0
        assert detector.variance_window == 0.0
        assert detector.width == 1
        assert detector.num_buckets == 1
        assert detector.num_max_buckets == 1

        detector.buckets = deque([Bucket(m=5)])
        detector.total = 2.0
        detector.variance = 0.5
        detector.width = 2
        detector.num_buckets = 1
        detector.num_max_buckets = 2

        with pytest.raises(TypeError):
            detector.buckets = []  # type: ignore[assignment]
        with pytest.raises(ValueError):
            detector.total = -1.0
        with pytest.raises(ValueError):
            detector.width = -1
        with pytest.raises(ValueError):
            detector.num_buckets = -1
        with pytest.raises(ValueError):
            detector.num_max_buckets = -1
    finally:
        detector.close()
