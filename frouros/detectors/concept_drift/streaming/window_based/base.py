"""Base concept drift window based module."""

import abc
from typing import Any, Union

from frouros.detectors.concept_drift.streaming.base import (
    BaseConceptDriftStreaming,
    BaseConceptDriftStreamingConfig,
)


class BaseWindowConfig(BaseConceptDriftStreamingConfig):
    """Class representing a window based configuration class."""


class BaseWindow(BaseConceptDriftStreaming):
    """Abstract class representing a window based."""

    config_type: type[BaseWindowConfig] = BaseWindowConfig

    @abc.abstractmethod
    def _update(self, value: Union[int, float], **kwargs: Any) -> None:
        pass
