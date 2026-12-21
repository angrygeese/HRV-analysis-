"""Implements thresholds and intervals to validate values."""

import operator
from collections.abc import Callable
from dataclasses import InitVar, dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

THRESHOLD_FUNCS: pd.Series = pd.Series(
    data=(operator.gt, operator.ge, operator.lt, operator.le),
    index=(">", ">=", "<", "<="),
    dtype=object,
)

SignFunc = Callable[[float | np.float64, float | np.float64], bool]


@dataclass(init=False)
class Threshold:
    """Creates threshold by bounding threshold value to comparative function."""

    threshold_value: float | np.float64
    _sign: SignFunc = field(repr=False)

    def __init__(self, threshold_value: float | np.float64, sign: SignFunc) -> None:
        """Bounds threshold value to comparative function.

        Args:
            threshold_value: Value to set as the threshold.
            sign: Comparison function from the `operator` module. Must be one of the functions
            listed in the `THRESHOLD_FUNCS` constant.
        """
        self.threshold_value = threshold_value
        self.sign = sign

    @property
    def sign(self) -> SignFunc:
        """Comparison function used to evaluate the threshold."""
        return self._sign

    @sign.setter
    def sign(self, sign: SignFunc) -> None:
        if sign not in THRESHOLD_FUNCS.array:
            raise ValueError(
            f"""Incorrect sign: sign must be one of the following comparison functions
            from the `operator` module:
            {THRESHOLD_FUNCS.to_string(index=False)}
            """
            )
        self._sign = sign

    def validate(self, value: float | np.float64) -> bool:
        """Validates that the value meets the threshold."""
        return self.sign(value, self.threshold_value)


@dataclass
class Interval:
    """Creates interval from two thresholds."""

    endpoint_1: InitVar[Threshold]
    endpoint_2: InitVar[Threshold]

    def __post_init__(self, endpoint_1: Threshold, endpoint_2: Threshold) -> None:
        """Sorts thresholds according to threshold value into lower and upper endpoints.

        Args:
            endpoint_1: threshold representing one of the endpoints of the interval.
            endpoint_2: threshold representing the other endpoint of the interval.
        """
        self.endpoint_lower, self.endpoint_upper = sorted(
            (endpoint_1, endpoint_2),
            key=lambda threshold: threshold.threshold_value
        )

    @property
    def endpoint_lower(self) -> Threshold:
        """Threshold with the least threshold value."""
        return self._endpoint_lower

    @endpoint_lower.setter
    def endpoint_lower(self, threshold: Threshold) -> None:
        if threshold.sign not in THRESHOLD_FUNCS[[">", ">="]].array:
            raise ValueError(
                "Incorrect innerval: value must be considered greater than or equal to " \
                "lower endpoint."
            )
        self._endpoint_lower = threshold

    @property
    def endpoint_upper(self) -> Threshold:
        """Threshold with the greatest threshold value."""
        return self._endpoint_upper

    @endpoint_upper.setter
    def endpoint_upper(self, threshold: Threshold) -> None:
        if threshold.sign not in THRESHOLD_FUNCS[["<", "<="]].array:
            raise ValueError(
                "Incorrect innerval: value must be considered lesser than or equal to " \
                "upper endpoint."
            )
        self._endpoint_upper = threshold

    def validate(self, value: float | np.float64) -> bool:
        """Validates that the value falls within the interval."""
        return all(
            (
                self.endpoint_lower.validate(value),
                self.endpoint_upper.validate(value),
            )
        )


@dataclass(init=False)
class Thresholds:
    """Creates series of thresholds/intervals."""

    thresholds: tuple[Threshold | Interval, ...]

    def __init__(self, *thresholds: Threshold | Interval) -> None:
        """Combines several thresholds/intervals into list.

        Args:
            thresholds: any number of valid thresholds/intervals.
        """
        self.thresholds = thresholds

    def __iter__(self) -> Iterator:
        """Allows iteration over all thresholds/intervals."""
        return iter(self.thresholds)

    def validate(self, value: float | np.float64) -> list[bool]:
        """Validates whether the value meets each thresholds or falls within each intervals.

        Args:
            value: The value to validate.

        Returns:
            list: boolean mask indicating whether the value meets each threshold or falls within
            each interval.
        """
        return [
            threshold.validate(value) for threshold in self
        ]
