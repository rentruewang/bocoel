# Copyright (c) BoCoEL Authors - All Rights Reserved

import collections
import dataclasses as dcls
from collections import abc as cabc

import numpy as np
import structlog
from numpy import typing as npt

from bocoel.common import StrEnum
from bocoel.corpora import Index

from .interfaces import Exam

LOGGER = structlog.get_logger()

__all__ = ["AccType", "Accumulation"]


class AccType(StrEnum):
    """
    Accumulation type.
    """

    MIN = "MINIMUM"
    "Minimum value accumulation."

    MAX = "MAXIMUM"
    "Maximum value accumulation."

    AVG = "AVERAGE"
    "Average value accumulation."


@dcls.dataclass(frozen=True)
class Accumulation(Exam):
    """
    Accumulation is an exam designed to evaluate the min / max / avg of the history.
    """

    acc_func: cabc.Callable[[npt.NDArray], npt.NDArray]
    """
    The function for accumulation.
    """

    def _run(
        self, index: Index, results: collections.OrderedDict[int, float]
    ) -> npt.NDArray:
        LOGGER.info("Running Accumulation exam", num_results=len(results))

        _ = index

        values = np.array(list(results.values()))
        return self._acc(values, self.acc_func)

    @staticmethod
    def _acc(
        array: npt.NDArray, accumulate: cabc.Callable[[npt.NDArray], npt.NDArray]
    ) -> npt.NDArray:
        """
        Accumulate the array using the given function.

        Parameters:
            array: The array to accumulate.
            accumulate: The accumulation function to use.

        Returns:
            The accumulated array.

        Raises:
            ValueError: If the array is not 1D.
        """

        _check_dim(array, 1)
        result = accumulate(array)
        _check_dim(result, 1)
        return result


def _check_dim(array: npt.NDArray, /, ndim: int) -> None:
    if array.ndim != ndim:
        raise ValueError(f"Expected {ndim}D array, got {array.ndim}D")
