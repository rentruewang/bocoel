# Copyright (c) BoCoEL Authors - All Rights Reserved

import collections
from collections import abc as cabc

import numpy as np
import pandas as pd

from bocoel.corpora import Index

from .columns.exams import ACC_AVG, ACC_MAX, ACC_MIN, ORIGINAL, STEP_IDX
from .interfaces import Exam
from .stats import Accumulation

__all__ = ["Examinator"]


class Examinator:
    """
    The examinator is responsible for launching exams.
    Examinators take in an index and results of an optimizer run,
    and return a DataFrame of scores for
    the accumulated history performance of the optimizer.
    """

    def __init__(self, exams: cabc.Mapping[str, Exam]) -> None:
        self.exams = exams

    def examine(
        self, index: Index, results: collections.OrderedDict[int, float]
    ) -> pd.DataFrame:
        """
        Perform the exams on the results.
        This method looks up results in the index and runs the exams on the results.

        Parameters:
            index: The index of the results.
            results: The results.

        Returns:
            The scores of the exams.

        Todo:
            Run the different exams in parallel.
            Currently the exams are run sequentially and can be slow.
        """

        scores = {k: v.run(index, results) for k, v in self.exams.items()}
        original = {
            STEP_IDX: list(range(len(results))),
            ORIGINAL: list(results.values()),
        }
        return pd.DataFrame.from_dict({**original, **scores})

    @classmethod
    def presets(cls) -> "Examinator":
        """
        Returns:
            The default examinator.
        """

        avg_acc = lambda arr: np.cumsum(arr) / np.arange(1, arr.size + 1)

        return cls(
            {
                ACC_MIN: Accumulation(np.minimum.accumulate),
                ACC_MAX: Accumulation(np.maximum.accumulate),
                ACC_AVG: Accumulation(avg_acc),
            }
        )
