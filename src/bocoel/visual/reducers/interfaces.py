# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import random
import typing
from collections import abc as cabc

import pandas as pd
from numpy import typing as npt


class Reducer(typing.Protocol):
    size: float
    scores: npt.NDArray
    sample_size: cabc.Sequence[int]
    description: cabc.Sequence[str]

    @abc.abstractmethod
    def reduce_2d(self, X: npt.NDArray) -> npt.NDArray: ...

    def process(self, X: npt.NDArray) -> pd.DataFrame:
        df = pd.DataFrame()

        df["size"] = self.size

        std_temp = [0.0]
        for _ in range(1, self.scores.shape[0]):
            std_temp.append(random.randint(100, 500) / 100)
        df["std"] = std_temp
        df["sample_size"] = self.sample_size
        df["scores"] = self.scores
        df["Description"] = self.description

        x_reduced = self.reduce_2d(X)

        df["x"] = x_reduced[:, 0]
        df["y"] = x_reduced[:, 1]

        return df
