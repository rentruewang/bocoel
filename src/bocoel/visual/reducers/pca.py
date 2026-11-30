# Copyright (c) BoCoEL Authors - All Rights Reserved

from collections import abc as cabc

import numpy as np
from numpy import random
from numpy import typing as npt
from sklearn import decomposition

from .interfaces import Reducer


class PCAReducer(Reducer):
    def __init__(
        self,
        scores: npt.ArrayLike = random.rand(100),
        size: float = 0.5,
        sample_size: npt.ArrayLike = np.arange(1, 101).tolist(),
        desc: cabc.Sequence[str] = (),
        algo: str = "PCA",
    ):
        self.scores = np.array(scores)
        self.size = size
        self.sample_size = np.array(sample_size).tolist()
        self._algo = algo
        self.description = (
            desc if desc else ["Fake prompt number {}".format(i) for i in range(1, 101)]
        )

    def reduce_2d(self, X: npt.NDArray) -> npt.NDArray:
        func = decomposition.PCA(n_components=2, svd_solver="full").fit_transform
        return func(X)
