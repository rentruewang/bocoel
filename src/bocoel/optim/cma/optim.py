# Copyright (c) BoCoEL Authors - All Rights Reserved

from collections import abc as cabc

import cma
import numpy as np

from bocoel.corpora import Index
from bocoel.optim.interfaces import IndexEvaluator, Optimizer
from bocoel.tasks import Task


class PyCMAOptimizer(Optimizer):
    """
    Todo: Documentation.

    CMA-ES
    """

    def __init__(
        self,
        index_eval: IndexEvaluator,
        index: Index,
        *,
        dims: int,
        samples: int,
        minimize: bool = True,
    ) -> None:
        self._es = cma.CMAEvolutionStrategy(dims * [0], 0.5)
        self._samples = samples
        self._minimize = minimize

        self._index_eval = index_eval
        self._index = index

    @property
    def task(self) -> Task:
        return Task.MINIMIZE if self._minimize else Task.MAXIMIZE

    def step(self) -> cabc.Mapping[int, float]:
        if self._es.stop():
            raise StopIteration

        solutions = np.array(self._es.ask(self._samples))

        indices = self._index.search(query=solutions).indices[..., 0]
        results = self._index_eval(indices)
        returns = {i: r for i, r in zip(indices, results)}

        evaluations = np.array(results) if self._minimize else -np.array(results)

        self._es.tell(solutions, evaluations)
        return returns
