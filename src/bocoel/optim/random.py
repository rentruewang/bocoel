# Copyright (c) BoCoEL Authors - All Rights Reserved

import random
from collections import abc as cabc

import structlog

from bocoel.corpora import Index
from bocoel.optim.interfaces import IndexEvaluator, Optimizer
from bocoel.optim.interfaces.utils import BatchedGenerator
from bocoel.tasks import Task

__all__ = ["RandomOptimizer"]

LOGGER = structlog.get_logger()


class RandomOptimizer(Optimizer):
    """
    The random optimizer that uses random search.
    """

    def __init__(
        self,
        index_eval: IndexEvaluator,
        index: Index,
        *,
        samples: int,
        batch_size: int,
    ) -> None:
        """
        Parameters:
            index_eval: The evaluator to use for the storage.
            index: The index to use for the query.
            samples: The number of samples to use for the optimization.
            batch_size: The number of samples to evaluate at once.
        """

        LOGGER.info("Instantiating RandomOptimizer", total=len(index), samples=samples)

        self._index_eval = index_eval
        self._index = index
        self._generator = iter(BatchedGenerator(self._gen_random(samples), batch_size))

    @property
    def task(self) -> Task:
        return Task.EXPLORE

    @property
    def terminate(self) -> bool:
        return True

    def step(self) -> cabc.Mapping[int, float]:
        samples = next(self._generator)
        results = self._index_eval(samples)
        return {s: r for s, r in zip(samples, results)}

    def _gen_random(self, samples: int, /) -> list[int]:
        full = list(range(len(self._index)))
        return random.sample(full, k=samples)
