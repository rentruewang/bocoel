# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

from bocoel.common import remove_base_suffix
from bocoel.corpora import Index
from bocoel.tasks import Task

from .evals import IndexEvaluator

__all__ = ["Optimizer"]


class Optimizer(typing.Protocol):
    """
    The protocol for optimizers.
    Optimizers are used for optimizing the search space,
    Find the best exploration sequence for a given task.
    """

    def __init__(
        self, index_eval: IndexEvaluator, index: Index, **kwargs: typing.Any
    ) -> None:
        """
        Parameters:
            index_eval: The id evaluator. Evalutes the items at the given storage indices.
            index: The index that contains information about the domain.
            **kwargs: The keyword arguments.
        """

        # Included s.t. constructors of Index can be used.
        ...

    def __repr__(self) -> str:
        name = remove_base_suffix(self, Optimizer)
        return f"{name}()"

    @property
    @abc.abstractmethod
    def task(self) -> Task:
        """
        The task to use for the optimization.

        Returns:
            One of `Task.EXPLORE` or `Task.MINIMIZE` or `Task.MAXIMIZE`.
        """

        ...

    @abc.abstractmethod
    def step(self) -> cabc.Mapping[int, float]:
        """
        Perform a single step of optimization.
        This is a shortcut into the optimization process.
        For methods that evaluate the entire search at once,
        this method would output the slices of the entire search.

        Returns:
            A mapping of storage indices to the corresponding scores.

        Raises:
            StopIteration: If the optimization is complete.
        """

        ...
