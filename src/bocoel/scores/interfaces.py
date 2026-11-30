# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import typing

__all__ = ["Score"]


class Score(typing.Protocol):
    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    @abc.abstractmethod
    def __call__(self, target: typing.Any, references: list[typing.Any]) -> float:
        """
        Evaluate the target with respect to the references.

        Parameters:
            target: The target to evaluate.
            references: The references to evaluate against.

        Returns:
            The score for the target.
        """

        ...
