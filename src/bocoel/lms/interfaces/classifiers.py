# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

from numpy import typing as npt

__all__ = ["ClassifierModel"]


class ClassifierModel(typing.Protocol):
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.choices})"

    def classify(self, prompts: cabc.Sequence[str], /) -> npt.NDArray:
        """
        Classify the given prompts.

        Parameters:
            prompts: The prompts to classify.

        Returns:
            The logits for each prompt and choice.

        Raises:
            ValueError: If the shape of the logits is not [len(prompts), len(choices)].
        """

        classified = self._classify(prompts)

        if list(classified.shape) != [len(prompts), len(self.choices)]:
            raise ValueError(
                f"Expected logits to have shape {[len(prompts), len(self.choices)]}, "
                f"but got {classified.shape}"
            )

        return classified

    @abc.abstractmethod
    def _classify(self, prompts: cabc.Sequence[str], /) -> npt.NDArray:
        """
        Generate logits given prompts.

        Parameters:
            prompts: The prompts to classify.

        Returns:
            The logits for each prompt and choice.
        """

        ...

    @property
    @abc.abstractmethod
    def choices(self) -> cabc.Sequence[str]:
        """
        The choices for this language model.

        Returns:
            The choices for this language model.
        """

        ...
