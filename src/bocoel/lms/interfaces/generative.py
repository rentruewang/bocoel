# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

__all__ = ["GenerativeModel"]


class GenerativeModel(typing.Protocol):
    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    @abc.abstractmethod
    def generate(self, prompts: cabc.Sequence[str], /) -> cabc.Sequence[str]:
        """

        Generate a sequence of responses given prompts.
        The length of the response is the same as the prompt.
        The response would be a continuation of the prompt,
        and the prompts would be the prefix of the response.

        Parameters:
            prompts: The prompts to generate.

        Returns:
            The generated responses. The length must be the same as the prompts.

        Todo:
            Add logits.
        """

        ...
