# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing
from collections import abc as cabc

from numpy import typing as npt

from bocoel.adaptors.interfaces import Adaptor, AdaptorBundle

__all__ = ["AdaptorMapping"]


class AdaptorMapping(AdaptorBundle):
    def __init__(self, adaptors: cabc.Mapping[str, Adaptor]) -> None:
        self._adaptors = adaptors

    def evaluate(
        self, data: cabc.Mapping[str, cabc.Sequence[typing.Any]]
    ) -> cabc.Mapping[str, cabc.Sequence[float] | npt.NDArray]:
        return {name: ev.evaluate(data) for name, ev in self._adaptors.items()}
