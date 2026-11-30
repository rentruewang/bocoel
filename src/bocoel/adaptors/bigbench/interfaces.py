# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing

from bocoel.adaptors.interfaces import Adaptor
from bocoel.scores import Score

__all__ = ["BigBenchAdaptor"]


class BigBenchAdaptor(Adaptor, typing.Protocol):
    _score_fn: Score
