# Copyright (c) BoCoEL Authors - All Rights Reserved

import copy
import typing
from collections import abc as cabc

T = typing.TypeVar("T")
P = typing.ParamSpec("P")


def copy_inputs(function: cabc.Callable[P, T]) -> cabc.Callable[P, T]:
    def copy_input_fn(*args: P.args, **kwargs: P.kwargs) -> T:
        args = copy.deepcopy(args)
        kwargs = copy.deepcopy(kwargs)
        return function(*args, **kwargs)

    return copy_input_fn
