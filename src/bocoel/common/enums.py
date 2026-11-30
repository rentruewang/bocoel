# Copyright (c) BoCoEL Authors - All Rights Reserved

import enum
import typing

__all__ = ["ItemNotFound", "StrEnum"]


class ItemNotFound(KeyError):
    pass


class StrEnum(str, enum.Enum):
    @classmethod
    def lookup(cls, name: str | typing.Self) -> typing.Self:
        if isinstance(name, cls):
            return name

        try:
            return cls[name]
        except KeyError:
            pass

        try:
            return cls(name)
        except ValueError:
            pass

        raise ItemNotFound(f"Item not found in enum. Must be one of {list(cls)}")
