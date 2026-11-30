# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

import typeguard

from bocoel.common import remove_base_suffix

__all__ = ["Storage"]


class Storage(typing.Protocol):
    """
    Storage is responsible for storing the data.
    This can be thought of as a table.
    """

    def __repr__(self) -> str:
        name = remove_base_suffix(self, Storage)
        return f"{name}({list(self.keys())}, {len(self)})"

    @abc.abstractmethod
    def __len__(self) -> int:
        """
        Returns the number of rows in the storage.
        """

        ...

    @typing.overload
    def __getitem__(self, idx: int) -> cabc.Mapping[str, typing.Any]: ...

    @typing.overload
    def __getitem__(
        self, idx: slice
    ) -> cabc.Mapping[str, cabc.Sequence[typing.Any]]: ...

    def __getitem__(
        self, idx: int | slice | cabc.Sequence[int]
    ) -> cabc.Mapping[str, typing.Any] | cabc.Mapping[str, cabc.Sequence[typing.Any]]:
        if isinstance(idx, int):
            return self._getitem(idx)
        elif isinstance(idx, slice):
            slice_range = range(*idx.indices(len(self)))
            return self.collate([self._getitem(i) for i in slice_range])
        elif isinstance(idx, cabc.Sequence):
            typeguard.check_type(idx, cabc.Sequence[int])
            return self.collate([self._getitem(i) for i in idx])
        else:
            raise TypeError(f"Index must be int or sequence, got {type(idx)}")

    @abc.abstractmethod
    def _getitem(self, idx: int) -> cabc.Mapping[str, typing.Any]:
        """
        Returns the row at the given index.
        """

        ...

    @abc.abstractmethod
    def keys(self) -> cabc.Collection[str]: ...

    @staticmethod
    def collate(
        mappings: cabc.Sequence[cabc.Mapping[str, typing.Any]],
    ) -> cabc.Mapping[str, cabc.Sequence[typing.Any]]:
        if len(mappings) == 0:
            return {}

        first = mappings[0]
        keys = first.keys()

        result = {}

        for key in keys:
            extracted = [item[key] for item in mappings]
            result[key] = extracted

        return result
