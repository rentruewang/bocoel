# Copyright (c) BoCoEL Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

import numpy as np
import structlog
import torch
import tqdm
from numpy import typing as npt

from bocoel.common import remove_base_suffix
from bocoel.storages import Storage

LOGGER = structlog.get_logger()

__all__: list[str] = ["Embedder"]


class Embedder(typing.Protocol):
    """
    Embedders are responsible for encoding text into vectors.
    Embedders in this project are considered volatile because it requires CPU time,
    unless some database with encoder capability is used.
    """

    def __repr__(self) -> str:
        name = remove_base_suffix(self, Embedder)
        return f"{name}({self.dims})"

    def encode_storage(
        self,
        storage: Storage,
        /,
        transform: cabc.Callable[
            [cabc.Mapping[str, cabc.Sequence[typing.Any]]], cabc.Sequence[str]
        ],
    ) -> npt.NDArray:
        """
        Encodes the storage into embeddings.

        Parameters:
            storage: The storage to encode.
            transform: The transformation function to use.

        Returns:
            The encoded embeddings. The shape must be `[len(storage), self.dims]`.
        """

        results: list[npt.NDArray] = []

        for idx in tqdm.tqdm(range(0, len(storage), self.batch)):
            LOGGER.debug(
                "Encoding storage",
                storage=storage,
                batch_size=self.batch,
                idx=idx,
                total=len(storage),
            )
            batch = storage[idx : idx + self.batch]
            texts = transform(batch)
            encoded = self.encode(texts)
            results.append(encoded)

        return np.concatenate(results, axis=0)

    def encode(self, text: cabc.Sequence[str], /) -> npt.NDArray:
        """
        Calls the encode function and performs some checks.
        Would try to encode the text in batches.

        Parameters:
            text: The text to encode.

        Returns:
            The encoded embeddings. The shape must be `[len(text), self.dims]`.
        """

        with torch.no_grad():
            encoded = self._encode(text)

        if (dim := encoded.shape[-1]) != self.dims:
            raise ValueError(
                f"Expected the encoded embeddings to have dimension {self.dims}, got {dim}"
            )

        return encoded.cpu().numpy()

    @property
    @abc.abstractmethod
    def batch(self) -> int:
        """
        The batch size to use when encoding.
        """

        ...

    @property
    @abc.abstractmethod
    def dims(self) -> int:
        """
        The dimensions of the embeddings
        """

        ...

    @abc.abstractmethod
    def _encode(self, texts: cabc.Sequence[str], /) -> torch.Tensor:
        """
        The actual encode function.

        Parameters:
            texts: The texts to encode.

        Returns:
            The encoded embeddings. The shape must be `[len(texts), self.dims]`.
        """

        ...
