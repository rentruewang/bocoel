# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing
from collections import abc as cabc

from bocoel import Corpus, Embedder, Storage

from .indices import index_class, index_set_backends

__all__ = ["corpus"]


def corpus(
    *,
    storage: Storage,
    embedder: Embedder,
    keys: cabc.Sequence[str],
    index_name: str,
    **index_kwargs: typing.Any,
) -> Corpus:
    """
    Create a corpus.

    Parameters:
        name: The name of the corpus.
        storage: The storage to use.
        embedder: The embedder to use.
        keys: The key to use for the index.
        index_name: The name of the index backend to use.
        **index_kwargs: The keyword arguments to pass to the index backend.

    Returns:
        The corpus instance.

    Raises:
        ValueError: If the name is unknown.
    """

    return Corpus.index_storage(
        storage=storage,
        embedder=embedder,
        keys=keys,
        index_backend=index_class(index_name),
        **index_set_backends(index_kwargs),
    )
