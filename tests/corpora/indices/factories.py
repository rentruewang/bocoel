import typing

import numpy as np
from numpy import random
from numpy import typing as npt

from bocoel import Distance, HnswlibIndex, Index, PolarIndex, WhiteningIndex
from bocoel.indices.utils import normalize
from tests.utils import cache


def index_factory() -> list[str]:
    return ["Flat", "HNSW32"]


@cache
def emb() -> npt.NDArray:
    return normalize(random.randn(7, 5) + np.arange(7)[:, None])


def hnsw_index(embeddings: npt.NDArray) -> Index:
    return HnswlibIndex(embeddings=embeddings, distance=Distance.INNER_PRODUCT)


def hnswlib_kwargs() -> dict[str, typing.Any]:
    return {"threads": -1}


def whiten_kwargs() -> dict[str, typing.Any]:
    return {"reduced": 3, "whitening_backend": HnswlibIndex, **hnswlib_kwargs()}


def polar_kwargs() -> dict[str, typing.Any]:
    return {"polar_backend": WhiteningIndex, **whiten_kwargs()}


def whiten_index(embeddings: npt.NDArray, /) -> Index:
    return WhiteningIndex(
        embeddings=embeddings, distance=Distance.INNER_PRODUCT, **whiten_kwargs()
    )


def polar_index(embeddings: npt.NDArray, /) -> Index:
    return PolarIndex(
        embeddings=embeddings, distance=Distance.INNER_PRODUCT, **polar_kwargs()
    )
