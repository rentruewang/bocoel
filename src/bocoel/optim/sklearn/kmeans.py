# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing

from numpy import typing as npt
from sklearn import cluster

from bocoel.corpora import Index
from bocoel.optim.interfaces import IndexEvaluator

from .optim import ScikitLearnOptimizer

__all__ = ["KMeansOptimizer", "KMeansOptions"]


class KMeansOptions(typing.TypedDict):
    n_clusters: int
    init: typing.NotRequired[typing.Literal["k-means++", "random"]]
    n_init: typing.NotRequired[int | typing.Literal["auto"]]
    tol: typing.NotRequired[float]
    verbose: typing.NotRequired[int]
    random_state: typing.NotRequired[int]
    algorithm: typing.NotRequired[typing.Literal["llyod", "elkan"]]


class KMeansOptimizer(ScikitLearnOptimizer):
    """
    The KMeans optimizer that uses clustering algorithms.
    """

    def __init__(
        self,
        index_eval: IndexEvaluator,
        index: Index,
        *,
        batch_size: int,
        embeddings: npt.NDArray,
        model_kwargs: KMeansOptions,
    ) -> None:
        """
        Parameters:
            index_eval: The evaluator to use on the storage.
            index: The index to use for the query.
            batch_size: The number of embeddings to evaluate at once.
            embeddings: The embeddings to cluster.
            model_kwargs: The keyword arguments to pass to the KMeans model.
        """

        model = cluster.KMeans(**model_kwargs)

        super().__init__(
            index_eval=index_eval,
            index=index,
            embeddings=embeddings,
            model=model,
            batch_size=batch_size,
        )

        self._model_kwargs = model_kwargs

    def __repr__(self) -> str:
        n_clusters = self._model_kwargs["n_clusters"]
        return f"KMeans({n_clusters})"
