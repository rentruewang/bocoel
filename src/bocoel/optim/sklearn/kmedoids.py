# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing

from numpy import typing as npt

from bocoel.corpora import Index
from bocoel.optim.interfaces import IndexEvaluator

from .optim import ScikitLearnOptimizer

__all__ = ["KMedoidsOptimizer", "KMedoidsOptions"]


class KMedoidsOptions(typing.TypedDict):
    n_clusters: int
    metrics: typing.NotRequired[str]
    method: typing.NotRequired[typing.Literal["alternate", "pam"]]
    init: typing.NotRequired[
        typing.Literal["random", "heuristic", "kmedoids++", "build"]
    ]
    max_iter: typing.NotRequired[int]
    random_state: typing.NotRequired[int]


class KMedoidsOptimizer(ScikitLearnOptimizer):
    """
    The KMedoids optimizer that uses clustering algorithms.
    """

    def __init__(
        self,
        index_eval: IndexEvaluator,
        index: Index,
        *,
        batch_size: int,
        embeddings: npt.NDArray,
        model_kwargs: KMedoidsOptions,
    ) -> None:
        """
        Parameters:
            index_eval: The evaluator to use for the index.
            index: The index to use for the query.
            batch_size: The number of embeddings to evaluate at once.
            embeddings: The embeddings to cluster.
            model_kwargs: The keyword arguments to pass to the KMedoids model.
        """

        # Optional dependency.
        from sklearn_extra import cluster

        model = cluster.KMedoids(**model_kwargs)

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
        return f"KMedoids({n_clusters})"
