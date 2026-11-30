from bocoel import Corpus, Distance, Embedder, PandasStorage, WhiteningIndex

from .indices.factories import whiten_kwargs
from .storages.factories import df


def corpus(embedder: Embedder) -> Corpus:
    storage = PandasStorage(df())
    return Corpus.index_storage(
        storage=storage,
        embedder=embedder,
        keys=["question"],
        index_backend=WhiteningIndex,
        distance=Distance.INNER_PRODUCT,
        **whiten_kwargs(),
    )
