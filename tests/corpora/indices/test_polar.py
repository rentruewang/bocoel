from numpy import random

from .factories import emb, polar_index


def test_init_polar() -> None:
    embeddings = emb()
    idx = polar_index(embeddings)
    assert idx.dims == 3 - 1


def test_polar_bounds() -> None:
    NUM_QUERIES = 1000
    K = 3
    embeddings = emb()
    idx = polar_index(embeddings)
    lower = idx.lower
    upper = idx.upper
    rand = random.random(size=[NUM_QUERIES, idx.dims])
    queries = rand * (upper - lower) + lower
    idx.search(queries, k=K)
