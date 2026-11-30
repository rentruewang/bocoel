import numpy as np

from bocoel import Index
from bocoel.indices.utils import normalize

from .factories import emb, hnsw_index


def get_index() -> Index:
    embeddings = emb()

    return hnsw_index(embeddings)


def test_init_hnswlib() -> None:
    embeddings = emb()

    assert get_index().dims == embeddings.shape[1]


def test_hnswlib_search_match() -> None:
    embeddings = emb()

    query = [embeddings[0]]
    normalized = normalize(query)

    assert normalized.ndim == 2, normalized.shape

    result = get_index().search(normalized)
    # See https://github.com/nmslib/hnswlib#supported-distances
    assert np.isclose(result.distances, 1 - 1, atol=1e-5), {
        "results": result,
        "embeddings": embeddings,
    }
    assert np.allclose(result.vectors, query, atol=1e-5), {
        "results": result,
        "embeddings": embeddings,
    }
    assert result.indices == 0, {
        "results": result,
        "embeddings": embeddings,
    }


def test_hnswlib_search_mismatch() -> None:
    embeddings = emb()

    e0 = [embeddings[0]]
    query = [embeddings[0] + embeddings[1] / 2]
    normalized = normalize(query)

    assert normalized.ndim == 2, normalized.shape

    result = get_index().search(normalized)
    assert np.allclose(result.vectors, e0, atol=1e-5), {
        "results": result,
        "embeddings": embeddings,
    }
    assert result.indices == 0, {
        "results": result,
        "embeddings": embeddings,
    }
