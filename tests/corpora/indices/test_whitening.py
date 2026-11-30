from .factories import emb, whiten_index


def test_init_whiten() -> None:
    embeddings = emb()
    idx = whiten_index(embeddings)
    assert idx.dims == 3
