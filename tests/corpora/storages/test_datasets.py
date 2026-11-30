from .factories import datasets_storage


def test_datasets_storage() -> None:
    dfs = datasets_storage()
    assert set(dfs.keys()) == {"train", "validation", "test"}
