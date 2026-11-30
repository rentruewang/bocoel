import datasets
import pandas as pd

from bocoel import DatasetsStorage, PandasStorage, Storage
from tests.utils import cache


@cache
def df() -> pd.DataFrame:
    return pd.DataFrame.from_records(
        [
            {
                "question": "hello is anyone home?",
                "answer": ["no"],
                "answer_id": 1,
            },
            {
                "question": "what's up?",
                "answer": ["not much"],
                "answer_id": 0,
            },
            {
                "question": "who is the most handsome man in the world?",
                "answer": ["it's you, renchu wang"],
                "answer_id": 0,
            },
            {
                "question": "a vastly different question",
                "answer": ["a vastly different answer"],
                "answer_id": 1,
            },
        ]
    )


@cache
def df_storage() -> Storage:
    return PandasStorage(df())


def dataset() -> datasets.Dataset:
    return datasets.Dataset.from_pandas(df())


@cache
def datasets_storage() -> Storage:
    return DatasetsStorage("SetFit/sst2")
