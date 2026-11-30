from .factories import df as factories_df, df_storage


def test_dataframe_storage() -> None:
    df = factories_df()
    dfs = df_storage()
    assert set(dfs.keys()) == {"question", "answer", "answer_id"}
    assert dfs[0] == df.iloc[0].to_dict()
