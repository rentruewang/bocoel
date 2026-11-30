# Copyright (c) BoCoEL Authors - All Rights Reserved

from collections import abc as cabc

import dash
import pandas as pd
from dash import dash_table
from numpy import typing as npt
from plotly import graph_objects as go

from .app import layout
from .app.updates import (
    control_text_1,
    control_text_2,
    table,
    three_d,
    two_d,
    x_splines,
    y_splines,
)
from .reducers import Reducer


def main(*, debug: bool = True, X: npt.NDArray, reducer: Reducer) -> None:
    #### Initialize app ####
    # TODO: Input Real Data
    data: pd.DataFrame = reducer.process(X)
    data_2: pd.DataFrame = reducer.process(X)
    data_3: pd.DataFrame = reducer.process(X)
    data_4: pd.DataFrame = reducer.process(X)
    all_data = [data, data_2, data_3, data_4]

    APP = dash.Dash(
        __name__,
        meta_tags=[
            {
                "name": "viewport",
                "content": "width=device-width, initial-scale=1, maximum-scale=1.0, user-scalable=no",
            }
        ],
    )
    APP.title = (
        "Bayesian Optimization as a Coverage Tool for Evaluating Large Language Models"
    )
    APP.config["suppress_callback_exceptions"] = True
    APP.layout = layout()

    #### CALLBACKS ####
    """Reads control input and update div generators"""

    @APP.callback(
        dash.Output("data-card-1", "children"), [dash.Input("slider", "value")]
    )
    def update_control_text_1(slider_value: float):
        return control_text_1(slider_value=slider_value)

    @APP.callback(dash.Output("data-card-2", "figure"), [dash.Input("CI", "value")])
    def update_control_text_2(slider_value: float) -> go.Figure:
        return control_text_2(slider_value=slider_value)

    @APP.callback(
        dash.Output("table-content", "children"), dash.Input("slider", "value")
    )
    def update_table(slider_value: float) -> dash_table.DataTable:
        return table(slider_value=slider_value, df=data)

    @APP.callback(dash.Output("2D-plane", "figure"), dash.Input("slider", "value"))
    def update_2D_plot(slider_value: float) -> go.Figure:
        return two_d(slider_value=slider_value, df=data)

    # Unused
    @APP.callback(dash.Output("x-splines", "figure"), dash.Input("slider", "value"))
    def update_X_splines(slider_value: float) -> go.Figure:
        return x_splines(slider_value=slider_value, df=data)

    # Unused
    @APP.callback(dash.Output("y-splines", "figure"), dash.Input("slider", "value"))
    def update_Y_splines(slider_value: float) -> go.Figure:
        return y_splines(slider_value=slider_value, df=data)

    @APP.callback(
        [dash.Output("3D-plane", "children")],
        [
            dash.Input("slider", "value"),
            dash.Input("CI", "value"),
            dash.Input("LLM-dropdown", "value"),
            dash.Input("Corpus-dropdown", "value"),
        ],
    )
    def update_3D_plot(
        slider_value: float,
        ci: float = 0,
        llm: cabc.Sequence[str] = (),
        corpus: cabc.Sequence[str] = (),
        layout_children: cabc.Sequence[str] = (),
    ):
        return three_d(
            slider_value=slider_value,
            ci=ci,
            llm=llm,
            corpus=corpus,
            layout_children=layout_children,
            data=all_data,
        )

    APP.run_server(debug=debug, dev_tools_hot_reload=True)
