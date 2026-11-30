# Copyright (c) BoCoEL Authors - All Rights Reserved

from dash import dash_table, dcc, html

from .constants import AUTHORS, BG_COLOR, BLOCK_COLOR, FONT_COLOR


def description_card():
    """
    :return: A Div containing dashboard title & descriptions.
    """
    return html.Div(
        id="description-card",
        children=[
            html.Div(
                id="intro",
                children=[
                    html.P(
                        "Explore Bayesian Optimization as a Coverage Tool for Evaluating Large Language Models. \
                            Bayesian optimization is a sequential design strategy for global optimization of black-box functions that does not assume any functional forms.\
                             It is usually employed to optimize expensive-to-evaluate functions."
                    ),
                    html.H3("Members"),
                    html.Ul([html.Li(author) for author in AUTHORS]),
                ],
                style={
                    "background-color": BLOCK_COLOR,
                    "color": FONT_COLOR,
                    "margin": "10px 5px",
                    "width": "25%",
                    "display": "inline-block",
                },
            ),
            html.Div(
                id="control-card",
                children=[
                    html.B("Select Sample Size"),
                    dcc.Slider(
                        min=0,
                        max=100,
                        marks={i: "{}".format(i) for i in range(0, 110, 10)},
                        value=50,
                        id="slider",
                    ),
                    html.B("Select Confidence Interval"),
                    dcc.Slider(
                        min=0,
                        max=1,
                        marks={i / 100: "{}%".format(i) for i in range(0, 105, 5)},
                        value=0.95,
                        id="CI",
                    ),
                    html.Div(
                        [html.P(id="data-card-1"), dcc.Graph(id="data-card-2")],
                    ),
                ],
                style={
                    "background-color": BLOCK_COLOR,
                    "color": FONT_COLOR,
                    "margin": "5px 10px",
                    "width": "25%",
                    "display": "inline-block",
                },
            ),
            generate_table(),
        ],
        style={"display": "flex"},
    )


def generate_2D():
    return html.Div(
        id="2D",
        children=[
            dcc.Graph(id="2D-plane"),
        ],
        style={"width": "50%", "display": "inline-block"},
    )


def generate_table():
    return html.Div(
        id="table",
        children=[
            html.H3("Prompts 2D Mapping", style={"color": FONT_COLOR}),
            html.P(id="table-content"),
            dash_table.DataTable(
                id="prompt-table",
            ),
            dcc.Graph(id="2D-plane"),
        ],
        style={"width": "40%", "display": "inline-block"},
    )


def generate_3D():
    return html.Div(
        id="3D-plot",
        children=[
            # Div(children=[Graph(id="3D-plane")]),
            html.Div(
                [],
                id="3D-plane",
                # style={"width": "25%", "display": "flex"}
            ),
        ],
        style={"width": "100%", "display": "flex"},
    )


# Unused
def generate_splines():
    return html.Div(
        id="xy-splines",
        children=[
            html.Div(
                id="splines",
                children=[
                    html.Div(
                        dcc.Graph(id="x-splines", style={"height": "300px"}),
                        style={"width": "49%", "display": "inline-block"},
                    ),
                    html.Div(
                        dcc.Graph(id="y-splines", style={"height": "300px"}),
                        style={"width": "49%", "display": "inline-block"},
                    ),
                ],
                style={"display": "flex"},
            ),
        ],
    )


#### app Layout ####
def layout():
    return html.Div(
        id="app-container",
        children=[
            # Banner
            html.Div(
                id="banner",
                className="banner",
                children=[
                    html.H1(
                        "BoCoEl:Bayesian Optimization as a Coverage Tool for Evaluating Large Language Models",
                        style={"color": FONT_COLOR},
                    ),
                    html.Img(src="banner.png", alt="banner"),
                ],
                style={"display": "flex", "gap": "20px"},
            ),
            # Upper column
            html.Div(
                id="upper-column",
                className="two columns",
                children=[description_card()],
                style={
                    "display": "flex",
                    "gap": "20px",
                    "align-items": "flex-stretch",
                    "width": "100%",
                },
            ),
            # Lower column
            html.Div(
                html.H2(
                    "ParBayesian Optimization in Action",
                    style={"color": FONT_COLOR},
                )
            ),
            html.Div(
                id="lower-column",
                className="two columns",
                children=[
                    html.Div(
                        children=[
                            html.Div(
                                style={"display": "flex"},
                                children=[
                                    html.Div(
                                        children=[
                                            html.H3(
                                                "Select Models:",
                                                style={
                                                    "border-bottom": "0.5px lightcyan solid",
                                                    "margin-left": "5px",
                                                },
                                            ),
                                            dcc.Checklist(
                                                ["GPT-3", "BERT"],
                                                ["GPT-3"],
                                                # inline=True,
                                                id="LLM-dropdown",
                                                style={
                                                    "background-color": BLOCK_COLOR,
                                                    "color": FONT_COLOR,
                                                    "width": "90%",
                                                    "margin": "0 auto",
                                                    "display": "inline-block",
                                                },
                                            ),
                                        ],
                                        style={
                                            "background-color": BLOCK_COLOR,
                                            "color": FONT_COLOR,
                                            "border-right": "0.5px lightcyan solid",
                                        },
                                    ),
                                    html.Div(
                                        children=[
                                            html.H3(
                                                "Select Corpus:",
                                                style={
                                                    "border-bottom": "0.5px lightcyan solid",
                                                    "margin-left": "5px",
                                                },
                                            ),
                                            dcc.Checklist(
                                                ["Corpus-1", "Corpus-2"],
                                                ["Corpus-1"],
                                                id="Corpus-dropdown",
                                                # inline=True,
                                                style={
                                                    "background-color": BLOCK_COLOR,
                                                    "color": FONT_COLOR,
                                                    "width": "90%",
                                                    "margin": "0 auto",
                                                    "display": "inline-block",
                                                },
                                            ),
                                        ],
                                        style={
                                            "background-color": BLOCK_COLOR,
                                            "color": FONT_COLOR,
                                        },
                                    ),
                                    html.Div(
                                        children=[generate_3D()],
                                        style={
                                            "display": "flex",
                                            "gap": "20px",
                                            "align-items": "flex-top",
                                            "width": "100%",
                                        },
                                    ),
                                ],
                            ),
                        ],
                        style={
                            "gap": "20px",
                            "width": "100%",
                        },
                    ),
                ],
            ),
            # FIXME: Hiplot not working yet.
            # Div(hi_html),
        ],
        style={"background-color": BG_COLOR},
    )
