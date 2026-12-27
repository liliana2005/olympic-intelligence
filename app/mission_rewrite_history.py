
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px


# =========================================================
# DATA
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "medals_total.csv"

MEDAL_COLUMNS = {
    "Gold": "Gold Medal",
    "Silver": "Silver Medal",
    "Bronze": "Bronze Medal",
}


def load_medals():
    df = pd.read_csv(DATA_PATH)

    required = ["country_code", *MEDAL_COLUMNS.values()]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in medals dataset: {missing}")

    df = df[required].copy()

    for column in MEDAL_COLUMNS.values():
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    df["Total"] = df[list(MEDAL_COLUMNS.values())].sum(axis=1)

    return df


def rank_countries(df):
    return df.sort_values(
        ["Total", "Gold Medal", "Silver Medal", "Bronze Medal"],
        ascending=False,
    ).reset_index(drop=True)


# =========================================================
# SIMULATION
# =========================================================

def simulate_medals(country, medal_type, additional_medals):

    actual = load_medals()
    actual = rank_countries(actual)

    simulated = actual.copy()

    medal_column = MEDAL_COLUMNS[medal_type]

    old_rank = (
        actual.index[actual["country_code"] == country][0] + 1
    )

    simulated.loc[
        simulated["country_code"] == country, medal_column
    ] += additional_medals

    simulated["Total"] = simulated[
        list(MEDAL_COLUMNS.values())
    ].sum(axis=1)

    simulated = rank_countries(simulated)

    new_rank = (
        simulated.index[simulated["country_code"] == country][0] + 1
    )

    country_row = simulated[
        simulated["country_code"] == country
    ].iloc[0]

    summary = f"""
## Hypothetical Olympic Scenario

**Country:** {country}

**Additional medals:** {additional_medals} {medal_type} medal(s)

**Actual ranking:** #{old_rank}

**Hypothetical ranking:** #{new_rank}

**Ranking change:** {old_rank - new_rank:+d} position(s)

**New medal total:** {int(country_row["Total"])}
"""

    comparison = simulated.head(10).copy()
    comparison.insert(0, "Rank", range(1, len(comparison) + 1))

    fig = px.bar(
        comparison,
        x="Total",
        y="country_code",
        orientation="h",
        title="Hypothetical Top 10 Medal Leaderboard",
        labels={
            "country_code": "Country",
            "Total": "Total medals",
        },
        text="Total",
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        height=450,
    )

    return summary, comparison, fig


# =========================================================
# GRADIO INTERFACE
# =========================================================

def add_history_rewrite_tab():

    medals = load_medals()
    countries = sorted(medals["country_code"].dropna().unique().tolist())

    default_country = "ALG" if "ALG" in countries else countries[0]

    with gr.Tab("Rewrite Olympic History"):

        gr.Markdown("""
# Olympic History Reimagined

What if Olympic results had been different?

Change a country's hypothetical medal count and discover
how the Paris 2024 leaderboard would change.

**This is a simulation, not a record of actual Olympic results.**
""")

        with gr.Row():

            with gr.Column():

                country = gr.Dropdown(
                    choices=countries,
                    value=default_country,
                    label="Choose a country",
                )

                medal_type = gr.Radio(
                    choices=["Gold", "Silver", "Bronze"],
                    value="Gold",
                    label="Choose medal type",
                )

                additional_medals = gr.Slider(
                    minimum=0,
                    maximum=20,
                    value=2,
                    step=1,
                    label="Additional hypothetical medals",
                )

                simulate_button = gr.Button(
                    "Rewrite the Leaderboard",
                    variant="primary",
                )

            with gr.Column():
                summary = gr.Markdown()

        results = gr.Dataframe(
            label="Hypothetical Top 10 Leaderboard",
            interactive=False,
        )

        chart = gr.Plot(label="Leaderboard Visualization")

        simulate_button.click(
            fn=simulate_medals,
            inputs=[country, medal_type, additional_medals],
            outputs=[summary, results, chart],
        )
