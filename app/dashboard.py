import json
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.hidden_pattern import add_hidden_pattern_tab
from app.mission_rewrite_history import add_history_rewrite_tab
from app.missions import add_guess_champion_tab
from app.ml_missions import (
    add_clustering_tab,
    add_similar_athletes_tab,
    add_sport_prediction_tab,
)
from app.olympic_detective import add_olympic_detective_tab
from app.olympic_twin import add_olympic_twin_tab


# ============================================================
# STATIC DATA LOADING
# ============================================================

STATIC_DIR = Path(__file__).resolve().parents[1] / "data" / "static"

OVERVIEW_DIR = STATIC_DIR / "overview"
ANALYTICS_DIR = STATIC_DIR / "analytics"


def load_json(path):
    """Load static JSON data."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# Overview data
medal_stats = load_json(OVERVIEW_DIR / "medal_stats.json")
athlete_stats = load_json(OVERVIEW_DIR / "athlete_stats.json")

top_countries = pd.read_csv(OVERVIEW_DIR / "top_countries.csv")
gender = pd.read_csv(OVERVIEW_DIR / "gender.csv")


# Global analytics data
global_medals = pd.read_csv(ANALYTICS_DIR / "global_medals.csv")


# Athlete analytics data
disciplines = pd.read_csv(ANALYTICS_DIR / "disciplines.csv")
age = pd.read_csv(ANALYTICS_DIR / "age.csv")
height = pd.read_csv(ANALYTICS_DIR / "height.csv")


# Schedule analytics data
schedule_stats = load_json(ANALYTICS_DIR / "schedule_stats.json")

schedule_disciplines = pd.read_csv(
    ANALYTICS_DIR / "schedule_disciplines.csv"
)
schedule_dates = pd.read_csv(ANALYTICS_DIR / "schedule_dates.csv")
venues = pd.read_csv(ANALYTICS_DIR / "venues.csv")


# ============================================================
# CHART CONFIGURATION
# ============================================================

COLORS = {
    "gold": "#D9A441",
    "silver": "#AEB7C2",
    "bronze": "#B87950",
    "blue": "#3976A8",
    "purple": "#8064A2",
    "female": "#D978A5",
    "male": "#3976A8",
}

CHART_TEMPLATE = "plotly_dark"


def style_figure(fig, title):
    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        paper_bgcolor="#141A23",
        plot_bgcolor="#141A23",
        font=dict(color="#F5F5F5"),
        margin=dict(l=35, r=25, t=65, b=35),
        legend_title_text="",
    )

    return fig


# ============================================================
# OVERVIEW CHARTS
# ============================================================

def create_medal_pie():
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Gold", "Silver", "Bronze"],
                values=[
                    medal_stats["total_gold"],
                    medal_stats["total_silver"],
                    medal_stats["total_bronze"],
                ],
                hole=0.55,
                marker=dict(
                    colors=[
                        COLORS["gold"],
                        COLORS["silver"],
                        COLORS["bronze"],
                    ]
                ),
            )
        ]
    )

    return style_figure(fig, "Medal Distribution")


def create_top_countries():
    data = top_countries.sort_values("Total", ascending=True)

    fig = px.bar(
        data,
        x="Total",
        y="country_code",
        orientation="h",
        text="Total",
        color="Total",
        color_continuous_scale="Blues",
    )

    fig.update_layout(coloraxis_showscale=False)

    return style_figure(fig, "Top 10 Countries by Medals")


def create_gender_chart():
    fig = px.pie(
        gender,
        names="Gender",
        values="Athletes",
        hole=0.55,
        color="Gender",
        color_discrete_map={
            "Female": COLORS["female"],
            "Male": COLORS["male"],
        },
    )

    return style_figure(fig, "Athletes by Gender")


# ============================================================
# GLOBAL ANALYTICS CHARTS
# ============================================================

def create_global_medal_chart():
    data = global_medals.head(10).sort_values(
        "Total",
        ascending=True,
    )

    fig = go.Figure()

    for column, color in [
        ("Gold Medal", COLORS["gold"]),
        ("Silver Medal", COLORS["silver"]),
        ("Bronze Medal", COLORS["bronze"]),
    ]:
        fig.add_trace(
            go.Bar(
                name=column.replace(" Medal", ""),
                y=data["country_code"],
                x=data[column],
                orientation="h",
                marker_color=color,
            )
        )

    fig.update_layout(barmode="stack")

    return style_figure(fig, "Medals by Country and Type")


# ============================================================
# ATHLETE ANALYTICS CHARTS
# ============================================================

def create_discipline_chart():
    data = disciplines.sort_values(
        "Athletes",
        ascending=True,
    )

    fig = px.bar(
        data,
        x="Athletes",
        y="Discipline",
        orientation="h",
        text="Athletes",
        color="Athletes",
        color_continuous_scale="Purples",
    )

    fig.update_layout(coloraxis_showscale=False)

    return style_figure(fig, "Top 10 Olympic Disciplines")


def create_age_chart():
    fig = px.bar(
        age,
        x="Age",
        y="Athletes",
        color="Athletes",
        color_continuous_scale="Blues",
    )

    fig.update_layout(coloraxis_showscale=False)

    return style_figure(fig, "Athlete Age Distribution")


def create_height_chart():
    fig = px.bar(
        height,
        x="gender",
        y="height",
        text="height",
        color="gender",
        color_discrete_map={
            "Female": COLORS["female"],
            "Male": COLORS["male"],
        },
    )

    fig.update_layout(
        xaxis_title="Gender",
        yaxis_title="Average Height (cm)",
        showlegend=False,
    )

    return style_figure(fig, "Average Height by Gender")


# ============================================================
# SCHEDULE CHARTS
# ============================================================

def create_schedule_discipline_chart():
    data = schedule_disciplines.head(10).sort_values(
        "Schedule Records",
        ascending=True,
    )

    fig = px.bar(
        data,
        x="Schedule Records",
        y="Discipline",
        orientation="h",
        text="Schedule Records",
        color="Schedule Records",
        color_continuous_scale="Teal",
    )

    fig.update_layout(coloraxis_showscale=False)

    return style_figure(fig, "Schedule Records by Discipline")


def create_schedule_date_chart():
    fig = px.line(
        schedule_dates,
        x="Date",
        y="Schedule Records",
        markers=True,
    )

    return style_figure(fig, "Schedule Records Over Time")


# ============================================================
# GRADIO DASHBOARD
# ============================================================

def create_dashboard():

    with gr.Blocks(
        theme=gr.themes.Soft(
            primary_hue="blue",
            neutral_hue="slate",
        ),
        title="Olympic Intelligence",
    ) as dashboard:

        gr.Markdown(
            """
            # OLYMPIC INTELLIGENCE

            ### Paris 2024 — Scouting, Discovery & Decision Intelligence

            Explore Olympic athletes, countries, medals, disciplines,
            schedules and venues through interactive analytics.
            """
        )

        with gr.Tabs():

            # ------------------------------------------------
            # 1. OVERVIEW
            # ------------------------------------------------

            with gr.Tab("Overview"):

                gr.Markdown("## Olympic Games at a Glance")

                with gr.Row():
                    gr.Number(
                        value=medal_stats["total_athletes"]
                        if "total_athletes" in medal_stats
                        else athlete_stats["total_athletes"],
                        label="Total Athletes",
                        interactive=False,
                    )

                    gr.Number(
                        value=medal_stats["total_countries"],
                        label="Countries",
                        interactive=False,
                    )

                    gr.Number(
                        value=medal_stats["total_medals"],
                        label="Total Medals",
                        interactive=False,
                    )

                    gr.Number(
                        value=athlete_stats["disciplines"],
                        label="Disciplines",
                        interactive=False,
                    )

                with gr.Row():
                    gr.Plot(value=create_medal_pie())
                    gr.Plot(value=create_gender_chart())

                gr.Plot(value=create_top_countries())

            # ------------------------------------------------
            # 2. ANALYTICS
            # ------------------------------------------------

            with gr.Tab("Analytics"):

                with gr.Tabs():

                    # Global Analytics
                    with gr.Tab("Global Analytics"):

                        gr.Markdown("## Global Olympic Performance")

                        with gr.Row():
                            gr.Plot(value=create_global_medal_chart())

                            gr.Dataframe(
                                value=global_medals[
                                    [
                                        "Rank",
                                        "country_code",
                                        "Gold Medal",
                                        "Silver Medal",
                                        "Bronze Medal",
                                        "Total",
                                    ]
                                ].head(10),
                                label="Top 10 Countries",
                                interactive=False,
                            )

                    # Athletes
                    with gr.Tab("Athletes"):

                        gr.Markdown("## Athlete Analytics")
                        gr.Markdown("### Athlete Statistics")

                        with gr.Row():
                            gr.Number(
                                value=athlete_stats["total_athletes"],
                                label="Total Athletes",
                                precision=0,
                                interactive=False,
                            )

                            gr.Number(
                                value=athlete_stats["male_athletes"],
                                label="Male Athletes",
                                precision=0,
                                interactive=False,
                            )

                            gr.Number(
                                value=athlete_stats["female_athletes"],
                                label="Female Athletes",
                                precision=0,
                                interactive=False,
                            )

                        with gr.Row():
                            gr.Number(
                                value=athlete_stats["average_age"],
                                label="Average Age",
                                precision=2,
                                interactive=False,
                            )

                            gr.Number(
                                value=athlete_stats["average_height"],
                                label="Average Height (cm)",
                                precision=2,
                                interactive=False,
                            )

                            gr.Number(
                                value=athlete_stats["disciplines"],
                                label="Disciplines",
                                precision=0,
                                interactive=False,
                            )

                        gr.Markdown(
                            "### Athlete Demographics & Distribution"
                        )

                        with gr.Row():
                            gr.Plot(value=create_gender_chart())
                            gr.Plot(value=create_height_chart())

                        with gr.Row():
                            gr.Plot(value=create_discipline_chart())
                            gr.Plot(value=create_age_chart())

                    # Schedule & Venues
                    with gr.Tab("Schedule & Venues"):

                        gr.Markdown("## Olympic Schedule")
                        gr.Markdown("### Schedule Overview")

                        with gr.Row():
                            gr.Number(
                                value=schedule_stats[
                                    "total_schedule_records"
                                ],
                                label="Total Schedule Records",
                                precision=0,
                                interactive=False,
                            )

                            gr.Number(
                                value=schedule_stats["total_disciplines"],
                                label="Disciplines",
                                precision=0,
                                interactive=False,
                            )

                        with gr.Row():
                            gr.Number(
                                value=schedule_stats["total_venues"],
                                label="Olympic Venues",
                                precision=0,
                                interactive=False,
                            )

                            gr.Number(
                                value=schedule_stats["missing_start_dates"],
                                label="Missing Start Dates",
                                precision=0,
                                interactive=False,
                            )

                        gr.Markdown("### Schedule Analytics")

                        with gr.Row():
                            gr.Plot(
                                value=create_schedule_discipline_chart()
                            )
                            gr.Plot(value=create_schedule_date_chart())

                        gr.Markdown("### Olympic Venues")

                        gr.Dataframe(
                            value=venues,
                            label="Paris 2024 Venues",
                            interactive=False,
                        )

            # ------------------------------------------------
            # 3. AI MISSIONS
            # ------------------------------------------------

            with gr.Tab("AI Missions"):

                with gr.Tabs():

                    # Mission 1: Guess the Champion
                    #add_guess_champion_tab()

                    # Mission 2: Discover Your Discipline
                    add_sport_prediction_tab()

                    # Mission 3: Find Your Olympic Twin
                    add_similar_athletes_tab()

                    # Mission 4: Find the Hidden Pattern
                    add_clustering_tab()

                    # Mission 5: Olympic Detective
                    add_olympic_detective_tab()

                    # Mission 6: Rewrite Olympic History
                    add_history_rewrite_tab()

    return dashboard