import gradio as gr
import pandas as pd
import plotly.express as px
import importlib

from src.analytics.overview import (
    get_medal_statistics,
    get_athlete_statistics,
)
from src.analytics.athletes import get_athlete_analytics


# Load existing analytics
global_analytics = importlib.import_module("src.analytics.global")

medal_stats, top_countries = get_medal_statistics()
athlete_stats = get_athlete_statistics()

global_medals = global_analytics.get_global_medal_data()

gender, disciplines, age, height = get_athlete_analytics()


QUESTIONS = {
    "Country Power": "Which country won the most medals at Paris 2024?",
    "Medal Distribution": "How are Olympic medals distributed by type?",
    "Sports Discovery": "Which disciplines have the largest athlete populations?",
    "Athlete Demographics": "What can we discover about Olympic athlete demographics?",
}


def investigate(topic):

    if topic == "Country Power":

        top = global_medals.head(10).copy()

        winner = global_medals.iloc[0]

        result = f"""
## 🌍 Country Power

**Leading country: {winner['country_code']}**

- Gold medals: {winner['Gold Medal']}
- Silver medals: {winner['Silver Medal']}
- Bronze medals: {winner['Bronze Medal']}
- Total medals: {winner['Total']}

The table shows the ten leading countries by total medals.
"""

        fig = px.bar(
            top.sort_values("Total", ascending=True),
            x="Total",
            y="country_code",
            orientation="h",
            color="Total",
            title="Top 10 Countries by Total Medals",
            template="plotly_dark",
        )

        return result, top, fig

    elif topic == "Medal Distribution":

        distribution = pd.DataFrame({
            "Medal": ["Gold", "Silver", "Bronze"],
            "Total": [
                medal_stats["total_gold"],
                medal_stats["total_silver"],
                medal_stats["total_bronze"],
            ],
        })

        result = f"""
## Medal Distribution

Across the dataset:

- Gold: {medal_stats['total_gold']}
- Silver: {medal_stats['total_silver']}
- Bronze: {medal_stats['total_bronze']}
- Total: {medal_stats['total_medals']}

Explore the relative contribution of each medal type.
"""

        fig = px.pie(
            distribution,
            names="Medal",
            values="Total",
            hole=0.5,
            title="Olympic Medal Distribution",
            template="plotly_dark",
        )

        return result, distribution, fig

    elif topic == "Sports Discovery":

        top = disciplines.head(10).copy()

        winner = top.iloc[0]

        result = f"""
## Sports Discovery

**Largest discipline in the athlete dataset: {winner['Discipline']}**

Number of athletes: {winner['Athletes']}

The chart compares the ten largest disciplines by athlete count.
"""

        fig = px.bar(
            top.sort_values("Athletes", ascending=True),
            x="Athletes",
            y="Discipline",
            orientation="h",
            color="Athletes",
            title="Top 10 Disciplines by Athlete Count",
            template="plotly_dark",
        )

        return result, top, fig

    elif topic == "Athlete Demographics":

        gender_data = gender.copy()
        age_data = age.copy()

        largest_age = age_data.loc[
            age_data["Athletes"].idxmax()
        ]

        result = f"""
## 👥 Athlete Demographics

Total athletes: {athlete_stats['total_athletes']}

- Most represented age: {largest_age['Age']}
- Athletes in that age group: {largest_age['Athletes']}

Explore the gender distribution and age profile below.
"""

        fig = px.histogram(
            age_data,
            x="Age",
            y="Athletes",
            title="Athlete Age Distribution",
            template="plotly_dark",
        )

        return result, gender_data, fig

    return "Please select an investigation.", pd.DataFrame(), None


def add_olympic_detective_tab():

    with gr.Tab("Olympic Detective"):

        gr.Markdown("""
# Olympic Detective

Investigate Paris 2024 through guided data exploration.

Choose a question, reveal the evidence and discover
the stories hidden inside Olympic data.
""")

        topic = gr.Radio(
            choices=list(QUESTIONS.keys()),
            value="Country Power",
            label="Choose your investigation",
        )

        question = gr.Markdown(
            f"### {QUESTIONS['Country Power']}"
        )

        investigate_button = gr.Button(
            "🔍 Investigate",
            variant="primary",
        )

        result = gr.Markdown()

        with gr.Row():

            table = gr.Dataframe(
                label="Investigation Data",
                interactive=False,
            )

            chart = gr.Plot(
                label="Data Visualization"
            )

        def update_question(selected):

            return f"### {QUESTIONS[selected]}"

        topic.change(
            fn=update_question,
            inputs=topic,
            outputs=question,
        )

        investigate_button.click(
            fn=investigate,
            inputs=topic,
            outputs=[result, table, chart],
        )
