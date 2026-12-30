
import gradio as gr
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add_sport_prediction_tab():
    from src.ml.prediction import predict_with_logging

    with gr.Tab("Sport Prediction - XGBoost"):
        gr.Markdown(
            """
            ## Discover your most likely Olympic sports

            XGBoost suggests three sports. SHAP explains the strongest
            factors behind the top prediction.
            """
        )

        with gr.Row():
            with gr.Column():
                age = gr.Slider(11, 70, value=25, step=1, label="Age")
                gender = gr.Radio(
                    ["Female", "Male"], value="Male", label="Gender"
                )
                height = gr.Number(value=180, label="Height (cm)")
                weight = gr.Number(value=75, label="Weight (kg)")
                country = gr.Textbox(value="USA", label="Country code")
                button = gr.Button("Predict sports", variant="primary")

            with gr.Column():
                results = gr.Dataframe(
                    headers=["Rank", "Sport", "Model Score (%)"],
                    datatype=["number", "str", "number"],
                    interactive=False,
                    label="Top 3 predictions",
                )
                message = gr.Markdown()

        shap_plot = gr.Plot(label="SHAP explanation - Top prediction")

        def run(age, gender, height, weight, country):
            country_code = country.strip().upper()

            predictions = predict_with_logging(
                age, gender, height, weight, country_code
            )
            from src.ml.explainability import explain_prediction
            explanation = explain_prediction(
                age, gender, height, weight, country_code
            )

            table = [
                [i, item["sport"], item["confidence"]]
                for i, item in enumerate(predictions, 1)
            ]

            explanation_df = pd.DataFrame(explanation["explanation"])

            fig = px.bar(
                explanation_df,
                x="contribution",
                y="feature",
                color="impact",
                orientation="h",
                color_discrete_map={
                    "Positive": "#16A34A",
                    "Negative": "#DC2626",
                },
                title=f"Why did the model predict {explanation['sport']}?",
                labels={
                    "contribution": "SHAP contribution (raw model score)",
                    "feature": "Feature",
                    "impact": "Impact",
                },
            )

            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                showlegend=True,
            )

            note = (
                "**Note:** Model scores are not calibrated probabilities. "
                "SHAP contributions explain the raw model score, not causal "
                "relationships. For categorical features, a negative "
                "contribution can reflect an encoded category's effect."
            )

            return table, note, fig

        button.click(
            run,
            inputs=[age, gender, height, weight, country],
            outputs=[results, message, shap_plot],
        )


def add_similar_athletes_tab():
    from src.ml.athlete_similarity import find_similar_athletes

    with gr.Tab("Similar Athletes - KNN"):
        gr.Markdown(
            """
            ## Find athletes with a similar profile

            The KNN model compares physical and demographic features
            to identify similar Olympic athletes.
            """
        )

        with gr.Row():
            with gr.Column():
                age = gr.Slider(11, 70, value=25, step=1, label="Age")
                gender = gr.Radio(
                    ["Female", "Male"], value="Male", label="Gender"
                )
                height = gr.Number(value=180, label="Height (cm)")
                
                button = gr.Button("Find similar athletes", variant="primary")

            with gr.Column():
                results = gr.Dataframe(
                    headers=[
                        "Athlete",
                        "Sport",
                        "Country",
                        "Age",
                        "Gender",
                        "Height (cm)",
                        "Weight (kg)",
                        "Distance",
                    ],
                    interactive=False,
                    label="Your Olympic twins",
                )
                message = gr.Markdown()

        def run(age, gender, height):
            athletes = find_similar_athletes(
                age,
                gender,
                height,
                n_neighbors=5,
            )

            table = [
                [
                    item["name"],
                    item["sport"],
                    item["country_code"],
                    item["age"],
                    item["gender"],
                    item["height"],
                    item["weight"],
                    item["distance"],
                ]
                for item in athletes
            ]

            return table, (
                "**Scientific notice:** Athletes are compared using age and height "
                "within the same gender. Missing heights are median-imputed. "
                "Similarity indicates profile resemblance, not athletic talent "
                "or performance. Country and weight are displayed but not used "
                "to calculate distance."
            )

        button.click(
            run,
            inputs=[age, gender, height],
            outputs=[results, message],
        )



def add_clustering_tab():
    data_path = ROOT / "data" / "processed" / "athlete_clusters.csv"

    with gr.Tab("Hidden Pattern - KMeans"):
        gr.Markdown(
            """
            ## The Hidden Pattern: Explore Olympic Athlete Clusters

            Can athletes from different sports share similar profiles?

            Explore how the K-Means algorithm grouped 10,921 Paris 2024
            athletes using age, height, weight and gender. PCA projects
            their encoded profiles into two dimensions for visualization.
            """
        )

        if not data_path.exists():
            gr.Markdown(
                "**Clustering data not found.** "
                "Run `python reconstruct_clusters.py` first."
            )
            return

        data = pd.read_csv(data_path)

        # Prepare labels for display
        data["cluster"] = data["cluster"].astype(int)
        data["sport"] = data["sport"].fillna("Unknown")
        data["name"] = data["name"].fillna("Unknown")
        data["country"] = data["country"].fillna("Unknown")
        initial_gender = (
            data["gender"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("Gender")
            .reset_index(name="Athletes")
        )
        initial_gender["Percentage (%)"] = (
            initial_gender["Athletes"] / len(data) * 100
        ).round(2)

        initial_sports = (
            data["sport"]
            .value_counts()
            .head(5)
            .rename_axis("Sport")
            .reset_index(name="Number of athletes")
        )

        initial_athletes = data[
            ["name", "sport", "country", "age", "height", "weight"]
        ].rename(columns={
            "name": "Athlete",
            "sport": "Sport",
            "country": "Country",
            "age": "Age",
            "height": "Height (cm)",
            "weight": "Weight (kg)",
        }).round(1)


        # Initial PCA visualization
        fig = px.scatter(
            data,
            x="pca_1",
            y="pca_2",
            color=data["cluster"].astype(str),
            hover_name="name",
            hover_data={
                "sport": True,
                "country": True,
                "age": ":.1f",
                "height": ":.1f",
                "weight": ":.1f",
                "pca_1": False,
                "pca_2": False,
            },
            labels={
                "pca_1": "Principal Component 1",
                "pca_2": "Principal Component 2",
                "color": "Cluster",
            },
            title="Olympic Athletes — K-Means Clusters",
            opacity=0.65,
        )

        fig.update_traces(marker=dict(size=5))
        fig.update_layout(
            height=600,
            legend_title_text="Athlete Cluster",
            template="plotly_white",
        )

        # Cluster selector
        cluster_choices = ["All clusters"] + [
            str(i) for i in sorted(data["cluster"].unique())
        ]

        gr.Markdown("### 1. Explore the cluster map")

        cluster_filter = gr.Dropdown(
            choices=cluster_choices,
            value="All clusters",
            label="Select a cluster to explore",
        )

        plot = gr.Plot(value=fig)

        gr.Markdown(
            """
            Each point represents one athlete. Points closer together
            have more similar representations in the two-dimensional
            PCA projection. The projection is a visualization, not a
            direct measure of athletic performance.
            """
        )

        gr.Markdown("### 2. Cluster profile")

        with gr.Row():
            athlete_count = gr.Number(
                value=len(data),
                label="Athletes in selected group",
                interactive=False,
            )
            mean_age = gr.Number(
                value=round(data["age"].mean(), 2),
                label="Average age (years)",
                interactive=False,
            )
            mean_height = gr.Number(
                value=round(data["height"].mean(), 2),
                label="Average recorded height (cm)",
                interactive=False,
            )
            mean_weight = gr.Number(
                value=round(data["weight"].mean(), 2),
                label="Average recorded weight (kg)",
                interactive=False,
            )

        gender_table = gr.Dataframe(
            value=initial_gender.values.tolist(),
            headers=["Gender", "Athletes", "Percentage (%)"],
            interactive=False,
            label="Gender distribution",
        )
        gr.Markdown("### 3. Most represented sports")

        sports_table = gr.Dataframe(
            value=initial_sports.values.tolist(),
            headers=["Sport", "Number of athletes"],
            interactive=False,
            label="Top 5 sports",
        )

        
        
        

        

        gr.Markdown("### 4. Explore athletes")

        athletes_table = gr.Dataframe(
            value=initial_athletes.values.tolist(),
            headers=[
                "Athlete",
                "Sport",
                "Country",
                "Age",
                "Height (cm)",
                "Weight (kg)",
            ],
            interactive=False,
            label="Athletes in the selected group",
        )

        gr.Markdown(
            """
            **Scientific note:** Height and weight have substantial
            missingness in the original dataset. Missing values were
            median-imputed during model training. The displayed physical
            averages use recorded measurements only. Cluster membership
            is exploratory and does not indicate talent or performance.
            """
        )

        def explore_cluster(selection):
            if selection == "All clusters":
                subset = data.copy()
            else:
                subset = data[data["cluster"] == int(selection)].copy()

            # Update the map while preserving the original PCA coordinates
            updated_fig = px.scatter(
                subset,
                x="pca_1",
                y="pca_2",
                color=subset["cluster"].astype(str),
                hover_name="name",
                hover_data={
                    "sport": True,
                    "country": True,
                    "age": ":.1f",
                    "height": ":.1f",
                    "weight": ":.1f",
                    "pca_1": False,
                    "pca_2": False,
                },
                labels={
                    "pca_1": "Principal Component 1",
                    "pca_2": "Principal Component 2",
                    "color": "Cluster",
                },
                title=(
                    "All Olympic Athlete Clusters"
                    if selection == "All clusters"
                    else f"Cluster {selection} — Athlete Distribution"
                ),
                opacity=0.65,
            )

            updated_fig.update_traces(marker=dict(size=5))
            updated_fig.update_layout(
                height=600,
                template="plotly_white",
                legend_title_text="Athlete Cluster",
            )

            count = len(subset)

            age_avg = subset["age"].mean()
            height_avg = subset["height"].mean()
            weight_avg = subset["weight"].mean()

            # Gender distribution
            gender_counts = (
                subset["gender"]
                .fillna("Unknown")
                .value_counts()
                .rename_axis("Gender")
                .reset_index(name="Athletes")
            )
            gender_counts["Percentage (%)"] = (
                gender_counts["Athletes"] / count * 100
            ).round(2)

            gender_rows = gender_counts.values.tolist()

            # Top 5 sports
            top_sports = (
                subset["sport"]
                .value_counts()
                .head(5)
                .rename_axis("Sport")
                .reset_index(name="Number of athletes")
            )

            # Athlete records
            athlete_rows = subset[
                [
                    "name",
                    "sport",
                    "country",
                    "age",
                    "height",
                    "weight",
                ]
            ].copy()

            athlete_rows = athlete_rows.rename(
                columns={
                    "name": "Athlete",
                    "sport": "Sport",
                    "country": "Country",
                    "age": "Age",
                    "height": "Height (cm)",
                    "weight": "Weight (kg)",
                }
            )

            athlete_rows[["Age", "Height (cm)", "Weight (kg)"]] = (
                athlete_rows[
                    ["Age", "Height (cm)", "Weight (kg)"]
                ].round(1)
            )

            return (
                updated_fig,
                count,
                round(age_avg, 2) if pd.notna(age_avg) else None,
                round(height_avg, 2) if pd.notna(height_avg) else None,
                round(weight_avg, 2) if pd.notna(weight_avg) else None,
                gender_rows,
                top_sports.values.tolist(),
                athlete_rows,
            )

        cluster_filter.change(
            fn=explore_cluster,
            inputs=cluster_filter,
            outputs=[
                plot,
                athlete_count,
                mean_age,
                mean_height,
                mean_weight,
                gender_table,
                sports_table,
                athletes_table,
            ],
        )

       
