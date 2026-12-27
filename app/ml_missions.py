
import gradio as gr
import pandas as pd
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add_sport_prediction_tab():
    from src.ml.prediction import predict

    with gr.Tab("🏅 Sport Prediction - XGBoost"):
        gr.Markdown(
            """
            ## Discover your most likely Olympic sports

            Enter an athlete profile. The XGBoost model will suggest
            the three most likely Olympic disciplines.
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

        def run(age, gender, height, weight, country):
            predictions = predict(
                age, gender, height, weight, country.strip().upper()
            )
            table = [
                [i, item["sport"], item["confidence"]]
                for i, item in enumerate(predictions, 1)
            ]
            return table, (
                "**Note:** Scores are model outputs, not calibrated "
                "probabilities. These are experimental suggestions."
            )

        button.click(
            run,
            inputs=[age, gender, height, weight, country],
            outputs=[results, message],
        )


def add_similar_athletes_tab():
    from src.ml.athlete_similarity import find_similar_athletes

    with gr.Tab("👥 Similar Athletes - KNN"):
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
                weight = gr.Number(value=75, label="Weight (kg)")
                country = gr.Textbox(value="USA", label="Country code")

                button = gr.Button("Find similar athletes", variant="primary")

            with gr.Column():
                results = gr.Dataframe(
                    headers=[
                        "Athlete",
                        "Sport",
                        "Country",
                        "Similarity (%)",
                    ],
                    interactive=False,
                    label="Similar Olympic athletes",
                )
                message = gr.Markdown()

        def run(age, gender, height, weight, country):
            athletes = find_similar_athletes(
                age,
                gender,
                height,
                weight,
                country.strip().upper(),
                n_neighbors=5,
            )

            table = [
                [
                    item["name"],
                    item["sport"],
                    item["country_code"],
                    item["similarity"],
                ]
                for item in athletes
            ]

            return table, (
                "**Note:** Similarity is based on cosine similarity "
                "between encoded athlete profiles. It is not a probability."
            )

        button.click(
            run,
            inputs=[age, gender, height, weight, country],
            outputs=[results, message],
        )


def add_clustering_tab():
    with gr.Tab("🔬 Athlete Clustering - KMeans"):
        gr.Markdown(
            """
            ## Discover the athlete's profile cluster

            KMeans groups athletes according to age, height, weight
            and gender. Enter a profile to discover its assigned cluster.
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

                button = gr.Button("Identify cluster", variant="primary")

            with gr.Column():
                cluster_output = gr.Markdown(label="Cluster result")
                coordinates_output = gr.Dataframe(
                    headers=["PCA Component", "Value"],
                    interactive=False,
                    label="PCA projection",
                )

        def run(age, gender, height, weight):
            model_path = ROOT / "models" / "kmeans_clustering.joblib"

            bundle = joblib.load(model_path)
            model = bundle["model"]
            preprocessor = bundle["preprocessor"]
            pca = bundle["pca"]

            profile = pd.DataFrame([{
                "age": age,
                "height": height,
                "weight": weight,
                "gender": gender,
            }], columns=bundle["features"])

            transformed = preprocessor.transform(profile)
            cluster = int(model.predict(transformed)[0])
            coordinates = pca.transform(transformed)[0]

            result = (
                f"## Assigned cluster: {cluster}\n\n"
                "The athlete belongs to one of the five groups "
                "identified by the KMeans model."
            )

            coordinates_table = [
                ["Principal Component 1", round(float(coordinates[0]), 4)],
                ["Principal Component 2", round(float(coordinates[1]), 4)],
            ]

            return result, coordinates_table

        button.click(
            run,
            inputs=[age, gender, height, weight],
            outputs=[cluster_output, coordinates_output],
        )
