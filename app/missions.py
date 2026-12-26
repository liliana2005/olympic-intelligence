
import gradio as gr

from src.ml.model_interface import predict_top3


def add_unknown_champion_tab():

    with gr.Tab("🏆 Unknown Champion"):

        gr.Markdown(
            """
            ## Can AI identify your Olympic discipline?

            Enter an athlete's physical profile and let our
            Random Forest model suggest three possible disciplines.
            """
        )

        with gr.Row():

            with gr.Column():

                gender = gr.Radio(
                    choices=["Female", "Male"],
                    label="Gender",
                    value="Female",
                )

                age = gr.Slider(
                    minimum=11,
                    maximum=69,
                    value=24,
                    step=1,
                    label="Age",
                )

                height = gr.Slider(
                    minimum=140,
                    maximum=222,
                    value=170,
                    step=1,
                    label="Height (cm)",
                )

                predict_button = gr.Button(
                    "🔍 Discover My Discipline",
                    variant="primary",
                )

            with gr.Column():

                results = gr.Dataframe(
                    headers=["Rank", "Discipline", "Model Score (%)"],
                    datatype=["number", "str", "number"],
                    label="Top 3 AI Predictions",
                    interactive=False,
                )

                explanation = gr.Markdown()

        def run_prediction(gender, age, height):

            predictions = predict_top3(gender, age, height)

            table = [
                [rank, item["discipline"], item["probability"]]
                for rank, item in enumerate(predictions, start=1)
            ]

            message = (
                "**Experimental model output:** These scores are "
                "not calibrated probabilities. Predictions are "
                "suggestions, not confirmed athlete classifications."
            )

            return table, message

        predict_button.click(
            fn=run_prediction,
            inputs=[gender, age, height],
            outputs=[results, explanation],
        )
