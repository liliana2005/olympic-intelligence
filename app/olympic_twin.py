
import gradio as gr


def add_olympic_twin_tab():

    with gr.Tab("Find Your Olympic Twin"):

        gr.Markdown("""
# Find Your Olympic Twin

Discover Olympic athletes who share similar physical
characteristics with you.

Enter your profile to explore your closest Olympic matches.
""")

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
                    label="Age (years)",
                )

                height = gr.Slider(
                    minimum=140,
                    maximum=222,
                    value=170,
                    step=1,
                    label="Height (cm)",
                )

                search_button = gr.Button(
                    "🔍 Find My Olympic Twins",
                    variant="primary",
                )

            with gr.Column():

                results = gr.Dataframe(
                    headers=[
                        "Athlete",
                        "Country",
                        "Discipline",
                        "Age",
                        "Height (cm)",
                    ],
                    datatype=[
                        "str",
                        "str",
                        "str",
                        "number",
                        "number",
                    ],
                    label="Your Closest Olympic Matches",
                    interactive=False,
                )

        gr.Markdown("""
### Important scientific notice

Physical similarity does not imply sporting talent,
athletic potential, or suitability for a particular discipline.

The results are exploratory comparisons based on physical
characteristics, not professional sports recommendations.
""")

        status = gr.Markdown(
            "The similarity model is being prepared."
        )

        def pending_knn(gender, age, height):

            return (
                [],
                """
                **KNN model not connected yet.**

                The interface is ready. Results will become
                available when the similarity model is integrated.
                """
            )

        search_button.click(
            fn=pending_knn,
            inputs=[gender, age, height],
            outputs=[results, status],
        )
