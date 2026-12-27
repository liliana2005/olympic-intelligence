
import gradio as gr
import plotly.express as px
import pandas as pd


def add_hidden_pattern_tab():

    with gr.Tab("Find the Hidden Pattern"):

        gr.Markdown("""
# Find the Hidden Pattern

Explore hidden groups of Olympic athletes through
unsupervised machine learning.

Can athletes from different sports share similar
physical characteristics?
""")

        with gr.Row():

            gender = gr.Radio(
                choices=["Female", "Male"],
                value="Female",
                label="Select athlete group",
            )

            clusters = gr.Slider(
                minimum=2,
                maximum=10,
                value=4,
                step=1,
                label="Number of clusters",
            )

        analyze_button = gr.Button(
            "🔍 Explore Athlete Clusters",
            variant="primary",
        )

        with gr.Row():

            with gr.Column(scale=2):

                cluster_plot = gr.Plot(
                    label="PCA — 2D Cluster Visualization"
                )

            with gr.Column(scale=1):

                cluster_profiles = gr.Dataframe(
                    label="Cluster Profiles",
                    interactive=False,
                )

        metrics = gr.Markdown()

        status = gr.Markdown(
            "The clustering model is being prepared."
        )

        def pending_clustering(gender, clusters):

            return (
                None,
                pd.DataFrame(),
                """
                **Clustering artifact not connected yet.**

                K-Means and PCA results will appear here
                once the ML model is integrated.
                """
            )

        analyze_button.click(
            fn=pending_clustering,
            inputs=[gender, clusters],
            outputs=[
                cluster_plot,
                cluster_profiles,
                status,
            ],
        )

        gr.Markdown("""
### Understanding the visualization

- Each point represents an Olympic athlete.
- Each color represents a K-Means cluster.
- PCA projects the physical features into two dimensions.
- Cluster membership does not represent athletic ability.

**Scientific notice:** PCA is used only for visualization.
Physical similarity does not establish sporting talent.
""")
