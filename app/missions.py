
import ast
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml.model_interface import predict_top3


# =========================================================
# PATHS AND MODEL
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "athletes_clean.csv"
MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "random_forest_baseline.joblib"


# =========================================================
# MYSTERY ATHLETE POOL
# =========================================================

def load_mystery_pool():

    df = pd.read_csv(DATA_PATH)

    df["discipline_list"] = df["disciplines"].apply(ast.literal_eval)
    df["target"] = df["discipline_list"].apply(lambda x: x[0])

    _, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["target"],
    )

    eligible = test_df.dropna(
        subset=["gender", "age", "height"]
    ).copy()

    return eligible.reset_index(drop=True)


MYSTERY_POOL = load_mystery_pool()
DISCIPLINES = sorted(MYSTERY_POOL["target"].unique().tolist())

MODEL = joblib.load(MODEL_PATH)


# =========================================================
# MODE 1: GUESS THE CHAMPION
# =========================================================

def start_round():

    athlete = MYSTERY_POOL.sample(1).iloc[0]

    hidden_athlete = {
        "name": athlete["name"],
        "gender": athlete["gender"],
        "age": int(athlete["age"]),
        "height": float(athlete["height"]),
        "discipline": athlete["target"],
    }

    profile = f"""
## 🕵️ Mystery Athlete

- **Gender:** {hidden_athlete['gender']}
- **Age:** {hidden_athlete['age']} years
- **Height:** {hidden_athlete['height']:.0f} cm

Can you identify this athlete's Olympic discipline?
"""

    return (
        profile,
        hidden_athlete,
        gr.update(value=None, choices=DISCIPLINES),
        "",
        "",
    )


def submit_guess(guess, hidden_athlete, human_score, ai_score, rounds):

    if not hidden_athlete:
        return (
            "Please click **New Mystery Athlete** first.",
            "",
            human_score,
            ai_score,
            rounds,
        )

    if not guess:
        return (
            "Please select a discipline before submitting.",
            "",
            human_score,
            ai_score,
            rounds,
        )

    actual = hidden_athlete["discipline"]

    athlete_input = pd.DataFrame([{
        "gender": hidden_athlete["gender"],
        "age": hidden_athlete["age"],
        "height": hidden_athlete["height"],
    }])

    probabilities = MODEL.predict_proba(athlete_input)[0]

    top_indices = probabilities.argsort()[-3:][::-1]

    top3 = [
        {
            "discipline": MODEL.classes_[i],
            "score": float(probabilities[i] * 100),
        }
        for i in top_indices
    ]

    human_correct = guess == actual
    ai_correct = actual in [item["discipline"] for item in top3]

    human_score += int(human_correct)
    ai_score += int(ai_correct)
    rounds += 1

    human_result = "✅ Correct!" if human_correct else "❌ Incorrect."
    ai_result = "✅ Correct!" if ai_correct else "❌ Incorrect."

    ai_predictions = "\n".join(
        [
            f"{i}. **{item['discipline']}** — {item['score']:.2f}%"
            for i, item in enumerate(top3, start=1)
        ]
    )

    reveal = f"""
## 🎉 Athlete Revealed!

**Name:** {hidden_athlete['name']}

**Actual discipline:** 🏅 {actual}

### Your result
{human_result}

Your guess: **{guess}**

### AI result
{ai_result}

**AI Top 3 Predictions:**

{ai_predictions}
"""

    scoreboard = f"""
### 🏆 Scoreboard

| Player | Correct rounds | Accuracy |
|---|---:|---:|
| Human | {human_score}/{rounds} | {human_score / rounds * 100:.1f}% |
| AI (Top 3) | {ai_score}/{rounds} | {ai_score / rounds * 100:.1f}% |
"""

    return reveal, scoreboard, human_score, ai_score, rounds


def create_guess_game():

    hidden_athlete = gr.State(None)
    human_score = gr.State(0)
    ai_score = gr.State(0)
    rounds = gr.State(0)

    gr.Markdown("""
    ### Guess the Champion

    Study a mystery athlete's profile, guess their discipline,
    and compete against the Random Forest model.
    """)

    new_round_button = gr.Button(
        "🎲 New Mystery Athlete",
        variant="primary",
    )

    profile = gr.Markdown("Click **New Mystery Athlete** to start!")

    guess = gr.Dropdown(
        choices=DISCIPLINES,
        label="Your discipline guess",
        value=None,
        interactive=True,
    )

    submit_button = gr.Button(
        "🔍 Submit My Guess",
        variant="primary",
    )

    reveal = gr.Markdown()
    scoreboard = gr.Markdown()

    new_round_button.click(
        fn=start_round,
        inputs=[],
        outputs=[
            profile,
            hidden_athlete,
            guess,
            reveal,
            scoreboard,
        ],
    )

    submit_button.click(
        fn=submit_guess,
        inputs=[
            guess,
            hidden_athlete,
            human_score,
            ai_score,
            rounds,
        ],
        outputs=[
            reveal,
            scoreboard,
            human_score,
            ai_score,
            rounds,
        ],
    )


# =========================================================
# MODE 2: DISCOVER YOUR DISCIPLINE
# =========================================================

def create_personal_prediction():

    gr.Markdown("""
    ### Discover Your Discipline

    Enter your physical profile and let our Random Forest model
    suggest three possible Olympic disciplines.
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

        message = """
**Experimental model output:** These scores are not calibrated
probabilities. Predictions are suggestions, not confirmed
athlete classifications.
"""

        return table, message

    predict_button.click(
        fn=run_prediction,
        inputs=[gender, age, height],
        outputs=[results, explanation],
    )


# =========================================================
# MISSION 1A: GUESS THE CHAMPION
# =========================================================

def add_guess_champion_tab():

    with gr.Tab("Guess the Champion"):

        gr.Markdown("""
        # The Unknown Champion

        Can you identify an Olympic athlete's discipline
        better than our Random Forest model?

        Study the mystery athlete's profile, make your guess,
        and compare your performance against AI.
        """)

        create_guess_game()


# =========================================================
# MISSION 1B: DISCOVER YOUR DISCIPLINE
# =========================================================

def add_personal_prediction_tab():

    with gr.Tab("Discover Your Discipline"):

        gr.Markdown("""
        # Discover Your Discipline

        Enter your physical profile and let our Random Forest
        model suggest three possible Olympic disciplines.
        """)

        create_personal_prediction()
