
import pandas as pd
import ast

from src.utils.data_loader import load_dataset


def preprocess_athletes():
    """Clean and prepare the Paris 2024 athlete dataset."""

    df = load_dataset("athletes.csv").copy()

    # Remove duplicate athlete codes
    df = df.drop_duplicates(subset="code", keep="first")

    # Convert physical measurements to numeric
    df["height"] = pd.to_numeric(df["height"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")

    # Replace zero placeholders with missing values
    df["height"] = df["height"].replace(0, float("nan"))
    df["weight"] = df["weight"].replace(0, float("nan"))

    # Convert birth date
    df["birth_date"] = pd.to_datetime(
        df["birth_date"],
        errors="coerce"
    )

    # Calculate age at the Paris 2024 opening date
    reference_date = pd.Timestamp("2024-07-26")

    birthday_not_reached = (
        (df["birth_date"].dt.month > reference_date.month)
        | (
            (df["birth_date"].dt.month == reference_date.month)
            & (df["birth_date"].dt.day > reference_date.day)
        )
    )

    df["age"] = (
        reference_date.year
        - df["birth_date"].dt.year
        - birthday_not_reached.astype("Int64")
    )

    # Standardize text fields
    for column in ["gender", "disciplines", "country"]:
        df[column] = df[column].str.strip()

    # Calculate BMI only when both measurements are available
    height_m = df["height"] / 100

    df["bmi"] = df["weight"] / height_m.pow(2)

    return df

def get_athlete_analytics():

    athletes = preprocess_athletes()

    # 1. Gender distribution
    gender_distribution = (
        athletes["gender"]
        .value_counts()
        .reset_index()
    )
    gender_distribution.columns = ["Gender", "Athletes"]

    # 2. Discipline distribution
    discipline_lists = athletes["disciplines"].dropna().apply(
        lambda x: ast.literal_eval(x)
    )

    # Count athletes in each individual discipline
    discipline_series = discipline_lists.explode()

    discipline_distribution = (
        discipline_series
        .value_counts()
        .head(10)
        .reset_index()
    )

    discipline_distribution.columns = ["Discipline", "Athletes"]

    # 3. Age distribution
    age_distribution = (
        athletes["age"]
        .dropna()
        .value_counts()
        .sort_index()
        .reset_index()
    )
    age_distribution.columns = ["Age", "Athletes"]

    # 4. Average height by gender
    height_by_gender = (
        athletes.groupby("gender")["height"]
        .mean()
        .round(2)
        .reset_index()
    )

    return (
        gender_distribution,
        discipline_distribution,
        age_distribution,
        height_by_gender
    )


if __name__ == "__main__":

    # Preprocess and save dataset
    athletes = preprocess_athletes()

    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    output_path = project_root / "data" / "processed" / "athletes_clean.csv"

    athletes.to_csv(output_path, index=False)

    print("ATHLETE PREPROCESSING COMPLETED")
    print("=" * 50)
    print("Total athletes:", len(athletes))
    print("Unique athlete codes:", athletes["code"].nunique())

    print("\nMissing values:")
    print(athletes[["height", "weight", "age", "bmi"]].isna().sum())

    print("\nPhysical feature statistics:")
    print(athletes[["age", "height", "weight", "bmi"]].describe().round(2))

    print(f"\nClean dataset saved to: {output_path}")

    # Athlete analytics
    gender, disciplines, age, height = get_athlete_analytics()

    print("\nGENDER DISTRIBUTION")
    print(gender.to_string(index=False))

    print("\nTOP 10 DISCIPLINES")
    print(disciplines.to_string(index=False))

    print("\nAGE DISTRIBUTION")
    print(age.to_string(index=False))

    print("\nAVERAGE HEIGHT BY GENDER")
    print(height.to_string(index=False))
