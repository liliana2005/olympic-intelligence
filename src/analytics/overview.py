
import pandas as pd

from src.utils.data_loader import load_dataset


def get_medal_statistics():
    """Calculate overall Olympic medal statistics."""

    medals = load_dataset("medals_total.csv").copy()

    medal_columns = [
        "Gold Medal",
        "Silver Medal",
        "Bronze Medal"
    ]

    # Calculate total medals
    medals["Total"] = medals[medal_columns].sum(axis=1)

    # Overall statistics
    statistics = {
        "total_countries": medals["country_code"].nunique(),
        "total_gold": int(medals["Gold Medal"].sum()),
        "total_silver": int(medals["Silver Medal"].sum()),
        "total_bronze": int(medals["Bronze Medal"].sum()),
        "total_medals": int(medals["Total"].sum())
    }

    # Top 10 countries by total medals
    top_countries = medals.sort_values(
        "Total",
        ascending=False
    ).head(10)

    return statistics, top_countries

def get_athlete_statistics():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    file_path = project_root / "data" / "processed" / "athletes_clean.csv"

    athletes = pd.read_csv(file_path)

    statistics = {
        "total_athletes": len(athletes),
        "male_athletes": int((athletes["gender"] == "Male").sum()),
        "female_athletes": int((athletes["gender"] == "Female").sum()),
        "average_age": round(athletes["age"].mean(), 2),
        "average_height": round(athletes["height"].mean(), 2),
        "disciplines": athletes["disciplines"].nunique()
    }

    return statistics

if __name__ == "__main__":
    statistics, top_countries = get_medal_statistics()

    print("OLYMPIC MEDAL STATISTICS")
    print("=" * 50)

    for key, value in statistics.items():
        print(f"{key}: {value}")

    print("\nTOP 10 COUNTRIES")
    print(top_countries.to_string(index=False))
    
    print("\nATHLETE STATISTICS")
    print("=" * 50)

    athlete_stats = get_athlete_statistics()

    for key, value in athlete_stats.items():
        print(f"{key}: {value}")
