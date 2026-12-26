import pandas as pd
from src.utils.data_loader import load_dataset


def get_global_medal_data():

    medals = load_dataset("medals_total.csv").copy()

    medal_columns = [
        "Gold Medal",
        "Silver Medal",
        "Bronze Medal"
    ]

    medals["Total"] = medals[medal_columns].sum(axis=1)

    medals = medals.sort_values(
        "Total",
        ascending=False
    ).reset_index(drop=True)

    medals["Rank"] = medals.index + 1

    return medals


if __name__ == "__main__":

    medals = get_global_medal_data()

    print("GLOBAL MEDAL ANALYTICS")
    print("=" * 50)

    print("\nTOP 10 COUNTRIES")
    print(
        medals[
            ["Rank", "country_code", "Gold Medal",
             "Silver Medal", "Bronze Medal", "Total"]
        ].head(10).to_string(index=False)
    )

    print("\nMEDAL TYPE DISTRIBUTION")
    print(
        medals[
            ["Gold Medal", "Silver Medal", "Bronze Medal"]
        ].sum()
    )