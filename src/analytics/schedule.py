
import pandas as pd
from src.utils.data_loader import load_dataset


def get_schedule_data():

    schedules = load_dataset("schedules.csv").copy()
    venues = load_dataset("venues.csv").copy()

    # Convert dates
    schedules["start_date"] = pd.to_datetime(
        schedules["start_date"],
        errors="coerce"
    )

    schedules["end_date"] = pd.to_datetime(
        schedules["end_date"],
        errors="coerce"
    )

    # Basic schedule statistics
    statistics = {
        "total_schedule_records": len(schedules),
        "total_disciplines": schedules["discipline"].nunique(),
        "total_venues": len(venues),
        "missing_start_dates": int(schedules["start_date"].isna().sum())
    }

    # Events by discipline
    events_by_discipline = (
        schedules["discipline"]
        .value_counts()
        .reset_index()
    )

    events_by_discipline.columns = [
        "Discipline",
        "Schedule Records"
    ]

    # Events by date
    events_by_date = (
        schedules["start_date"]
        .dt.date
        .value_counts()
        .sort_index()
        .reset_index()
    )

    events_by_date.columns = [
        "Date",
        "Schedule Records"
    ]

    return statistics, events_by_discipline, events_by_date, venues


if __name__ == "__main__":

    statistics, disciplines, dates, venues = get_schedule_data()

    print("SCHEDULE & VENUES ANALYTICS")
    print("=" * 50)

    print("\nSCHEDULE STATISTICS")
    for key, value in statistics.items():
        print(f"{key}: {value}")

    print("\nTOP 10 DISCIPLINES BY SCHEDULE RECORDS")
    print(disciplines.head(10).to_string(index=False))

    print("\nSCHEDULE RECORDS BY DATE")
    print(dates.to_string(index=False))

    print("\nVENUES PREVIEW")
    print(venues.head(10).to_string(index=False))
